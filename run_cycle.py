from __future__ import annotations

import time
from dataclasses import asdict

from ai.outcome_feedback import OutcomeFeedback
from ai.predictor import MLPredictor, build_features_from_ohlcv
from strategy.indicators import atr_series, last_defined
from config.settings import AppSettings
from data.news_fetcher import CryptoPanicNewsFetcher
from data.rss_news_fetcher import RssNewsFetcher
from db.repository import TradeRepository
from strategy.risk import build_risk_plan, scale_risk_pct_for_interval
from strategy.strategy import evaluate_signal
from data.market_fetcher import Candle
from trading.exchange_api import ExchangeAdapter
from trading.order_manager import PaperOrderManager

MAX_CANDLES_PER_REQUEST = 1000
TARGET_STORED_CANDLES = 20000


def _current_symbol(repository: TradeRepository, settings: AppSettings) -> str:
    s = repository.get_runtime_flag("symbol").strip()
    return s if s else settings.symbol


def get_watchlist(repository: TradeRepository, settings: AppSettings) -> list[str]:
    raw = repository.get_runtime_flag("watchlist").strip()
    if not raw:
        return [_current_symbol(repository, settings)]
    return [s.strip() for s in raw.split(",") if s.strip()]


def set_watchlist(repository: TradeRepository, symbols: list[str]) -> None:
    repository.set_runtime_flag("watchlist", ",".join(symbols))


def add_to_watchlist(repository: TradeRepository, settings: AppSettings, symbol: str) -> list[str]:
    watch = get_watchlist(repository, settings)
    symbol = symbol.strip().upper()
    if symbol not in watch:
        watch.append(symbol)
        set_watchlist(repository, watch)
    return watch


def data_collect_and_train(
    settings: AppSettings,
    exchange: ExchangeAdapter,
    repository: TradeRepository,
    predictor: MLPredictor | None,
    outcome_feedback: OutcomeFeedback | None = None,
) -> str | None:
    try:
        fetch_and_upsert_candles(settings, exchange, repository)
    except Exception as e:
        print(f"[FETCH] ERROR: {e}")
        import traceback
        traceback.print_exc()
        raise
    symbol = _current_symbol(repository, settings)
    n_stored = repository.count_candles(symbol, settings.interval)
    print(f"[FETCH] {symbol} {settings.interval} -> {n_stored} velas en DB")
    message = None
    min_required = predictor.min_samples + predictor.horizon + 60 if predictor else 0
    if predictor is not None and n_stored >= min_required:
        last_train_time_str = repository.get_runtime_flag("last_ml_train_time")
        last_train_time = float(last_train_time_str) if last_train_time_str else 0.0
        now = time.time()
        should_train = (now - last_train_time) >= settings.ml_retrain_interval_seconds or not predictor.is_fitted
        
        last_train_count_str = repository.get_runtime_flag("last_ml_train_count")
        last_n = int(last_train_count_str) if last_train_count_str.isdigit() else 0
        has_new_candles = n_stored > last_n
        
        if should_train:
            max_train = getattr(settings, "max_candles_for_ml_training", 12000)
            n_train = min(n_stored, max_train)
            print(f"[ML] entrenando con {n_train} velas (de {n_stored} en DB, max_train={max_train}, last_n={last_n})")
            stored = repository.get_candles(symbol, settings.interval, limit=n_train)
            closes = [r[4] for r in stored]
            highs = [r[2] for r in stored]
            lows = [r[3] for r in stored]
            volumes = [r[5] for r in stored]
            
            if predictor.fit(closes, volumes, highs, lows, outcome_feedback=outcome_feedback):
                repository.set_runtime_flag("last_ml_train_time", str(now))
                repository.set_runtime_flag("last_ml_train_count", str(n_stored))
                repository.set_runtime_flag("last_ml_train_symbol", symbol)
                ok = predictor.save_state(repository, symbol, settings.interval)
                print(f"[ML] modelo guardado en BD: {'OK' if ok else 'FAIL'}")
                if has_new_candles:
                    message = f"ML reentrenado: {symbol} | {n_stored} velas en DB (+{n_stored - last_n} nuevas) | modelo guardado."
            else:
                print(f"[ML] fit() retorno False (no se guardo modelo)")
        else:
            print(f"[ML] salto entrenamiento. Faltan {(settings.ml_retrain_interval_seconds - (now - last_train_time)):.0f}s para el proximo. Velas={n_stored}")
    elif predictor is not None:
        print(f"[ML] sin entrenar: n_stored={n_stored} < min_required={min_required}")
    return message


def backfill_candles(
    settings: AppSettings,
    exchange: ExchangeAdapter,
    repository: TradeRepository,
    symbol: str,
    total_wanted: int = 20000,
) -> int:
    interval = settings.interval
    limit_per_batch = MAX_CANDLES_PER_REQUEST
    candles = exchange.get_recent_candles(symbol, interval, limit_per_batch)
    if not candles:
        return 0
    raw = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in candles]
    repository.upsert_candles(symbol, interval, raw)
    total = len(candles)
    oldest_ts_ms = int(candles[0].timestamp.timestamp() * 1000)
    while total < total_wanted:
        older = exchange.fetch_candles_before(symbol, interval, oldest_ts_ms - 1, limit_per_batch)
        if not older:
            break
        raw = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in older]
        repository.upsert_candles(symbol, interval, raw)
        total += len(older)
        oldest_ts_ms = int(older[0].timestamp.timestamp() * 1000)
        if len(older) < limit_per_batch:
            break
        time.sleep(settings.backfill_batch_delay_seconds)
    return total


def _stored_to_candles(stored: list[tuple]) -> list[Candle]:
    return [
        Candle(timestamp=r[0], open=r[1], high=r[2], low=r[3], close=r[4], volume=r[5])
        for r in stored
    ]


def fetch_and_upsert_candles(
    settings: AppSettings,
    exchange: ExchangeAdapter,
    repository: TradeRepository,
) -> None:
    watchlist = get_watchlist(repository, settings)
    limit_per_request = MAX_CANDLES_PER_REQUEST
    batches_per_cycle = settings.max_fetch_batches_per_cycle
    print(f"[FETCH] watchlist={watchlist} interval={settings.interval} batches_per_cycle={batches_per_cycle}")
    for i, symbol in enumerate(watchlist):
        if i > 0:
            time.sleep(settings.api_request_delay_seconds)
        before = repository.count_candles(symbol, settings.interval)
        candles = exchange.get_recent_candles(symbol, settings.interval, limit_per_request)
        if not candles:
            print(f"[FETCH] {symbol} API devolvio 0 velas")
            if i == 0:
                raise RuntimeError(f"API returned no candles for {symbol} {settings.interval}")
            continue
        raw = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in candles]
        repository.upsert_candles(symbol, settings.interval, raw)
        after_recent = repository.count_candles(symbol, settings.interval)
        print(f"[FETCH] {symbol} recientes: {len(candles)} -> DB antes={before} despues={after_recent}")
        oldest_ts_ms = int(candles[0].timestamp.timestamp() * 1000)
        batches_left = batches_per_cycle
        while batches_left > 0:
            time.sleep(settings.api_request_delay_seconds)
            older = exchange.fetch_candles_before(
                symbol, settings.interval, oldest_ts_ms - 1, limit_per_request
            )
            if not older:
                print(f"[FETCH] {symbol} fetch_candles_before devolvio 0")
                break
            raw_older = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in older]
            repository.upsert_candles(symbol, settings.interval, raw_older)
            batches_left -= 1
            after_batch = repository.count_candles(symbol, settings.interval)
            print(f"[FETCH] {symbol} batch older: +{len(older)} -> DB={after_batch}")
            if len(older) < limit_per_request:
                break
            oldest_ts_ms = int(older[0].timestamp.timestamp() * 1000)


def run_paper_cycle(
    settings: AppSettings,
    exchange: ExchangeAdapter,
    repository: TradeRepository,
    news_fetcher: CryptoPanicNewsFetcher | RssNewsFetcher | None,
    predictor: MLPredictor | None,
    outcome_feedback: OutcomeFeedback | None = None,
    skip_fetch: bool = False,
) -> dict:
    symbol = _current_symbol(repository, settings)
    n_stored = repository.count_candles(symbol, settings.interval)
    if not skip_fetch:
        limit = MAX_CANDLES_PER_REQUEST
        fresh = exchange.get_recent_candles(symbol, settings.interval, limit)
        if not fresh:
            print(f"[PAPER] {symbol} no_candles from API")
            return {"ok": False, "reason": "no_candles", "symbol": symbol}
        raw = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in fresh]
        repository.upsert_candles(symbol, settings.interval, raw)

    stored = repository.get_candles(symbol, settings.interval, limit=n_stored)
    candles = _stored_to_candles(stored)
    if len(candles) < 60:
        print(f"[PAPER] {symbol} not_enough_candles stored={len(candles)}")
        return {"ok": False, "reason": "not_enough_candles", "symbol": symbol, "candles_stored": len(candles)}

    sentiment_score = None
    if settings.sentiment_enabled and news_fetcher:
        try:
            items = news_fetcher.fetch_news(limit=15)
            sentiment_score = news_fetcher.aggregate_sentiment(items)
        except Exception:
            pass

    feats = None
    ml_prob_up = None
    atr_value = None
    if len(stored) >= 15:
        closes_atr = [r[4] for r in stored]
        highs_atr = [r[2] for r in stored]
        lows_atr = [r[3] for r in stored]
        atr_value = last_defined(atr_series(highs_atr, lows_atr, closes_atr, 14))
    if predictor is not None and len(stored) >= predictor.min_samples + predictor.horizon + 60:
        closes = [r[4] for r in stored]
        highs = [r[2] for r in stored]
        lows = [r[3] for r in stored]
        volumes = [r[5] for r in stored]
        if not predictor.is_fitted:
            predictor.fit(closes, volumes, highs, lows, outcome_feedback=outcome_feedback)
        if predictor.is_fitted:
            vol_avg = sum(volumes[-21:-1]) / 20 if len(volumes) >= 21 else (sum(volumes) / len(volumes) if volumes else 1.0)
            feats = build_features_from_ohlcv(closes, highs, lows, volumes, vol_avg)
            if feats is not None:
                ml_prob_up = predictor.predict_probability_up(feats, outcome_feedback)
                if outcome_feedback is not None:
                    ml_prob_up = outcome_feedback.dampen_probability_up(ml_prob_up or 0.5, feats.to_vector())

    signal = evaluate_signal(candles, sentiment_score=sentiment_score, ml_prob_up=ml_prob_up)

    event = repository.save_signal_event(
        symbol=symbol,
        action=signal.action,
        score=signal.score,
        reason="; ".join(signal.reasons),
        market_price=candles[-1].close,
        source="composite",
        sentiment_score=sentiment_score,
        ml_prob_up=ml_prob_up,
        indicators=signal.indicators if signal.indicators else None,
        entry_features_json=feats.to_vector() if feats else None,
    )

    entry_price = candles[-1].close
    execution_dict = {
        "action": "HOLD",
        "message": "Prediction-only mode: no paper/real trading execution",
    }
    if not settings.prediction_only_mode:
        manager = PaperOrderManager(
            repository=repository,
            initial_capital=settings.initial_capital,
            risk_per_trade=settings.risk_per_trade,
            max_position_pct=settings.max_position_pct,
            stop_loss_pct=settings.stop_loss_pct,
            take_profit_pct=settings.take_profit_pct,
            max_open_trades=settings.max_open_trades,
            max_daily_loss_pct=settings.max_daily_loss_pct,
            cooldown_after_loss_minutes=settings.cooldown_after_loss_minutes,
            interval=settings.interval,
            commission_pct=settings.commission_pct,
            slippage_pct=settings.slippage_pct,
        )
        result = manager.process_signal(
            symbol=symbol,
            signal=signal,
            market_price=candles[-1].close,
            occurred_at=candles[-1].timestamp,
            signal_event_id=event.id,
            atr=atr_value,
        )

        if result.closed_trade is not None:
            t = result.closed_trade
            if t.entry_signal_id is not None and outcome_feedback is not None:
                outcome_feedback.record_outcome(t.entry_signal_id)
            pnl = getattr(t, "realized_pnl_net", None) or ((t.exit_price or 0) - t.entry_price) * t.quantity
            if pnl < 0 and t.closed_at is not None:
                repository.set_runtime_flag(f"last_loss_at_{symbol}", str(t.closed_at.timestamp()))

        execution_dict = {"action": result.action, "message": result.message}
        capital = manager.current_capital()
    else:
        summary = repository.performance_summary()
        capital = settings.initial_capital + summary.realized_pnl

    sl_pct, tp_pct = scale_risk_pct_for_interval(
        settings.stop_loss_pct,
        settings.take_profit_pct,
        settings.interval,
    )
    plan = build_risk_plan(
        capital=capital,
        entry_price=entry_price,
        risk_per_trade=settings.risk_per_trade,
        stop_loss_pct=sl_pct,
        take_profit_pct=tp_pct,
        max_position_pct=settings.max_position_pct,
        action=signal.action,
    )
    stored_count = repository.count_candles(symbol, settings.interval)
    return {
        "ok": True,
        "symbol": symbol,
        "signal": asdict(signal),
        "execution": execution_dict,
        "candles_stored": stored_count,
        "predictor_fitted": predictor.is_fitted if predictor else False,
        "sentiment_score": sentiment_score,
        "ml_prob_up": ml_prob_up,
        "entry_price": entry_price,
        "stop_loss_price": plan.stop_loss_price,
        "take_profit_price": plan.take_profit_price,
        "interval": settings.interval,
    }

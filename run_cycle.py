from __future__ import annotations

import time
from dataclasses import asdict

from ai.outcome_feedback import OutcomeFeedback
from ai.predictor import MLPredictor, build_features_from_ohlcv
from config.settings import AppSettings
from data.news_fetcher import CryptoPanicNewsFetcher
from data.rss_news_fetcher import RssNewsFetcher
from db.repository import TradeRepository
from strategy.risk import build_risk_plan
from strategy.strategy import evaluate_signal
from trading.exchange_api import ExchangeAdapter
from trading.order_manager import PaperOrderManager

MAX_CANDLES_PER_REQUEST = 1000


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
    watchlist = get_watchlist(repository, settings)
    limit = max(settings.candle_limit, MAX_CANDLES_PER_REQUEST)
    target_stored = 2000
    for i, symbol in enumerate(watchlist):
        if i > 0:
            time.sleep(settings.api_request_delay_seconds)
        try:
            candles = exchange.get_recent_candles(symbol, settings.interval, limit)
            if candles:
                raw = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in candles]
                repository.upsert_candles(symbol, settings.interval, raw)
            stored = repository.get_candles(symbol, settings.interval, limit=3000)
            batches_left = max(0, settings.max_fetch_batches_per_cycle - 1)
            while len(stored) < target_stored and batches_left > 0 and len(stored) > 0:
                time.sleep(settings.api_request_delay_seconds)
                oldest_ts = stored[0][0]
                oldest_ts_ms = int(oldest_ts.timestamp() * 1000)
                older = exchange.fetch_candles_before(
                    symbol, settings.interval, oldest_ts_ms - 1, MAX_CANDLES_PER_REQUEST
                )
                if not older:
                    break
                raw_older = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in older]
                repository.upsert_candles(symbol, settings.interval, raw_older)
                stored = repository.get_candles(symbol, settings.interval, limit=3000)
                batches_left -= 1
                if len(older) < MAX_CANDLES_PER_REQUEST:
                    break
        except Exception:
            continue

    symbol = _current_symbol(repository, settings)
    stored = repository.get_candles(symbol, settings.interval, limit=2000)
    n_stored = len(stored)
    message = None
    if predictor is not None and n_stored >= predictor.min_samples + predictor.horizon + 60:
        last_train = repository.get_runtime_flag("last_ml_train_count")
        last_n = int(last_train) if last_train.isdigit() else 0
        retrain_interval = 300
        if not predictor.is_fitted or (n_stored - last_n >= retrain_interval):
            closes = [r[4] for r in stored]
            highs = [r[2] for r in stored]
            lows = [r[3] for r in stored]
            volumes = [r[5] for r in stored]
            if predictor.fit(closes, volumes, highs, lows, outcome_feedback=outcome_feedback):
                repository.set_runtime_flag("last_ml_train_count", str(n_stored))
                repository.set_runtime_flag("last_ml_train_symbol", symbol)
                predictor.save_state(repository, symbol, settings.interval)
                message = f"ML reentrenado: {symbol} | {n_stored} velas en DB | modelo guardado en BD."
    return message


def backfill_candles(
    settings: AppSettings,
    exchange: ExchangeAdapter,
    repository: TradeRepository,
    symbol: str,
    total_wanted: int = 3000,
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


def run_paper_cycle(
    settings: AppSettings,
    exchange: ExchangeAdapter,
    repository: TradeRepository,
    news_fetcher: CryptoPanicNewsFetcher | RssNewsFetcher | None,
    predictor: MLPredictor | None,
    outcome_feedback: OutcomeFeedback | None = None,
) -> dict:
    symbol = _current_symbol(repository, settings)
    limit = max(settings.candle_limit, MAX_CANDLES_PER_REQUEST)
    candles = exchange.get_recent_candles(symbol, settings.interval, limit)
    if not candles:
        return {"ok": False, "reason": "no_candles", "symbol": symbol}

    raw = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in candles]
    repository.upsert_candles(symbol, settings.interval, raw)

    sentiment_score = None
    if settings.sentiment_enabled and news_fetcher:
        try:
            items = news_fetcher.fetch_news(limit=15)
            sentiment_score = news_fetcher.aggregate_sentiment(items)
        except Exception:
            pass

    feats = None
    ml_prob_up = None
    if predictor is not None:
        stored = repository.get_candles(symbol, settings.interval, limit=2000)
        if len(stored) >= predictor.min_samples + predictor.horizon + 60:
            closes = [r[4] for r in stored]
            highs = [r[2] for r in stored]
            lows = [r[3] for r in stored]
            volumes = [r[5] for r in stored]
            if not predictor.is_fitted:
                predictor.fit(closes, volumes, highs, lows)
            if predictor.is_fitted:
                vol_avg = sum(volumes[-21:-1]) / 20 if len(volumes) >= 21 else (sum(volumes) / len(volumes) if volumes else 1.0)
                feats = build_features_from_ohlcv(closes, highs, lows, volumes, vol_avg)
                if feats is not None:
                    ml_prob_up = predictor.predict_probability_up(feats)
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
    )
    result = manager.process_signal(
        symbol=symbol,
        signal=signal,
        market_price=candles[-1].close,
        occurred_at=candles[-1].timestamp,
        signal_event_id=event.id,
    )

    if result.closed_trade is not None:
        t = result.closed_trade
        if t.entry_signal_id is not None and outcome_feedback is not None:
            outcome_feedback.record_outcome(t.entry_signal_id)
        pnl = ((t.exit_price or 0) - t.entry_price) * t.quantity
        if pnl < 0 and t.closed_at is not None:
            repository.set_runtime_flag(f"last_loss_at_{symbol}", str(t.closed_at.timestamp()))

    entry_price = candles[-1].close
    capital = manager.current_capital()
    plan = build_risk_plan(
        capital=capital,
        entry_price=entry_price,
        risk_per_trade=settings.risk_per_trade,
        stop_loss_pct=settings.stop_loss_pct,
        take_profit_pct=settings.take_profit_pct,
        max_position_pct=settings.max_position_pct,
    )
    stored_count = len(repository.get_candles(symbol, settings.interval, limit=1000))
    execution_dict = {"action": result.action, "message": result.message}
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

from __future__ import annotations

from dataclasses import asdict

from ai.predictor import MLPredictor, build_features_from_ohlcv
from config.settings import AppSettings
from data.news_fetcher import CryptoPanicNewsFetcher
from data.rss_news_fetcher import RssNewsFetcher
from db.repository import TradeRepository
from strategy.risk import build_risk_plan
from strategy.strategy import evaluate_signal
from trading.exchange_api import ExchangeAdapter
from trading.order_manager import PaperOrderManager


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
) -> str | None:
    watchlist = get_watchlist(repository, settings)
    for symbol in watchlist:
        try:
            candles = exchange.get_recent_candles(symbol, settings.interval, settings.candle_limit)
            if candles:
                raw = [(c.timestamp, c.open, c.high, c.low, c.close, c.volume) for c in candles]
                repository.upsert_candles(symbol, settings.interval, raw)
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
            if predictor.fit(closes, volumes, highs, lows):
                repository.set_runtime_flag("last_ml_train_count", str(n_stored))
                repository.set_runtime_flag("last_ml_train_symbol", symbol)
                message = f"ML reentrenado: {symbol} | {n_stored} velas en DB | modelo actualizado."
    return message


def backfill_candles(
    settings: AppSettings,
    exchange: ExchangeAdapter,
    repository: TradeRepository,
    symbol: str,
    total_wanted: int = 3000,
) -> int:
    interval = settings.interval
    limit_per_batch = min(1000, settings.candle_limit)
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
    return total


def run_paper_cycle(
    settings: AppSettings,
    exchange: ExchangeAdapter,
    repository: TradeRepository,
    news_fetcher: CryptoPanicNewsFetcher | RssNewsFetcher | None,
    predictor: MLPredictor | None,
) -> dict:
    symbol = _current_symbol(repository, settings)
    candles = exchange.get_recent_candles(symbol, settings.interval, settings.candle_limit)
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

    signal = evaluate_signal(candles, sentiment_score=sentiment_score, ml_prob_up=ml_prob_up)

    manager = PaperOrderManager(
        repository=repository,
        initial_capital=settings.initial_capital,
        risk_per_trade=settings.risk_per_trade,
        max_position_pct=settings.max_position_pct,
        stop_loss_pct=settings.stop_loss_pct,
        take_profit_pct=settings.take_profit_pct,
    )
    result = manager.process_signal(
        symbol=symbol,
        signal=signal,
        market_price=candles[-1].close,
        occurred_at=candles[-1].timestamp,
    )

    repository.save_signal_event(
        symbol=symbol,
        action=signal.action,
        score=signal.score,
        reason="; ".join(signal.reasons),
        market_price=candles[-1].close,
        source="composite",
        sentiment_score=sentiment_score,
    )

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
    return {
        "ok": True,
        "symbol": symbol,
        "signal": asdict(signal),
        "execution": asdict(result),
        "candles_stored": stored_count,
        "predictor_fitted": predictor.is_fitted if predictor else False,
        "sentiment_score": sentiment_score,
        "ml_prob_up": ml_prob_up,
        "entry_price": entry_price,
        "stop_loss_price": plan.stop_loss_price,
        "take_profit_price": plan.take_profit_price,
        "interval": settings.interval,
    }

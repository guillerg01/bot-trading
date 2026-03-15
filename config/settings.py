from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv


@dataclass(slots=True)
class AppSettings:
    mode: str
    symbol: str
    interval: str
    candle_limit: int
    loop_seconds: int
    initial_capital: float
    risk_per_trade: float
    max_position_pct: float
    stop_loss_pct: float
    take_profit_pct: float
    commission_pct: float
    slippage_pct: float
    max_open_trades: int
    max_daily_loss_pct: float
    cooldown_after_loss_minutes: int
    api_request_delay_seconds: float
    backfill_batch_delay_seconds: float
    max_fetch_batches_per_cycle: int
    news_fetch_delay_seconds: float
    database_url: str
    market_provider: str
    coinex_base_url: str
    bybit_base_url: str
    kucoin_base_url: str
    cryptopanic_base_url: str
    cryptopanic_api_key: str | None
    sentiment_enabled: bool
    telegram_bot_token: str | None
    telegram_allowed_chat_id: int | None
    telegram_status_interval_seconds: int
    ml_retrain_interval_seconds: int
    candle_fetch_interval_seconds: int
    max_candles_backfill: int
    max_candles_for_ml_training: int
    ml_model_backend: str
    ml_use_gpu: bool
    prediction_only_mode: bool
    min_alert_score: float
    min_strategy_score: float


def load_settings() -> AppSettings:
    load_dotenv()
    chat_id = os.getenv("TELEGRAM_ALLOWED_CHAT_ID")
    return AppSettings(
        mode=os.getenv("APP_MODE", "signal"),
        symbol=os.getenv("BOT_SYMBOL", "BTC-USDT"),
        interval=os.getenv("BOT_INTERVAL", "1hour"),
        candle_limit=int(os.getenv("BOT_CANDLE_LIMIT", "1000")),
        loop_seconds=int(os.getenv("BOT_LOOP_SECONDS", "10")),
        initial_capital=float(os.getenv("INITIAL_CAPITAL", "100")),
        risk_per_trade=float(os.getenv("RISK_PER_TRADE", "0.01")),
        max_position_pct=float(os.getenv("MAX_POSITION_PCT", "0.15")),
        stop_loss_pct=float(os.getenv("STOP_LOSS_PCT", "0.01")),
        take_profit_pct=float(os.getenv("TAKE_PROFIT_PCT", "0.01")),
        commission_pct=float(os.getenv("COMMISSION_PCT", "0.001")),
        slippage_pct=float(os.getenv("SLIPPAGE_PCT", "0.0005")),
        max_open_trades=int(os.getenv("MAX_OPEN_TRADES", "2")),
        max_daily_loss_pct=float(os.getenv("MAX_DAILY_LOSS_PCT", "0.03")),
        cooldown_after_loss_minutes=int(os.getenv("COOLDOWN_AFTER_LOSS_MINUTES", "90")),
        api_request_delay_seconds=float(os.getenv("API_REQUEST_DELAY_SECONDS", "0.4")),
        backfill_batch_delay_seconds=float(os.getenv("BACKFILL_BATCH_DELAY_SECONDS", "1.0")),
        max_fetch_batches_per_cycle=int(os.getenv("MAX_FETCH_BATCHES_PER_CYCLE", "3")),
        news_fetch_delay_seconds=float(os.getenv("NEWS_FETCH_DELAY_SECONDS", "1.2")),
        database_url=os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg://bot_user:bot_pass@localhost:5432/bot_trading",
        ),
        market_provider=os.getenv("MARKET_PROVIDER", "coinex").lower(),
        coinex_base_url=os.getenv("COINEX_BASE_URL", "https://api.coinex.com/v2"),
        bybit_base_url=os.getenv("BYBIT_BASE_URL", "https://api.bybit.com"),
        kucoin_base_url=os.getenv("KUCOIN_BASE_URL", "https://api.kucoin.com"),
        cryptopanic_base_url=os.getenv("CRYPTOPANIC_BASE_URL", "https://cryptopanic.com/api/v1/posts/"),
        cryptopanic_api_key=os.getenv("CRYPTOPANIC_API_KEY") or None,
        sentiment_enabled=os.getenv("SENTIMENT_ENABLED", "true").lower() in {"1", "true", "yes", "on"},
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN") or None,
        telegram_allowed_chat_id=int(chat_id) if chat_id else None,
        telegram_status_interval_seconds=int(os.getenv("TELEGRAM_STATUS_INTERVAL_SECONDS", "300")),
        ml_retrain_interval_seconds=int(os.getenv("ML_RETRAIN_INTERVAL_SECONDS", "60")),
        candle_fetch_interval_seconds=int(os.getenv("CANDLE_FETCH_INTERVAL_SECONDS", "60")),
        max_candles_backfill=int(os.getenv("MAX_CANDLES_BACKFILL", "50000")),
        max_candles_for_ml_training=int(os.getenv("MAX_CANDLES_FOR_ML_TRAINING", "12000")),
        ml_model_backend=os.getenv("ML_MODEL_BACKEND", "auto").lower(),
        ml_use_gpu=os.getenv("ML_USE_GPU", "true").lower() in {"1", "true", "yes", "on"},
        prediction_only_mode=os.getenv("PREDICTION_ONLY_MODE", "true").lower() in {"1", "true", "yes", "on"},
        min_alert_score=float(os.getenv("MIN_ALERT_SCORE", "0.58")),
        min_strategy_score=float(os.getenv("MIN_STRATEGY_SCORE", "0.52")),
    )

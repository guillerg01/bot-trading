from __future__ import annotations

import argparse
import builtins
import json
from dataclasses import asdict
from datetime import datetime


# ── Timestamps globales en consola ─────────────────────────────────────────
_original_print = builtins.print

def _timestamped_print(*args, **kwargs):
    now = datetime.now().strftime("%H:%M:%S")
    _original_print(f"[{now}]", *args, **kwargs)

builtins.print = _timestamped_print
# ───────────────────────────────────────────────────────────────────────────


from ai.outcome_feedback import OutcomeFeedback
from ai.predictor import MLPredictor
from backtesting.engine import BacktestEngine
from backtesting.walk_forward import run_walk_forward
from bot.telegram_bot import TelegramController
from config.settings import AppSettings, load_settings
from data.market_fetcher import BybitMarketFetcher, CoinExMarketFetcher, KuCoinMarketFetcher
from data.news_fetcher import CryptoPanicNewsFetcher
from data.rate_limit import RateLimiter
from data.rss_news_fetcher import RssNewsFetcher
from db.repository import TradeRepository
from run_cycle import run_paper_cycle
from strategy.strategy import evaluate_signal
from trading.exchange_api import ExchangeAdapter

MAX_CANDLES_PER_REQUEST = 1000


def _build_fetcher(settings: AppSettings):
    if settings.market_provider == "coinex":
        return CoinExMarketFetcher(settings.coinex_base_url)
    if settings.market_provider == "kucoin":
        return KuCoinMarketFetcher(settings.kucoin_base_url)
    return BybitMarketFetcher(settings.bybit_base_url)


def main() -> None:
    settings = load_settings()
    parser = build_parser()
    args = parser.parse_args()

    repository = TradeRepository(settings.database_url)
    fetcher = _build_fetcher(settings)
    rate_limiter = RateLimiter(settings.api_request_delay_seconds)
    exchange = ExchangeAdapter(fetcher, rate_limiter)

    if args.command == "init-db":
        repository.create_tables()
        print("Database initialized")
        return

    repository.create_tables()

    if args.command == "signal":
        limit = max(settings.candle_limit, MAX_CANDLES_PER_REQUEST)
        candles = exchange.get_recent_candles(settings.symbol, settings.interval, limit)
        signal = evaluate_signal(candles)
        print(json.dumps(asdict(signal), indent=2))
        return

    if args.command == "backtest":
        limit = max(settings.candle_limit, MAX_CANDLES_PER_REQUEST)
        candles = exchange.get_recent_candles(settings.symbol, settings.interval, limit)
        engine = BacktestEngine(
            initial_capital=settings.initial_capital,
            risk_per_trade=settings.risk_per_trade,
            max_position_pct=settings.max_position_pct,
            stop_loss_pct=settings.stop_loss_pct,
            take_profit_pct=settings.take_profit_pct,
            commission_pct=settings.commission_pct,
            slippage_pct=settings.slippage_pct,
        )
        result = engine.run(candles, execute_next_bar=True)
        payload = {
            "total_profit": result.total_profit,
            "win_rate": result.win_rate,
            "profit_factor": result.profit_factor,
            "max_drawdown": result.max_drawdown,
            "expectancy": result.expectancy,
            "sharpe_ratio": result.sharpe_ratio,
            "sortino_ratio": result.sortino_ratio,
            "avg_win": result.avg_win,
            "avg_loss": result.avg_loss,
            "trades": len(result.trades),
        }
        print(json.dumps(payload, indent=2))
        return

    if args.command == "ml-walkforward-backtest":
        limit = max(settings.candle_limit, MAX_CANDLES_PER_REQUEST)
        candles = exchange.get_recent_candles(settings.symbol, settings.interval, limit)
        n_folds = args.folds
        folds = run_walk_forward(
            candles,
            n_folds=n_folds,
            initial_capital=settings.initial_capital,
            risk_per_trade=settings.risk_per_trade,
            max_position_pct=settings.max_position_pct,
            stop_loss_pct=settings.stop_loss_pct,
            take_profit_pct=settings.take_profit_pct,
            commission_pct=settings.commission_pct,
            slippage_pct=settings.slippage_pct,
        )
        payload = {
            "symbol": settings.symbol,
            "interval": settings.interval,
            "n_folds": n_folds,
            "folds": [
                {
                    "fold": f.fold,
                    "train_size": f.train_size,
                    "test_size": f.test_size,
                    "total_profit": f.total_profit,
                    "win_rate": f.win_rate,
                    "profit_factor": f.profit_factor,
                    "max_drawdown": f.max_drawdown,
                    "trades": f.trades,
                    "sharpe_ratio": f.sharpe_ratio,
                }
                for f in folds
            ],
            "avg_profit": sum(f.total_profit for f in folds) / len(folds) if folds else 0,
            "avg_sharpe": sum(f.sharpe_ratio for f in folds) / len(folds) if folds else 0,
        }
        print(json.dumps(payload, indent=2))
        return

    if settings.cryptopanic_api_key:
        news_fetcher = CryptoPanicNewsFetcher(
            settings.cryptopanic_base_url,
            settings.cryptopanic_api_key,
        )
    else:
        news_fetcher = RssNewsFetcher(delay_between_feeds_seconds=settings.news_fetch_delay_seconds)
    predictor = MLPredictor(
        horizon=5,
        min_samples=100,
        use_triple_barrier=True,
        tp_atr_mult=1.2,
        sl_atr_mult=0.8,
        barrier_max_bars=120,
        model_backend=settings.ml_model_backend,
        use_gpu=settings.ml_use_gpu,
    )
    predictor.load_state(repository)
    outcome_feedback = OutcomeFeedback(repository)

    if args.command == "paper-cycle":
        result = run_paper_cycle(settings, exchange, repository, news_fetcher, predictor, outcome_feedback)
        print(json.dumps(result, indent=2))
        return

    if args.command == "signal-full":
        result = run_paper_cycle(settings, exchange, repository, news_fetcher, predictor, outcome_feedback)
        if not result.get("ok"):
            print(json.dumps(result, indent=2))
            return
        s = result["signal"]
        print("--- SIGNAL COMPLETO (tecnico + noticias + ML) ---")
        print(f"Accion: {s['action']}  Score: {s['score']:.2f}")
        print(f"Razones: {', '.join(s['reasons'])}")
        print(f"Sentimiento noticias: {result.get('sentiment_score')}")
        print(f"ML entrenado: {result.get('predictor_fitted')}  Prob. subida: {result.get('ml_prob_up')}")
        print(f"Velas en DB: {result.get('candles_stored')}")
        print(f"Ejecucion: {result['execution']['action']} - {result['execution']['message']}")
        print("-----------------------------------------------")
        return

    if args.command == "test":
        import time
        print("Inicializando DB...")
        repository.create_tables()
        print("Ejecutando 3 ciclos (cada 2s) para ver senal, entrenamiento y ejecucion.\n")
        for i in range(3):
            result = run_paper_cycle(settings, exchange, repository, news_fetcher, predictor, outcome_feedback)
            if not result.get("ok"):
                print(f"Ciclo {i+1}: ERROR - {result}")
                continue
            s = result["signal"]
            ex = result["execution"]
            print(f"[Ciclo {i+1}] Senal: {s['action']} (score={s['score']:.2f}) | "
                  f"Sentimiento: {result.get('sentiment_score')} | "
                  f"ML entrenado: {result.get('predictor_fitted')} prob_up: {result.get('ml_prob_up')} | "
                  f"Velas DB: {result.get('candles_stored')} | "
                  f"Ejecucion: {ex['action']} - {ex['message']}")
            if i < 2:
                time.sleep(2)
        print("\nListo. Para ver ultimas senales: python -m main paper-cycle (o revisar tabla signal_events en la DB).")
        return

    if args.command == "telegram":
        if not settings.telegram_bot_token:
            raise ValueError("TELEGRAM_BOT_TOKEN is required for telegram mode")
        print("[BOT] Iniciando Telegram bot...")
        print(f"[BOT] Par={settings.symbol} interval={settings.interval} ML cargado={predictor.is_fitted}")
        controller = TelegramController(
            token=settings.telegram_bot_token,
            allowed_chat_id=settings.telegram_allowed_chat_id,
            repository=repository,
            symbol=settings.symbol,
            settings=settings,
            exchange=exchange,
            news_fetcher=news_fetcher,
            predictor=predictor,
            outcome_feedback=outcome_feedback,
        )
        app = controller.build_application()
        print("[BOT] Polling iniciado. Consola en modo debug.")
        app.run_polling()
        return


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Trading bot MVP")
    parser.add_argument(
        "command",
        choices=["init-db", "signal", "signal-full", "backtest", "ml-walkforward-backtest", "paper-cycle", "test", "telegram"],
        help="Execution mode",
    )
    parser.add_argument("--folds", type=int, default=5, help="Folds for ml-walkforward-backtest")
    return parser


if __name__ == "__main__":
    main()

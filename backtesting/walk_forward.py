from __future__ import annotations

from dataclasses import dataclass

from ai.predictor import MLPredictor
from backtesting.engine import BacktestEngine
from data.market_fetcher import Candle


@dataclass(slots=True)
class FoldResult:
    fold: int
    train_size: int
    test_size: int
    total_profit: float
    win_rate: float
    profit_factor: float
    max_drawdown: float
    trades: int
    sharpe_ratio: float


def run_walk_forward(
    candles: list[Candle],
    n_folds: int = 5,
    initial_capital: float = 1000.0,
    risk_per_trade: float = 0.02,
    max_position_pct: float = 0.20,
    stop_loss_pct: float = 0.01,
    take_profit_pct: float = 0.03,
    commission_pct: float = 0.001,
    slippage_pct: float = 0.0005,
) -> list[FoldResult]:
    n = len(candles)
    min_train = 200
    min_test = 100
    if n < min_train + min_test:
        return []
    step = max(min_test, (n - min_train) // n_folds)
    results: list[FoldResult] = []
    for fold in range(n_folds):
        train_end = min(min_train + fold * step, n - min_test)
        test_end = min(train_end + step, n)
        if test_end - train_end < 60:
            continue
        train_candles = candles[:train_end]
        test_candles = candles[train_end:test_end]
        if len(train_candles) < 100 or len(test_candles) < 60:
            continue
        predictor = MLPredictor(horizon=5, min_samples=100, use_triple_barrier=True, barrier_max_bars=24)
        closes = [c.close for c in train_candles]
        highs = [c.high for c in train_candles]
        lows = [c.low for c in train_candles]
        volumes = [c.volume for c in train_candles]
        if not predictor.fit(closes, volumes, highs, lows):
            continue
        engine = BacktestEngine(
            initial_capital=initial_capital,
            risk_per_trade=risk_per_trade,
            max_position_pct=max_position_pct,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
        )
        bt = engine.run(
            test_candles,
            execute_next_bar=True,
            warm_candles=train_candles,
            predictor=predictor,
        )
        results.append(
            FoldResult(
                fold=fold,
                train_size=len(train_candles),
                test_size=len(test_candles),
                total_profit=bt.total_profit,
                win_rate=bt.win_rate,
                profit_factor=bt.profit_factor,
                max_drawdown=bt.max_drawdown,
                trades=len(bt.trades),
                sharpe_ratio=bt.sharpe_ratio,
            )
        )
    return results

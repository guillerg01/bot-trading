from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from data.market_fetcher import Candle
from strategy.risk import build_risk_plan
from strategy.strategy import evaluate_signal


@dataclass(slots=True)
class BacktestTrade:
    entry_price: float
    exit_price: float
    quantity: float
    pnl: float
    reason: str


@dataclass(slots=True)
class BacktestResult:
    total_profit: float
    win_rate: float
    profit_factor: float
    max_drawdown: float
    expectancy: float
    sharpe_ratio: float
    trades: list[BacktestTrade]


class BacktestEngine:
    def __init__(
        self,
        initial_capital: float,
        risk_per_trade: float,
        max_position_pct: float,
        stop_loss_pct: float,
        take_profit_pct: float,
    ) -> None:
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct

    def run(self, candles: list[Candle]) -> BacktestResult:
        capital = self.initial_capital
        equity_curve = [capital]
        trades: list[BacktestTrade] = []
        open_position: dict[str, float] | None = None

        for index in range(60, len(candles)):
            candle = candles[index]
            history = candles[: index + 1]

            if open_position is not None:
                stop_loss_hit = candle.low <= open_position["stop_loss_price"]
                take_profit_hit = candle.high >= open_position["take_profit_price"]
                if stop_loss_hit or take_profit_hit:
                    exit_price = open_position["take_profit_price"] if take_profit_hit else open_position["stop_loss_price"]
                    pnl = (exit_price - open_position["entry_price"]) * open_position["quantity"]
                    capital += pnl
                    trades.append(
                        BacktestTrade(
                            entry_price=open_position["entry_price"],
                            exit_price=exit_price,
                            quantity=open_position["quantity"],
                            pnl=pnl,
                            reason="take_profit" if take_profit_hit else "stop_loss",
                        )
                    )
                    open_position = None

            signal = evaluate_signal(history)
            if open_position is None and signal.action == "BUY":
                plan = build_risk_plan(
                    capital=capital,
                    entry_price=candle.close,
                    risk_per_trade=self.risk_per_trade,
                    stop_loss_pct=self.stop_loss_pct,
                    take_profit_pct=self.take_profit_pct,
                    max_position_pct=self.max_position_pct,
                )
                open_position = {
                    "entry_price": candle.close,
                    "quantity": plan.quantity,
                    "stop_loss_price": plan.stop_loss_price,
                    "take_profit_price": plan.take_profit_price,
                }
            elif open_position is not None and signal.action == "SELL":
                exit_price = candle.close
                pnl = (exit_price - open_position["entry_price"]) * open_position["quantity"]
                capital += pnl
                trades.append(
                    BacktestTrade(
                        entry_price=open_position["entry_price"],
                        exit_price=exit_price,
                        quantity=open_position["quantity"],
                        pnl=pnl,
                        reason="signal_sell",
                    )
                )
                open_position = None

            unrealized = 0.0
            if open_position is not None:
                unrealized = (candle.close - open_position["entry_price"]) * open_position["quantity"]
            equity_curve.append(capital + unrealized)

        if open_position is not None:
            last_close = candles[-1].close
            pnl = (last_close - open_position["entry_price"]) * open_position["quantity"]
            capital += pnl
            trades.append(
                BacktestTrade(
                    entry_price=open_position["entry_price"],
                    exit_price=last_close,
                    quantity=open_position["quantity"],
                    pnl=pnl,
                    reason="forced_close",
                )
            )
            equity_curve.append(capital)

        return BacktestResult(
            total_profit=capital - self.initial_capital,
            win_rate=_win_rate(trades),
            profit_factor=_profit_factor(trades),
            max_drawdown=_max_drawdown(equity_curve),
            expectancy=_expectancy(trades),
            sharpe_ratio=_sharpe_ratio(equity_curve),
            trades=trades,
        )


def _win_rate(trades: list[BacktestTrade]) -> float:
    if not trades:
        return 0.0
    winners = sum(1 for trade in trades if trade.pnl > 0)
    return winners / len(trades)


def _profit_factor(trades: list[BacktestTrade]) -> float:
    gross_profit = sum(trade.pnl for trade in trades if trade.pnl > 0)
    gross_loss = abs(sum(trade.pnl for trade in trades if trade.pnl < 0))
    if gross_loss == 0:
        return gross_profit if gross_profit > 0 else 0.0
    return gross_profit / gross_loss


def _max_drawdown(equity_curve: list[float]) -> float:
    peak = equity_curve[0]
    drawdown = 0.0
    for equity in equity_curve:
        peak = max(peak, equity)
        current_drawdown = (peak - equity) / peak if peak else 0.0
        drawdown = max(drawdown, current_drawdown)
    return drawdown


def _expectancy(trades: list[BacktestTrade]) -> float:
    if not trades:
        return 0.0
    winners = [trade.pnl for trade in trades if trade.pnl > 0]
    losers = [abs(trade.pnl) for trade in trades if trade.pnl < 0]
    win_probability = len(winners) / len(trades)
    loss_probability = len(losers) / len(trades)
    average_win = sum(winners) / len(winners) if winners else 0.0
    average_loss = sum(losers) / len(losers) if losers else 0.0
    return (win_probability * average_win) - (loss_probability * average_loss)


def _sharpe_ratio(equity_curve: list[float]) -> float:
    if len(equity_curve) < 2:
        return 0.0
    returns = []
    for previous, current in zip(equity_curve[:-1], equity_curve[1:], strict=True):
        if previous == 0:
            continue
        returns.append((current - previous) / previous)
    if len(returns) < 2:
        return 0.0
    average_return = sum(returns) / len(returns)
    variance = sum((value - average_return) ** 2 for value in returns) / (len(returns) - 1)
    standard_deviation = sqrt(variance)
    if standard_deviation == 0:
        return 0.0
    return average_return / standard_deviation

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import TYPE_CHECKING

from ai.predictor import build_features_from_ohlcv
from data.market_fetcher import Candle
from strategy.risk import build_risk_plan
from strategy.strategy import evaluate_signal

if TYPE_CHECKING:
    from ai.predictor import MLPredictor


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
    sortino_ratio: float
    avg_win: float
    avg_loss: float
    trades: list[BacktestTrade]


class BacktestEngine:
    def __init__(
        self,
        initial_capital: float,
        risk_per_trade: float,
        max_position_pct: float,
        stop_loss_pct: float,
        take_profit_pct: float,
        commission_pct: float = 0.001,
        slippage_pct: float = 0.0005,
    ) -> None:
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

    def run(
        self,
        candles: list[Candle],
        execute_next_bar: bool = True,
        warm_candles: list[Candle] | None = None,
        predictor: "MLPredictor | None" = None,
    ) -> BacktestResult:
        capital = self.initial_capital
        equity_curve = [capital]
        trades: list[BacktestTrade] = []
        open_position: dict[str, float] | None = None
        pending_buy: dict | None = None
        if warm_candles:
            full_list = warm_candles + candles
            start_idx = max(0, 60 - len(warm_candles)) if len(warm_candles) < 60 else 0
        else:
            full_list = candles
            start_idx = 60

        for i in range(start_idx, len(candles)):
            candle = candles[i]
            history = full_list[: len(warm_candles or []) + i + 1] if warm_candles else candles[: i + 1]

            if open_position is not None:
                stop_loss_hit = candle.low <= open_position["stop_loss_price"]
                take_profit_hit = candle.high >= open_position["take_profit_price"]
                if stop_loss_hit or take_profit_hit:
                    raw_exit = open_position["take_profit_price"] if take_profit_hit else open_position["stop_loss_price"]
                    exit_price = raw_exit * (1 - self.slippage_pct)
                    exit_commission = open_position["quantity"] * exit_price * self.commission_pct
                    pnl = (exit_price - open_position["entry_price"]) * open_position["quantity"] - open_position["entry_commission"] - exit_commission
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

            if pending_buy is not None and open_position is None:
                entry_price_raw = candle.open if execute_next_bar else candle.close
                entry_price = entry_price_raw * (1 + self.slippage_pct)
                plan = build_risk_plan(
                    capital=capital,
                    entry_price=entry_price,
                    risk_per_trade=self.risk_per_trade,
                    stop_loss_pct=self.stop_loss_pct,
                    take_profit_pct=self.take_profit_pct,
                    max_position_pct=self.max_position_pct,
                )
                entry_commission = plan.quantity * entry_price * self.commission_pct
                open_position = {
                    "entry_price": entry_price,
                    "quantity": plan.quantity,
                    "stop_loss_price": plan.stop_loss_price,
                    "take_profit_price": plan.take_profit_price,
                    "entry_commission": entry_commission,
                }
                pending_buy = None

            ml_prob_up = None
            if predictor is not None and predictor.is_fitted and len(history) >= 60:
                closes_h = [c.close for c in history]
                highs_h = [c.high for c in history]
                lows_h = [c.low for c in history]
                volumes_h = [c.volume for c in history]
                vol_avg = sum(volumes_h[-21:-1]) / 20 if len(volumes_h) >= 21 else (sum(volumes_h) / len(volumes_h) if volumes_h else 1.0)
                feats = build_features_from_ohlcv(closes_h, highs_h, lows_h, volumes_h, vol_avg)
                if feats is not None:
                    ml_prob_up = predictor.predict_probability_up(feats)
            signal = evaluate_signal(history, ml_prob_up=ml_prob_up)
            if open_position is None and pending_buy is None and signal.action == "BUY":
                if execute_next_bar:
                    pending_buy = {}
                else:
                    entry_price_raw = candle.close
                    entry_price = entry_price_raw * (1 + self.slippage_pct)
                    plan = build_risk_plan(
                        capital=capital,
                        entry_price=entry_price,
                        risk_per_trade=self.risk_per_trade,
                        stop_loss_pct=self.stop_loss_pct,
                        take_profit_pct=self.take_profit_pct,
                        max_position_pct=self.max_position_pct,
                    )
                    entry_commission = plan.quantity * entry_price * self.commission_pct
                    open_position = {
                        "entry_price": entry_price,
                        "quantity": plan.quantity,
                        "stop_loss_price": plan.stop_loss_price,
                        "take_profit_price": plan.take_profit_price,
                        "entry_commission": entry_commission,
                    }
            elif open_position is not None and signal.action == "SELL":
                raw_exit = candle.close
                exit_price = raw_exit * (1 - self.slippage_pct)
                exit_commission = open_position["quantity"] * exit_price * self.commission_pct
                pnl = (exit_price - open_position["entry_price"]) * open_position["quantity"] - open_position["entry_commission"] - exit_commission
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
            exit_price = last_close * (1 - self.slippage_pct)
            exit_commission = open_position["quantity"] * exit_price * self.commission_pct
            pnl = (exit_price - open_position["entry_price"]) * open_position["quantity"] - open_position["entry_commission"] - exit_commission
            capital += pnl
            trades.append(
                BacktestTrade(
                    entry_price=open_position["entry_price"],
                    exit_price=exit_price,
                    quantity=open_position["quantity"],
                    pnl=pnl,
                    reason="forced_close",
                )
            )
            equity_curve.append(capital)

        avg_win, avg_loss = _avg_win_loss(trades)
        return BacktestResult(
            total_profit=capital - self.initial_capital,
            win_rate=_win_rate(trades),
            profit_factor=_profit_factor(trades),
            max_drawdown=_max_drawdown(equity_curve),
            expectancy=_expectancy(trades),
            sharpe_ratio=_sharpe_ratio(equity_curve),
            sortino_ratio=_sortino_ratio(equity_curve),
            avg_win=avg_win,
            avg_loss=avg_loss,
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


def _equity_returns(equity_curve: list[float]) -> list[float]:
    returns = []
    for previous, current in zip(equity_curve[:-1], equity_curve[1:], strict=True):
        if previous == 0:
            continue
        returns.append((current - previous) / previous)
    return returns


def _sharpe_ratio(equity_curve: list[float]) -> float:
    returns = _equity_returns(equity_curve)
    if len(returns) < 2:
        return 0.0
    average_return = sum(returns) / len(returns)
    variance = sum((r - average_return) ** 2 for r in returns) / (len(returns) - 1)
    std = sqrt(variance)
    return average_return / std if std else 0.0


def _sortino_ratio(equity_curve: list[float]) -> float:
    returns = _equity_returns(equity_curve)
    if len(returns) < 2:
        return 0.0
    average_return = sum(returns) / len(returns)
    downside = [r for r in returns if r < 0]
    if not downside:
        return average_return if average_return > 0 else 0.0
    downside_var = sum(r * r for r in downside) / len(downside)
    downside_std = sqrt(downside_var)
    return average_return / downside_std if downside_std else 0.0


def _avg_win_loss(trades: list[BacktestTrade]) -> tuple[float, float]:
    winners = [t.pnl for t in trades if t.pnl > 0]
    losers = [t.pnl for t in trades if t.pnl < 0]
    avg_win = sum(winners) / len(winners) if winners else 0.0
    avg_loss = abs(sum(losers) / len(losers)) if losers else 0.0
    return avg_win, avg_loss

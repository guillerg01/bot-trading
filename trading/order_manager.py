from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from db.repository import TradeRepository
from strategy.risk import (
    build_risk_plan,
    build_risk_plan_atr,
    interval_minutes,
    scale_risk_pct_for_interval,
)
from strategy.strategy import Signal

if TYPE_CHECKING:
    from db.models import PaperTrade


@dataclass(slots=True)
class ExecutionResult:
    action: str
    message: str
    closed_trade: "PaperTrade | None" = None


def _start_of_today_utc() -> datetime:
    now = datetime.now(UTC)
    return now.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=UTC)


class PaperOrderManager:
    def __init__(
        self,
        repository: TradeRepository,
        initial_capital: float,
        risk_per_trade: float,
        max_position_pct: float,
        stop_loss_pct: float,
        take_profit_pct: float,
        max_open_trades: int = 3,
        max_daily_loss_pct: float = 0.05,
        cooldown_after_loss_minutes: int = 60,
        interval: str = "1hour",
        commission_pct: float = 0.0,
        slippage_pct: float = 0.0,
    ) -> None:
        self.repository = repository
        self.initial_capital = initial_capital
        self.risk_per_trade = risk_per_trade
        self.max_position_pct = max_position_pct
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_open_trades = max_open_trades
        self.max_daily_loss_pct = max_daily_loss_pct
        self.cooldown_after_loss_minutes = cooldown_after_loss_minutes
        self.interval = interval or "1hour"
        self.commission_pct = commission_pct
        self.slippage_pct = slippage_pct

    def process_signal(
        self,
        symbol: str,
        signal: Signal,
        market_price: float,
        occurred_at: datetime | None = None,
        signal_event_id: int | None = None,
        atr: float | None = None,
    ) -> ExecutionResult:
        occurred_at = occurred_at or datetime.now(UTC)
        open_trade = self.repository.get_open_trade(symbol)

        if open_trade is not None:
            risk_close = self._maybe_close_from_risk(open_trade.id, open_trade.stop_loss_price, open_trade.take_profit_price, market_price, occurred_at, atr)
            if risk_close is not None:
                return risk_close
            if signal.action == "SELL":
                trade = self.repository.close_trade(
                    open_trade.id, market_price, "signal_sell", occurred_at,
                    commission_pct=self.commission_pct, slippage_pct=self.slippage_pct,
                )
                pnl = getattr(trade, "realized_pnl_net", None) or ((trade.exit_price or 0) - trade.entry_price) * trade.quantity
                return ExecutionResult("SELL", f"Closed trade #{trade.id} with pnl {pnl:.2f}", closed_trade=trade)
            return ExecutionResult("HOLD", "Open trade already active")

        if signal.action != "BUY":
            return ExecutionResult("HOLD", "No buy signal and no open trade")

        key = f"last_loss_at_{symbol}"
        last_loss_ts = self.repository.get_runtime_flag(key).strip()
        if last_loss_ts:
            try:
                ts = float(last_loss_ts)
                elapsed = (occurred_at.timestamp() - ts) / 60.0
                if elapsed < self.cooldown_after_loss_minutes:
                    return ExecutionResult("HOLD", f"Cooldown after loss ({self.cooldown_after_loss_minutes} min)")
            except ValueError:
                pass

        if self.repository.count_open_trades() >= self.max_open_trades:
            return ExecutionResult("HOLD", f"Max open trades ({self.max_open_trades}) reached")

        daily_pnl = self.repository.realized_pnl_since(_start_of_today_utc())
        equity = self.current_capital()
        if equity > 0 and daily_pnl < 0:
            loss_pct = -daily_pnl / equity
            if loss_pct >= self.max_daily_loss_pct:
                return ExecutionResult("HOLD", f"Daily loss limit reached ({loss_pct:.1%})")

        capital = self.current_capital()
        mins = interval_minutes(self.interval)
        scale = (mins / 60.0) ** 0.5
        if atr is not None and atr > 0:
            plan = build_risk_plan_atr(
                capital=capital,
                entry_price=market_price,
                atr=atr,
                risk_per_trade=self.risk_per_trade,
                stop_atr_mult=1.5 * scale,
                take_profit_atr_mult=2.0 * scale,
                max_position_pct=self.max_position_pct,
                action="BUY",
            )
        else:
            sl_pct, tp_pct = scale_risk_pct_for_interval(
                self.stop_loss_pct,
                self.take_profit_pct,
                self.interval,
            )
            plan = build_risk_plan(
                capital=capital,
                entry_price=market_price,
                risk_per_trade=self.risk_per_trade,
                stop_loss_pct=sl_pct,
                take_profit_pct=tp_pct,
                max_position_pct=self.max_position_pct,
                action="BUY",
            )
        if plan.quantity <= 0:
            return ExecutionResult("HOLD", "Risk plan returned zero quantity")

        trade = self.repository.open_trade(
            symbol=symbol,
            quantity=plan.quantity,
            entry_price=market_price,
            stop_loss_price=plan.stop_loss_price,
            take_profit_price=plan.take_profit_price,
            opened_at=occurred_at,
            entry_signal_id=signal_event_id,
        )
        return ExecutionResult(
            "BUY",
            f"Opened trade #{trade.id} qty={trade.quantity:.6f} entry={trade.entry_price:.2f}",
        )

    def current_capital(self) -> float:
        summary = self.repository.performance_summary()
        return self.initial_capital + summary.realized_pnl

    def _maybe_close_from_risk(
        self,
        trade_id: int,
        stop_loss_price: float,
        take_profit_price: float,
        market_price: float,
        occurred_at: datetime,
        atr: float | None = None,
    ) -> ExecutionResult | None:
        if market_price <= stop_loss_price:
            trade = self.repository.close_trade(
                trade_id, stop_loss_price, "stop_loss", occurred_at,
                commission_pct=self.commission_pct, slippage_pct=self.slippage_pct,
            )
            pnl = getattr(trade, "realized_pnl_net", None) or ((trade.exit_price or 0) - trade.entry_price) * trade.quantity
            return ExecutionResult("SELL", f"Stop loss triggered on trade #{trade.id} pnl {pnl:.2f}", closed_trade=trade)
        if market_price >= take_profit_price:
            trade = self.repository.close_trade(
                trade_id, take_profit_price, "take_profit", occurred_at,
                commission_pct=self.commission_pct, slippage_pct=self.slippage_pct,
            )
            pnl = getattr(trade, "realized_pnl_net", None) or ((trade.exit_price or 0) - trade.entry_price) * trade.quantity
            return ExecutionResult("SELL", f"Take profit triggered on trade #{trade.id} pnl {pnl:.2f}", closed_trade=trade)
            
        if atr is not None and atr > 0:
            from strategy.risk import calculate_trailing_stop
            scale = (interval_minutes(self.interval) / 60.0) ** 0.5
            new_sl = calculate_trailing_stop(
                current_price=market_price,
                highest_price_since_entry=market_price,
                lowest_price_since_entry=market_price,
                current_stop_loss=stop_loss_price,
                atr=atr,
                action="BUY",
                atr_mult=1.5 * scale,
            )
            # Como solo tenemos BUYS en este script, aseguramos que el Trailing Suba
            if new_sl > stop_loss_price and new_sl < market_price:
                self.repository.update_trade_stop_loss(trade_id, new_sl)

        return None

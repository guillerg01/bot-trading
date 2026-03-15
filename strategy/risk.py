from __future__ import annotations

import re
from dataclasses import dataclass


def interval_minutes(interval: str) -> float:
    s = (interval or "").strip().lower()
    if not s:
        return 60.0
    if s in ("1min", "1m"):
        return 1.0
    if s in ("2min", "2m", "2minutes"):
        return 2.0
    if s in ("3min", "3m"):
        return 3.0
    if s in ("5min", "5m"):
        return 5.0
    if s in ("15min", "15m"):
        return 15.0
    if s in ("30min", "30m"):
        return 30.0
    if s in ("1hour", "1h", "1hr"):
        return 60.0
    if s in ("2hour", "2h"):
        return 120.0
    if s in ("4hour", "4h"):
        return 240.0
    if s in ("6hour", "6h"):
        return 360.0
    if s in ("12hour", "12h"):
        return 720.0
    if s in ("1day", "1d"):
        return 1440.0
    if s in ("1week", "1w"):
        return 10080.0
    m = re.match(r"^(\d+)\s*(min|minute|minutes|m|hour|hours|h|hr|day|days|d)$", s)
    if m:
        num = float(m.group(1))
        unit = m.group(2)
        if unit in ("min", "minute", "minutes", "m"):
            return num
        if unit in ("hour", "hours", "h", "hr"):
            return num * 60.0
        if unit in ("day", "days", "d"):
            return num * 1440.0
    return 60.0


def scale_risk_pct_for_interval(
    stop_loss_pct: float,
    take_profit_pct: float,
    interval: str,
    min_pct: float = 0.0005,
    max_pct: float = 0.05,
) -> tuple[float, float]:
    mins = interval_minutes(interval)
    base_mins = 60.0
    scale = (mins / base_mins) ** 0.5
    sl = max(min_pct, min(max_pct, stop_loss_pct * scale))
    tp = max(min_pct, min(max_pct, take_profit_pct * scale))
    return sl, tp


@dataclass(slots=True)
class RiskPlan:
    risk_amount: float
    position_notional: float
    quantity: float
    stop_loss_price: float
    take_profit_price: float


def build_risk_plan(
    capital: float,
    entry_price: float,
    risk_per_trade: float,
    stop_loss_pct: float,
    take_profit_pct: float,
    max_position_pct: float,
    action: str = "BUY",
) -> RiskPlan:
    if capital <= 0 or entry_price <= 0:
        raise ValueError("capital and entry_price must be positive")
    if stop_loss_pct <= 0 or take_profit_pct <= 0:
        raise ValueError("stop_loss_pct and take_profit_pct must be positive")

    risk_amount = capital * risk_per_trade
    per_unit_loss = entry_price * stop_loss_pct
    quantity_by_risk = risk_amount / per_unit_loss
    max_notional = capital * max_position_pct
    max_quantity = max_notional / entry_price
    quantity = min(quantity_by_risk, max_quantity)
    position_notional = quantity * entry_price

    is_sell = action.upper() == "SELL"
    if is_sell:
        stop_loss_price = entry_price * (1 + stop_loss_pct)
        take_profit_price = entry_price * (1 - take_profit_pct)
    else:
        stop_loss_price = entry_price * (1 - stop_loss_pct)
        take_profit_price = entry_price * (1 + take_profit_pct)

    return RiskPlan(
        risk_amount=risk_amount,
        position_notional=position_notional,
        quantity=quantity,
        stop_loss_price=stop_loss_price,
        take_profit_price=take_profit_price,
    )


def build_risk_plan_atr(
    capital: float,
    entry_price: float,
    atr: float,
    risk_per_trade: float,
    stop_atr_mult: float = 1.5,
    take_profit_atr_mult: float = 2.0,
    max_position_pct: float = 0.20,
    action: str = "BUY",
) -> RiskPlan:
    if capital <= 0 or entry_price <= 0 or atr <= 0:
        raise ValueError("capital, entry_price and atr must be positive")
    stop_distance = stop_atr_mult * atr
    tp_distance = take_profit_atr_mult * atr
    risk_amount = capital * risk_per_trade
    quantity_by_risk = risk_amount / stop_distance
    max_notional = capital * max_position_pct
    max_quantity = max_notional / entry_price
    quantity = min(quantity_by_risk, max_quantity)
    position_notional = quantity * entry_price
    is_sell = action.upper() == "SELL"
    if is_sell:
        stop_loss_price = entry_price + stop_distance
        take_profit_price = entry_price - tp_distance
    else:
        stop_loss_price = entry_price - stop_distance
        take_profit_price = entry_price + tp_distance
    return RiskPlan(
        risk_amount=risk_amount,
        position_notional=position_notional,
        quantity=quantity,
        stop_loss_price=stop_loss_price,
        take_profit_price=take_profit_price,
    )


def calculate_trailing_stop(
    current_price: float,
    highest_price_since_entry: float,
    lowest_price_since_entry: float,
    current_stop_loss: float,
    atr: float,
    action: str = "BUY",
    atr_mult: float = 1.5,
) -> float:
    """
    Calculates the dynamic trailing stop loss based on ATR.
    For BUY: trailing stop moves UP as highest_price_since_entry increases.
    For SELL: trailing stop moves DOWN as lowest_price_since_entry decreases.
    """
    if atr <= 0:
        return current_stop_loss

    is_sell = action.upper() == "SELL"
    if is_sell:
        # For SELL, the stop loss can only DECREASE
        new_sl = lowest_price_since_entry + (atr * atr_mult)
        if new_sl < current_stop_loss:
            return new_sl
    else:
        # For BUY, the stop loss can only INCREASE
        new_sl = highest_price_since_entry - (atr * atr_mult)
        if new_sl > current_stop_loss:
            return new_sl
            
    return current_stop_loss

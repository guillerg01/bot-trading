from __future__ import annotations

from dataclasses import dataclass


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

    return RiskPlan(
        risk_amount=risk_amount,
        position_notional=position_notional,
        quantity=quantity,
        stop_loss_price=entry_price * (1 - stop_loss_pct),
        take_profit_price=entry_price * (1 + take_profit_pct),
    )

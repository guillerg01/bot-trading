from strategy.risk import build_risk_plan


def test_build_risk_plan_caps_position_size() -> None:
    plan = build_risk_plan(
        capital=1000,
        entry_price=100,
        risk_per_trade=0.02,
        stop_loss_pct=0.01,
        take_profit_pct=0.03,
        max_position_pct=0.20,
    )
    assert round(plan.position_notional, 2) == 200.00
    assert round(plan.quantity, 2) == 2.00
    assert round(plan.stop_loss_price, 2) == 99.00
    assert round(plan.take_profit_price, 2) == 103.00

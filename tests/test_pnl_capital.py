from datetime import UTC, datetime

from db.repository import TradeRepository
from trading.order_manager import PaperOrderManager, _start_of_today_utc


def test_close_trade_stores_net_pnl_and_summary_uses_it() -> None:
    repo = TradeRepository("sqlite:///:memory:")
    repo.create_tables()
    t = repo.open_trade(
        symbol="BTC-USDT",
        quantity=1.0,
        entry_price=100.0,
        stop_loss_price=99.0,
        take_profit_price=101.0,
    )
    pnl_gross = (102.0 - 100.0) * 1.0
    commission = 100.0 * 1.0 * 0.001 + 102.0 * 1.0 * 0.001
    slippage = 100.0 * 1.0 * 0.0005 + 102.0 * 1.0 * 0.0005
    expected_net = pnl_gross - commission - slippage
    closed = repo.close_trade(
        t.id, 102.0, "take_profit",
        commission_pct=0.001, slippage_pct=0.0005,
    )
    assert getattr(closed, "realized_pnl_net", None) is not None
    assert abs(closed.realized_pnl_net - expected_net) < 1e-6
    summary = repo.performance_summary()
    assert abs(summary.realized_pnl - expected_net) < 1e-6


def test_current_capital_is_initial_plus_net_realized() -> None:
    repo = TradeRepository("sqlite:///:memory:")
    repo.create_tables()
    manager = PaperOrderManager(
        repository=repo,
        initial_capital=1000.0,
        risk_per_trade=0.02,
        max_position_pct=0.20,
        stop_loss_pct=0.01,
        take_profit_pct=0.01,
        commission_pct=0.001,
        slippage_pct=0.0005,
    )
    assert manager.current_capital() == 1000.0
    t = repo.open_trade(
        symbol="BTC-USDT",
        quantity=2.0,
        entry_price=100.0,
        stop_loss_price=99.0,
        take_profit_price=101.0,
    )
    repo.close_trade(t.id, 101.0, "take_profit", commission_pct=0.001, slippage_pct=0.0005)
    expected_net = (101.0 - 100.0) * 2.0 - (100.0 * 2.0 * 0.001 + 101.0 * 2.0 * 0.001) - (100.0 * 2.0 * 0.0005 + 101.0 * 2.0 * 0.0005)
    assert abs(manager.current_capital() - (1000.0 + expected_net)) < 1e-4


def test_daily_loss_limit_uses_equity_not_initial_capital() -> None:
    repo = TradeRepository("sqlite:///:memory:")
    repo.create_tables()
    today = _start_of_today_utc()
    t = repo.open_trade(
        symbol="BTC-USDT",
        quantity=1.0,
        entry_price=100.0,
        stop_loss_price=99.0,
        take_profit_price=101.0,
    )
    repo.close_trade(
        t.id, 94.0, "stop_loss", closed_at=today,
        commission_pct=0.0, slippage_pct=0.0,
    )
    manager = PaperOrderManager(
        repository=repo,
        initial_capital=100.0,
        risk_per_trade=0.02,
        max_position_pct=0.20,
        stop_loss_pct=0.01,
        take_profit_pct=0.01,
        max_daily_loss_pct=0.06,
        commission_pct=0.0,
        slippage_pct=0.0,
    )
    assert manager.current_capital() == 94.0
    from strategy.strategy import Signal
    buy_signal = Signal(action="BUY", score=0.7, strategy_score=0.7, reasons=[], indicators={})
    result = manager.process_signal("BTC-USDT", buy_signal, market_price=99.0, occurred_at=datetime.now(UTC))
    assert result.action == "HOLD"
    assert "Daily loss" in result.message

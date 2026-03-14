from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from db.models import Base, OhlcvCandle, PaperTrade, RuntimeState, SignalEvent


@dataclass(slots=True)
class PerformanceSummary:
    realized_pnl: float
    total_trades: int
    open_trades: int


class TradeRepository:
    def __init__(self, database_url: str) -> None:
        connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
        self.engine = create_engine(database_url, future=True, connect_args=connect_args)
        self.session_factory = sessionmaker(bind=self.engine, future=True)

    def create_tables(self) -> None:
        Base.metadata.create_all(self.engine)

    def get_open_trade(self, symbol: str) -> PaperTrade | None:
        with self.session_factory() as session:
            query = select(PaperTrade).where(PaperTrade.symbol == symbol, PaperTrade.status == "OPEN")
            return session.scalar(query)

    def open_trade(
        self,
        symbol: str,
        quantity: float,
        entry_price: float,
        stop_loss_price: float,
        take_profit_price: float,
        opened_at: datetime | None = None,
    ) -> PaperTrade:
        trade = PaperTrade(
            symbol=symbol,
            status="OPEN",
            quantity=quantity,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            opened_at=opened_at or datetime.now(UTC),
        )
        with self.session_factory() as session:
            session.add(trade)
            session.commit()
            session.refresh(trade)
            return trade

    def close_trade(
        self,
        trade_id: int,
        exit_price: float,
        reason: str,
        closed_at: datetime | None = None,
    ) -> PaperTrade:
        with self.session_factory() as session:
            trade = session.get(PaperTrade, trade_id)
            if trade is None:
                raise ValueError(f"Trade {trade_id} not found")
            trade.status = "CLOSED"
            trade.exit_price = exit_price
            trade.closed_at = closed_at or datetime.now(UTC)
            trade.close_reason = reason
            session.commit()
            session.refresh(trade)
            return trade

    def list_trades(self, limit: int = 10) -> list[PaperTrade]:
        with self.session_factory() as session:
            query = select(PaperTrade).order_by(PaperTrade.opened_at.desc()).limit(limit)
            return list(session.scalars(query))

    def performance_summary(self) -> PerformanceSummary:
        with self.session_factory() as session:
            trades = list(session.scalars(select(PaperTrade)))
        realized_pnl = 0.0
        open_trades = 0
        for trade in trades:
            if trade.status == "OPEN":
                open_trades += 1
                continue
            realized_pnl += ((trade.exit_price or 0.0) - trade.entry_price) * trade.quantity
        return PerformanceSummary(realized_pnl=realized_pnl, total_trades=len(trades), open_trades=open_trades)

    def save_signal_event(
        self,
        symbol: str,
        action: str,
        score: float,
        reason: str,
        market_price: float,
        source: str = "composite",
        sentiment_score: float | None = None,
    ) -> SignalEvent:
        event = SignalEvent(
            symbol=symbol,
            action=action,
            score=score,
            reason=reason,
            market_price=market_price,
            source=source,
            sentiment_score=sentiment_score,
            created_at=datetime.now(UTC),
        )
        with self.session_factory() as session:
            session.add(event)
            session.commit()
            session.refresh(event)
            return event

    def list_signal_events(self, limit: int = 20) -> list[SignalEvent]:
        with self.session_factory() as session:
            query = select(SignalEvent).order_by(SignalEvent.created_at.desc()).limit(limit)
            return list(session.scalars(query))

    def set_runtime_flag(self, key: str, value: str) -> None:
        with self.session_factory() as session:
            state = session.get(RuntimeState, key)
            if state is None:
                state = RuntimeState(key=key, value=value, updated_at=datetime.now(UTC))
                session.add(state)
            else:
                state.value = value
                state.updated_at = datetime.now(UTC)
            session.commit()

    def get_runtime_flag(self, key: str, default: str = "") -> str:
        with self.session_factory() as session:
            state = session.get(RuntimeState, key)
            return state.value if state is not None else default

    def upsert_candles(
        self,
        symbol: str,
        interval: str,
        candles: list[tuple[datetime, float, float, float, float, float]],
    ) -> None:
        with self.session_factory() as session:
            for ts, o, h, l, c, v in candles:
                existing = session.scalar(
                    select(OhlcvCandle).where(
                        OhlcvCandle.symbol == symbol,
                        OhlcvCandle.interval == interval,
                        OhlcvCandle.timestamp == ts,
                    )
                )
                if existing:
                    existing.open, existing.high, existing.low, existing.close, existing.volume = o, h, l, c, v
                else:
                    session.add(
                        OhlcvCandle(
                            symbol=symbol,
                            interval=interval,
                            timestamp=ts,
                            open=o,
                            high=h,
                            low=l,
                            close=c,
                            volume=v,
                        )
                    )
            session.commit()

    def get_candles(self, symbol: str, interval: str, limit: int = 500) -> list[tuple[datetime, float, float, float, float, float]]:
        with self.session_factory() as session:
            query = (
                select(OhlcvCandle)
                .where(OhlcvCandle.symbol == symbol, OhlcvCandle.interval == interval)
                .order_by(OhlcvCandle.timestamp.asc())
                .limit(limit)
            )
            rows = list(session.scalars(query))
        return [(r.timestamp, r.open, r.high, r.low, r.close, r.volume) for r in rows]

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import create_engine, delete, func, inspect, select, text
from sqlalchemy.orm import Session, sessionmaker

from db.models import Base, MlModelState, OhlcvCandle, PaperTrade, RuntimeState, SignalEvent

_ADDED_COLUMNS = (
    ("paper_trades", "entry_signal_id", "INTEGER", "INTEGER"),
    ("paper_trades", "realized_pnl_net", "REAL", "REAL"),
    ("signal_events", "entry_features_json", "TEXT", "TEXT"),
    ("signal_events", "realized_pnl", "REAL", "REAL"),
    ("signal_events", "outcome_win", "INTEGER", "INTEGER"),
    ("signal_events", "outcome_closed_at", "DATETIME", "TIMESTAMP WITH TIME ZONE"),
    ("signal_events", "ml_prob_up", "REAL", "REAL"),
    ("signal_events", "indicators_json", "TEXT", "TEXT"),
)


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
        self._add_missing_columns()

    def _add_missing_columns(self) -> None:
        insp = inspect(self.engine)
        dialect = self.engine.dialect.name
        for item in _ADDED_COLUMNS:
            table, column = item[0], item[1]
            col_type = item[3] if dialect == "postgresql" else item[2]
            try:
                existing = [c["name"] for c in insp.get_columns(table)]
            except Exception:
                continue
            if column in existing:
                continue
            if dialect == "postgresql":
                sql = text(f'ALTER TABLE {table} ADD COLUMN "{column}" {col_type}')
            else:
                sql = text(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")
            with self.engine.connect() as conn:
                conn.execute(sql)
                conn.commit()
            insp = inspect(self.engine)

    def save_ml_state(
        self,
        symbol: str,
        interval: str,
        model_blob: bytes,
        scaler_blob: bytes,
    ) -> None:
        with self.session_factory() as session:
            session.execute(delete(MlModelState))
            session.add(
                MlModelState(
                    symbol=symbol,
                    interval=interval,
                    model_blob=model_blob,
                    scaler_blob=scaler_blob,
                    trained_at=datetime.now(UTC),
                )
            )
            session.commit()

    def load_ml_state(self) -> tuple[str, str, bytes, bytes] | None:
        with self.session_factory() as session:
            row = session.scalar(
                select(MlModelState).order_by(MlModelState.trained_at.desc()).limit(1)
            )
            if row is None:
                return None
            return (row.symbol, row.interval, row.model_blob, row.scaler_blob)

    def count_open_trades(self) -> int:
        with self.session_factory() as session:
            return session.scalar(select(func.count(PaperTrade.id)).where(PaperTrade.status == "OPEN")) or 0

    def realized_pnl_since(self, since: datetime) -> float:
        with self.session_factory() as session:
            rows = list(
                session.scalars(
                    select(PaperTrade).where(PaperTrade.status == "CLOSED", PaperTrade.closed_at >= since)
                )
            )
        total = 0.0
        for t in rows:
            if getattr(t, "realized_pnl_net", None) is not None:
                total += t.realized_pnl_net
            else:
                total += ((t.exit_price or 0.0) - t.entry_price) * t.quantity
        return total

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
        entry_signal_id: int | None = None,
    ) -> PaperTrade:
        trade = PaperTrade(
            symbol=symbol,
            status="OPEN",
            quantity=quantity,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            opened_at=opened_at or datetime.now(UTC),
            entry_signal_id=entry_signal_id,
        )
        with self.session_factory() as session:
            session.add(trade)
            session.commit()
            session.refresh(trade)
            return trade

    def update_trade_stop_loss(self, trade_id: int, new_stop_loss: float) -> None:
        with self.session_maker() as session:
            trade = session.execute(select(PaperTrade).where(PaperTrade.id == trade_id)).scalar_one_or_none()
            if trade and trade.status == "open":
                trade.stop_loss_price = new_stop_loss
                session.commit()

    def close_trade(
        self,
        trade_id: int,
        exit_price: float,
        reason: str,
        closed_at: datetime | None = None,
        commission_pct: float = 0.0,
        slippage_pct: float = 0.0,
    ) -> PaperTrade:
        closed_at = closed_at or datetime.now(UTC)
        with self.session_factory() as session:
            trade = session.get(PaperTrade, trade_id)
            if trade is None:
                raise ValueError(f"Trade {trade_id} not found")
            trade.status = "CLOSED"
            trade.exit_price = exit_price
            trade.closed_at = closed_at
            trade.close_reason = reason
            pnl_gross = (exit_price - trade.entry_price) * trade.quantity
            commission = (trade.entry_price * trade.quantity * commission_pct) + (exit_price * trade.quantity * commission_pct)
            slippage = (trade.entry_price * trade.quantity * slippage_pct) + (exit_price * trade.quantity * slippage_pct)
            pnl_net = pnl_gross - commission - slippage
            trade.realized_pnl_net = pnl_net
            win = 1 if pnl_net > 0 else 0
            if trade.entry_signal_id is not None:
                sig = session.get(SignalEvent, trade.entry_signal_id)
                if sig is not None:
                    sig.realized_pnl = pnl_net
                    sig.outcome_win = win
                    sig.outcome_closed_at = closed_at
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
            if getattr(trade, "realized_pnl_net", None) is not None:
                realized_pnl += trade.realized_pnl_net
            else:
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
        ml_prob_up: float | None = None,
        indicators: dict[str, float] | None = None,
        entry_features_json: list[float] | None = None,
    ) -> SignalEvent:
        indicators_json = json.dumps(indicators) if indicators else None
        features_str = json.dumps(entry_features_json) if entry_features_json is not None else None
        event = SignalEvent(
            symbol=symbol,
            action=action,
            score=score,
            reason=reason,
            market_price=market_price,
            source=source,
            sentiment_score=sentiment_score,
            ml_prob_up=ml_prob_up,
            indicators_json=indicators_json,
            entry_features_json=features_str,
            created_at=datetime.now(UTC),
        )
        with self.session_factory() as session:
            session.add(event)
            session.commit()
            session.refresh(event)
            return event

    def get_signal_event(self, signal_id: int) -> SignalEvent | None:
        with self.session_factory() as session:
            return session.get(SignalEvent, signal_id)

    def get_losing_outcome_vectors(self, limit: int = 500) -> list[list[float]]:
        vecs, _ = self.get_losing_outcome_vectors_with_ts(limit=limit)
        return vecs

    def get_losing_outcome_vectors_with_ts(self, limit: int = 500) -> tuple[list[list[float]], list[float]]:
        with self.session_factory() as session:
            rows = list(
                session.scalars(
                    select(SignalEvent).where(
                        SignalEvent.outcome_win == 0,
                        SignalEvent.entry_features_json.isnot(None),
                        SignalEvent.outcome_closed_at.isnot(None),
                    ).order_by(SignalEvent.outcome_closed_at.desc()).limit(limit)
                )
            )
        out: list[list[float]] = []
        timestamps: list[float] = []
        for s in rows:
            if s.entry_features_json:
                try:
                    out.append(json.loads(s.entry_features_json))
                    ts = s.outcome_closed_at.timestamp() if s.outcome_closed_at else 0.0
                    timestamps.append(ts)
                except (json.JSONDecodeError, TypeError):
                    pass
        return out, timestamps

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

    def count_candles(self, symbol: str, interval: str) -> int:
        with self.session_factory() as session:
            return session.scalar(
                select(func.count(OhlcvCandle.id)).where(
                    OhlcvCandle.symbol == symbol,
                    OhlcvCandle.interval == interval,
                )
            ) or 0

    def get_candles(self, symbol: str, interval: str, limit: int = 500) -> list[tuple[datetime, float, float, float, float, float]]:
        with self.session_factory() as session:
            query = (
                select(OhlcvCandle)
                .where(OhlcvCandle.symbol == symbol, OhlcvCandle.interval == interval)
                .order_by(OhlcvCandle.timestamp.desc())
                .limit(limit)
            )
            rows = list(session.scalars(query))
        return [(r.timestamp, r.open, r.high, r.low, r.close, r.volume) for r in reversed(rows)]

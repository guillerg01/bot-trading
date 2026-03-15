from __future__ import annotations

import json
from math import sqrt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from db.repository import TradeRepository

DECAY_HALFLIFE_DAYS = 30.0


class OutcomeFeedback:
    def __init__(
        self,
        repository: "TradeRepository",
        max_losers: int = 500,
        similarity_threshold: float = 0.25,
        dampen_per_similar: float = 0.08,
        decay_halflife_days: float = DECAY_HALFLIFE_DAYS,
    ) -> None:
        self._repository = repository
        self._max_losers = max_losers
        self._similarity_threshold = similarity_threshold
        self._dampen_per_similar = dampen_per_similar
        self._decay_halflife_days = decay_halflife_days
        self._losers: list[list[float]] = []
        self._loser_timestamps: list[float] = []
        self._load_losers_from_db()

    def _load_losers_from_db(self) -> None:
        self._losers, self._loser_timestamps = self._repository.get_losing_outcome_vectors_with_ts(limit=self._max_losers)

    def record_outcome(self, signal_id: int | None) -> None:
        if signal_id is None:
            return
        sig = self._repository.get_signal_event(signal_id)
        if sig is None or sig.realized_pnl is None or sig.realized_pnl >= 0:
            return
        if not sig.entry_features_json:
            return
        try:
            vec = json.loads(sig.entry_features_json)
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(vec, list) or len(vec) < 2:
            return
        ts = sig.outcome_closed_at.timestamp() if sig.outcome_closed_at else 0.0
        self._losers.append(vec)
        self._loser_timestamps.append(ts)
        if len(self._losers) > self._max_losers:
            self._losers = self._losers[-self._max_losers:]
            self._loser_timestamps = self._loser_timestamps[-self._max_losers:]

    def get_similar_losing_count(self, vector: list[float]) -> int:
        if not self._losers or not vector or len(vector) < 2:
            return 0
        n = len(vector)
        count = 0
        for loser in self._losers:
            if len(loser) != n:
                continue
            dist = sqrt(sum((a - b) ** 2 for a, b in zip(vector, loser, strict=True)) / n)
            if dist <= self._similarity_threshold:
                count += 1
        return count

    def dampen_probability_up(self, raw_prob: float, vector: list[float]) -> float:
        similar = self.get_similar_losing_count(vector)
        if similar == 0:
            return raw_prob
        dampen = min(0.35, similar * self._dampen_per_similar)
        return max(0.15, raw_prob - dampen)

    def _decay_weight(self, timestamp: float) -> float:
        if self._decay_halflife_days <= 0:
            return 1.0
        try:
            import time
            now = time.time()
            days_ago = (now - timestamp) / 86400.0
            return 0.5 ** (days_ago / self._decay_halflife_days)
        except Exception:
            return 1.0

    def get_penalty_score(self, vector: list[float]) -> float:
        if not self._losers or not vector or len(vector) < 2:
            return 0.0
        n = len(vector)
        weighted = 0.0
        total_weight = 0.0
        for i, loser in enumerate(self._losers):
            if len(loser) != n:
                continue
            dist = sqrt(sum((a - b) ** 2 for a, b in zip(vector, loser, strict=True)) / n)
            if dist <= self._similarity_threshold:
                w = self._decay_weight(self._loser_timestamps[i]) if i < len(self._loser_timestamps) else 1.0
                weighted += w
                total_weight += w
        if total_weight <= 0:
            return 0.0
        similar = weighted
        dampen = min(0.35, similar * self._dampen_per_similar)
        return min(1.0, dampen / 0.35)

    def get_loser_vectors(self, expected_length: int | None = None, max_vectors: int = 150) -> list[list[float]]:
        out = list(self._losers)
        if expected_length is not None:
            out = [v for v in out if len(v) == expected_length]
        return out[-max_vectors:] if len(out) > max_vectors else out

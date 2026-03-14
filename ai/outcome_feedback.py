from __future__ import annotations

import json
from math import sqrt
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from db.repository import TradeRepository


class OutcomeFeedback:
    def __init__(
        self,
        repository: "TradeRepository",
        max_losers: int = 500,
        similarity_threshold: float = 0.25,
        dampen_per_similar: float = 0.08,
    ) -> None:
        self._repository = repository
        self._max_losers = max_losers
        self._similarity_threshold = similarity_threshold
        self._dampen_per_similar = dampen_per_similar
        self._losers: list[list[float]] = []
        self._load_losers_from_db()

    def _load_losers_from_db(self) -> None:
        self._losers = self._repository.get_losing_outcome_vectors(limit=self._max_losers)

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
        self._losers.append(vec)
        if len(self._losers) > self._max_losers:
            self._losers = self._losers[-self._max_losers :]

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

    def get_loser_vectors(self, expected_length: int | None = None, max_vectors: int = 150) -> list[list[float]]:
        out = list(self._losers)
        if expected_length is not None:
            out = [v for v in out if len(v) == expected_length]
        return out[-max_vectors:] if len(out) > max_vectors else out

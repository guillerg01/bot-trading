from __future__ import annotations

import time
from typing import Optional


class RateLimiter:
    def __init__(self, min_interval_seconds: float = 0.4) -> None:
        self._min_interval = max(0.1, min_interval_seconds)
        self._last_ts: Optional[float] = None

    def wait(self) -> None:
        now = time.monotonic()
        if self._last_ts is not None:
            elapsed = now - self._last_ts
            if elapsed < self._min_interval:
                time.sleep(self._min_interval - elapsed)
            now = time.monotonic()
        self._last_ts = now

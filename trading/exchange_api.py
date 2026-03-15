from __future__ import annotations

from typing import Protocol

from data.market_fetcher import Candle
from data.rate_limit import RateLimiter


class MarketFetcherProtocol(Protocol):
    def fetch_candles(self, symbol: str, interval: str, limit: int) -> list[Candle]: ...
    def fetch_candles_before(self, symbol: str, interval: str, end_time_ms: int, limit: int) -> list[Candle]: ...


class ExchangeAdapter:
    def __init__(
        self,
        fetcher: MarketFetcherProtocol,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.fetcher = fetcher
        self.rate_limiter = rate_limiter

    def get_recent_candles(self, symbol: str, interval: str, limit: int) -> list[Candle]:
        if self.rate_limiter is not None:
            self.rate_limiter.wait()
        return self.fetcher.fetch_candles(symbol=symbol, interval=interval, limit=limit)

    def get_last_price(self, symbol: str, interval: str, limit: int = 2) -> float:
        candles = self.get_recent_candles(symbol=symbol, interval=interval, limit=limit)
        if not candles:
            raise ValueError("No market candles received")
        return candles[-1].close

    def fetch_candles_before(
        self, symbol: str, interval: str, end_time_ms: int, limit: int = 1000
    ) -> list[Candle]:
        if self.rate_limiter is not None:
            self.rate_limiter.wait()
        method = getattr(self.fetcher, "fetch_candles_before", None)
        if callable(method):
            return method(symbol, interval, end_time_ms, limit)
        return []

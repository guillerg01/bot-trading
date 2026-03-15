from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import requests


@dataclass(slots=True, frozen=True)
class Candle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


class KuCoinMarketFetcher:
    def __init__(self, base_url: str, timeout: int = 10) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def fetch_candles(self, symbol: str, interval: str, limit: int = 250) -> list[Candle]:
        response = requests.get(
            f"{self.base_url}/api/v1/market/candles",
            params={"symbol": symbol, "type": interval},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        rows = payload.get("data", [])[:limit]
        candles = [self._parse_row(row) for row in rows]
        candles.sort(key=lambda candle: candle.timestamp)
        return candles

    @staticmethod
    def _parse_row(row: list[str]) -> Candle:
        return Candle(
            timestamp=datetime.fromtimestamp(int(row[0]), tz=UTC),
            open=float(row[1]),
            close=float(row[2]),
            high=float(row[3]),
            low=float(row[4]),
            volume=float(row[5]),
        )


_INTERVAL_TO_BYBIT: dict[str, str | int] = {
    "1min": 1,
    "3min": 3,
    "5min": 5,
    "15min": 15,
    "30min": 30,
    "1hour": 60,
    "2hour": 120,
    "4hour": 240,
    "6hour": 360,
    "12hour": 720,
    "1day": "D",
    "1week": "W",
    "1month": "M",
}


class BybitMarketFetcher:
    def __init__(self, base_url: str, timeout: int = 10) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def fetch_candles(self, symbol: str, interval: str, limit: int = 250) -> list[Candle]:
        bybit_symbol = symbol.replace("-", "")
        bybit_interval = _INTERVAL_TO_BYBIT.get(interval, 60)
        response = requests.get(
            f"{self.base_url}/v5/market/kline",
            params={
                "category": "spot",
                "symbol": bybit_symbol,
                "interval": bybit_interval,
                "limit": min(limit, 1000),
            },
            timeout=self.timeout,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; rv:109.0) Gecko/20100101 Firefox/115.0"},
        )
        response.raise_for_status()
        data = response.json()
        if data.get("retCode", 0) != 0:
            raise RuntimeError(data.get("retMsg", "Bybit API error"))
        rows = data.get("result", {}).get("list", [])[:limit]
        candles = [self._parse_row(row) for row in reversed(rows)]
        candles.sort(key=lambda c: c.timestamp)
        return candles

    def fetch_candles_before(
        self, symbol: str, interval: str, end_time_ms: int, limit: int = 1000
    ) -> list[Candle]:
        bybit_symbol = symbol.replace("-", "")
        bybit_interval = _INTERVAL_TO_BYBIT.get(interval, 60)
        response = requests.get(
            f"{self.base_url}/v5/market/kline",
            params={
                "category": "spot",
                "symbol": bybit_symbol,
                "interval": bybit_interval,
                "endTime": end_time_ms,
                "limit": min(limit, 1000),
            },
            timeout=self.timeout,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; rv:109.0) Gecko/20100101 Firefox/115.0"},
        )
        response.raise_for_status()
        data = response.json()
        if data.get("retCode", 0) != 0:
            raise RuntimeError(data.get("retMsg", "Bybit API error"))
        rows = data.get("result", {}).get("list", [])
        candles = [self._parse_row(row) for row in reversed(rows)]
        candles.sort(key=lambda c: c.timestamp)
        return candles

    @staticmethod
    def _parse_row(row: list[str]) -> Candle:
        ts_ms = int(row[0])
        return Candle(
            timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=UTC),
            open=float(row[1]),
            high=float(row[2]),
            low=float(row[3]),
            close=float(row[4]),
            volume=float(row[5]),
        )


_COINEX_PERIODS = [
    "1min", "3min", "5min", "15min", "30min", "1hour", "2hour", "4hour",
    "6hour", "12hour", "1day", "3day", "1week",
]

def _coinex_period(interval: str) -> str:
    if interval in _COINEX_PERIODS:
        return interval
    normalized = interval.lower().replace("minutes", "min").replace("minute", "min")
    if normalized in _COINEX_PERIODS:
        return normalized
    return "1min"


class CoinExMarketFetcher:
    def __init__(self, base_url: str, timeout: int = 10) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def fetch_candles(self, symbol: str, interval: str, limit: int = 250) -> list[Candle]:
        market = symbol.replace("-", "")
        period = _coinex_period(interval)
        response = requests.get(
            f"{self.base_url}/spot/kline",
            params={"market": market, "period": period, "limit": min(limit, 1000)},
            timeout=self.timeout,
            headers={"User-Agent": "TradingBot/1.0"},
        )
        response.raise_for_status()
        data = response.json()
        if data.get("code", -1) != 0:
            raise RuntimeError(data.get("message", "CoinEx API error"))
        rows = data.get("data", [])[:limit]
        candles = [self._parse_row(row) for row in rows]
        candles.sort(key=lambda c: c.timestamp)
        return candles

    def fetch_candles_before(
        self, symbol: str, interval: str, end_time_ms: int, limit: int = 1000
    ) -> list[Candle]:
        market = symbol.replace("-", "")
        period = _coinex_period(interval)
        response = requests.get(
            f"{self.base_url}/spot/kline",
            params={
                "market": market,
                "period": period,
                "limit": min(limit, 1000),
                "end_time": end_time_ms,
            },
            timeout=self.timeout,
            headers={"User-Agent": "TradingBot/1.0"},
        )
        response.raise_for_status()
        data = response.json()
        if data.get("code", -1) != 0:
            raise RuntimeError(data.get("message", "CoinEx API error"))
        rows = data.get("data", [])
        candles = [self._parse_row(row) for row in rows]
        candles.sort(key=lambda c: c.timestamp)
        return candles

    @staticmethod
    def _parse_row(row: dict) -> Candle:
        ts_ms = int(row["created_at"])
        return Candle(
            timestamp=datetime.fromtimestamp(ts_ms / 1000, tz=UTC),
            open=float(row["open"]),
            high=float(row["high"]),
            low=float(row["low"]),
            close=float(row["close"]),
            volume=float(row["volume"]),
        )

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import requests


@dataclass(slots=True)
class NewsItem:
    title: str
    url: str
    published_at: datetime
    votes_positive: int
    votes_negative: int
    votes_important: int
    sentiment_score: float


def _sentiment_from_votes(positive: int, negative: int, important: int) -> float:
    total = positive + negative
    if total == 0:
        return 0.0
    raw = (positive - negative) / total
    if important > 0:
        raw *= 1.2
    return max(-1.0, min(1.0, raw))


class CryptoPanicNewsFetcher:
    def __init__(self, base_url: str, api_key: str | None, timeout: int = 10) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.timeout = timeout

    def fetch_news(self, filter_name: str = "hot", limit: int = 20) -> list[NewsItem]:
        if not self.api_key:
            return []
        params = {"auth_token": self.api_key, "filter": filter_name, "public": "true"}
        base = self.base_url.rstrip("/")
        endpoint = base if "posts" in base else f"{base}/posts/"
        response = requests.get(
            endpoint,
            params=params,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        results = data.get("results", [])[:limit]
        items = []
        for r in results:
            votes = r.get("votes", {}) or {}
            pos = int(votes.get("positive", 0))
            neg = int(votes.get("negative", 0))
            imp = int(votes.get("important", 0))
            published = r.get("published_at") or r.get("created_at") or ""
            try:
                if published.endswith("Z"):
                    published = published.replace("Z", "+00:00")
                dt = datetime.fromisoformat(published)
            except (ValueError, TypeError):
                dt = datetime.now(UTC)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            items.append(
                NewsItem(
                    title=r.get("title", ""),
                    url=r.get("url", ""),
                    published_at=dt,
                    votes_positive=pos,
                    votes_negative=neg,
                    votes_important=imp,
                    sentiment_score=_sentiment_from_votes(pos, neg, imp),
                )
            )
        return items

    def aggregate_sentiment(self, items: list[NewsItem]) -> float:
        if not items:
            return 0.0
        total = sum(n.sentiment_score for n in items)
        return max(-1.0, min(1.0, total / len(items)))

from __future__ import annotations

import time
from datetime import UTC, datetime

import requests

from ai.sentiment_model import analyze_sentiment
from data.news_fetcher import NewsItem

_DEFAULT_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
]


def _parse_rss_xml(url: str, timeout: int = 10) -> list[tuple[str, str, datetime]]:
    resp = requests.get(url, timeout=timeout, headers={"User-Agent": "TradingBot/1.0"})
    resp.raise_for_status()
    try:
        import xml.etree.ElementTree as ET
    except ImportError:
        return []
    root = ET.fromstring(resp.content)
    items = []
    for item in root.iterfind(".//item"):
        title_el = item.find("title")
        link_el = item.find("link")
        pub_el = item.find("pubDate") or item.find("published") or item.find("dc:date")
        title = title_el.text.strip() if title_el is not None and title_el.text else ""
        link = link_el.text.strip() if link_el is not None and link_el.text else ""
        if not title:
            continue
        try:
            from email.utils import parsedate_to_datetime
            pub = parsedate_to_datetime(pub_el.text) if pub_el is not None and pub_el.text else datetime.now(UTC)
        except (ValueError, TypeError):
            pub = datetime.now(UTC)
        if pub.tzinfo is None:
            pub = pub.replace(tzinfo=UTC)
        items.append((title, link, pub))
    if not items:
        for entry in root.iterfind(".//{http://www.w3.org/2005/Atom}entry"):
            title_el = entry.find("{http://www.w3.org/2005/Atom}title")
            link_el = entry.find("{http://www.w3.org/2005/Atom}link")
            updated_el = entry.find("{http://www.w3.org/2005/Atom}updated") or entry.find("{http://www.w3.org/2005/Atom}published")
            title = title_el.text.strip() if title_el is not None and title_el.text else ""
            link = link_el.get("href", "") if link_el is not None else ""
            if not title:
                continue
            try:
                pub = datetime.fromisoformat(updated_el.text.replace("Z", "+00:00")) if updated_el is not None and updated_el.text else datetime.now(UTC)
            except (ValueError, TypeError):
                pub = datetime.now(UTC)
            if pub.tzinfo is None:
                pub = pub.replace(tzinfo=UTC)
            items.append((title, link, pub))
    return items


class RssNewsFetcher:
    def __init__(
        self,
        feed_urls: list[str] | None = None,
        timeout: int = 10,
        delay_between_feeds_seconds: float = 1.2,
    ) -> None:
        self.feed_urls = feed_urls or _DEFAULT_FEEDS
        self.timeout = timeout
        self.delay_between_feeds = delay_between_feeds_seconds

    def fetch_news(self, limit: int = 20) -> list[NewsItem]:
        all_items: list[NewsItem] = []
        for i, url in enumerate(self.feed_urls):
            if i > 0:
                time.sleep(self.delay_between_feeds)
            try:
                for title, link, pub in _parse_rss_xml(url, self.timeout):
                    sentiment = analyze_sentiment(title)
                    all_items.append(
                        NewsItem(
                            title=title,
                            url=link,
                            published_at=pub,
                            votes_positive=0,
                            votes_negative=0,
                            votes_important=0,
                            sentiment_score=sentiment.score,
                        )
                    )
            except Exception:
                continue
        all_items.sort(key=lambda x: x.published_at, reverse=True)
        return all_items[:limit]

    def aggregate_sentiment(self, items: list[NewsItem]) -> float:
        if not items:
            return 0.0
        total = sum(n.sentiment_score for n in items)
        return max(-1.0, min(1.0, total / len(items)))

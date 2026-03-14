from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(slots=True)
class SentimentResult:
    score: float
    label: str


_BEARISH = re.compile(
    r"\b(crash|collapse|ban|regulation|sec|lawsuit|hack|scam|fraud|sell|dump|bearish|falling|drop|fear)\b",
    re.IGNORECASE,
)
_BULLISH = re.compile(
    r"\b(rally|adoption|etf|approval|institutional|buy|bullish|surge|soar|growth|partnership)\b",
    re.IGNORECASE,
)


def analyze_sentiment(text: str) -> SentimentResult:
    if not text or not text.strip():
        return SentimentResult(score=0.0, label="neutral")
    t = text.strip()
    bear = len(_BEARISH.findall(t))
    bull = len(_BULLISH.findall(t))
    total = bear + bull
    if total == 0:
        return SentimentResult(score=0.0, label="neutral")
    score = (bull - bear) / total
    score = max(-1.0, min(1.0, score))
    if score > 0.2:
        label = "bullish"
    elif score < -0.2:
        label = "bearish"
    else:
        label = "neutral"
    return SentimentResult(score=score, label=label)

from __future__ import annotations

from dataclasses import dataclass

from data.market_fetcher import Candle
from strategy.indicators import (
    adx_series,
    average,
    ema_series,
    is_volume_spike,
    last_defined,
    last_two_defined,
    macd_series,
    rsi_series,
)


@dataclass(slots=True)
class Signal:
    action: str
    score: float
    reasons: list[str]
    indicators: dict[str, float]
    sentiment_score: float | None = None
    ml_prob_up: float | None = None


def evaluate_signal(
    candles: list[Candle],
    sentiment_score: float | None = None,
    ml_prob_up: float | None = None,
) -> Signal:
    if len(candles) < 60:
        return Signal(
            action="HOLD",
            score=0.0,
            reasons=["Not enough candles for EMA50 and MACD stability"],
            indicators={},
            sentiment_score=sentiment_score,
            ml_prob_up=ml_prob_up,
        )

    closes = [candle.close for candle in candles]
    highs = [candle.high for candle in candles]
    lows = [candle.low for candle in candles]
    volumes = [candle.volume for candle in candles]

    ema20 = last_defined(ema_series(closes, 20))
    ema50 = last_defined(ema_series(closes, 50))
    rsi14 = last_defined(rsi_series(closes, 14))
    macd_line, signal_line = macd_series(closes)
    prev_macd, current_macd = last_two_defined(macd_line)
    prev_signal, current_signal = last_two_defined(signal_line)
    adx = last_defined(adx_series(highs, lows, closes, 14))

    if None in {ema20, ema50, rsi14, prev_macd, current_macd, prev_signal, current_signal}:
        return Signal(
            action="HOLD",
            score=0.0,
            reasons=["Indicators not ready"],
            indicators={},
            sentiment_score=sentiment_score,
            ml_prob_up=ml_prob_up,
        )

    volume_reference = volumes[-21:-1]
    current_volume = volumes[-1]
    volume_avg = average(volume_reference)
    volume_spike = is_volume_spike(current_volume, volume_reference)
    bullish_cross = prev_macd <= prev_signal and current_macd > current_signal
    bearish_cross = prev_macd >= prev_signal and current_macd < current_signal
    trend_up = ema20 > ema50
    trend_down = ema20 < ema50
    adx_strong = adx is not None and adx > 20

    buy_checks = {
        "RSI oversold (<40)": rsi14 < 40,
        "MACD bullish cross": bullish_cross,
        "EMA20 above EMA50": trend_up,
        "Volume spike": volume_spike,
        "ADX trend strong (>20)": adx_strong,
    }
    sell_checks = {
        "RSI overbought (>60)": rsi14 > 60,
        "MACD bearish cross": bearish_cross,
        "EMA20 below EMA50": trend_down,
        "ADX trend strong (>20)": adx_strong,
    }

    buy_score = sum(1 for is_true in buy_checks.values() if is_true) / len(buy_checks)
    sell_score = sum(1 for is_true in sell_checks.values() if is_true) / len(sell_checks)

    if sentiment_score is not None:
        if sentiment_score > 0.2:
            buy_score = min(1.0, buy_score + 0.15)
        elif sentiment_score < -0.2:
            sell_score = min(1.0, sell_score + 0.15)
    if ml_prob_up is not None:
        if ml_prob_up > 0.6:
            buy_score = min(1.0, buy_score + 0.1)
        elif ml_prob_up < 0.4:
            sell_score = min(1.0, sell_score + 0.1)

    indicators = {
        "ema20": float(ema20),
        "ema50": float(ema50),
        "rsi14": float(rsi14),
        "macd": float(current_macd),
        "macd_signal": float(current_signal),
        "adx": float(adx) if adx is not None else 0.0,
        "volume": float(current_volume),
        "volume_avg20": float(volume_avg),
    }

    if buy_score >= 0.75:
        return Signal(
            action="BUY",
            score=buy_score,
            reasons=[reason for reason, is_true in buy_checks.items() if is_true],
            indicators=indicators,
            sentiment_score=sentiment_score,
            ml_prob_up=ml_prob_up,
        )
    if sell_score >= 2 / 3:
        return Signal(
            action="SELL",
            score=sell_score,
            reasons=[reason for reason, is_true in sell_checks.items() if is_true],
            indicators=indicators,
            sentiment_score=sentiment_score,
            ml_prob_up=ml_prob_up,
        )
    return Signal(
        action="HOLD",
        score=max(buy_score, sell_score),
        reasons=["No edge strong enough in current candle"],
        indicators=indicators,
        sentiment_score=sentiment_score,
        ml_prob_up=ml_prob_up,
    )

from __future__ import annotations

from dataclasses import dataclass

from data.market_fetcher import Candle
from strategy.indicators import (
    adx_series,
    average,
    bollinger_series,
    ema_series,
    is_volume_spike,
    last_defined,
    last_two_defined,
    macd_series,
    rsi_series,
    stoch_series,
)


@dataclass(slots=True)
class Signal:
    action: str
    score: float
    strategy_score: float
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
            strategy_score=0.0,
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
    bb_upper, bb_mid, bb_lower = bollinger_series(closes, 20, 2.0)
    stoch_k_list, _ = stoch_series(highs, lows, closes, 14, 3)
    bb_lower_last = last_defined(bb_lower)
    bb_upper_last = last_defined(bb_upper)
    stoch_k = last_defined(stoch_k_list)
    close_last = closes[-1]

    if None in {ema20, ema50, rsi14, prev_macd, current_macd, prev_signal, current_signal}:
        return Signal(
            action="HOLD",
            score=0.0,
            strategy_score=0.0,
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
    adx_value = adx if adx is not None else 0.0
    trending_market = adx_value > 25
    ranging_market = adx_value < 20
    rsi_not_overbought = rsi14 < 70
    rsi_not_oversold = rsi14 > 30
    price_near_lower_bb = bb_lower_last is not None and close_last <= bb_lower_last * 1.02
    price_near_upper_bb = bb_upper_last is not None and close_last >= bb_upper_last * 0.98
    stoch_oversold = stoch_k is not None and stoch_k < 25
    stoch_overbought = stoch_k is not None and stoch_k > 75
    price_above_ema20 = close_last > ema20
    price_below_ema20 = close_last < ema20

    # Ranging conditions (Mean Reversion)
    ranging_buy_checks = {
        "RSI oversold (<40)": rsi14 < 40,
        "Bollinger near lower band": price_near_lower_bb,
        "Stochastic oversold (<25)": stoch_oversold,
    }
    ranging_sell_checks = {
        "RSI overbought (>60)": rsi14 > 60,
        "Bollinger near upper band": price_near_upper_bb,
        "Stochastic overbought (>75)": stoch_overbought,
    }

    # Trending conditions (Trend Following)
    trending_buy_checks = {
        "MACD bullish cross": bullish_cross,
        "EMA20 above EMA50": trend_up,
        "Price above EMA20": price_above_ema20,
    }
    trending_sell_checks = {
        "MACD bearish cross": bearish_cross,
        "EMA20 below EMA50": trend_down,
        "Price below EMA20": price_below_ema20,
    }

    # Universal conditions (Applicable to both)
    universal_buy_checks = {
        "Volume spike": volume_spike,
        "RSI not overbought (<70)": rsi_not_overbought,
    }
    universal_sell_checks = {
        "Volume spike": volume_spike,
        "RSI not oversold (>30)": rsi_not_oversold,
    }

    buy_score_trend = sum(trending_buy_checks.values()) / max(1, len(trending_buy_checks))
    buy_score_uni = sum(universal_buy_checks.values()) / max(1, len(universal_buy_checks))
    buy_score_range = sum(ranging_buy_checks.values()) / max(1, len(ranging_buy_checks))

    sell_score_trend = sum(trending_sell_checks.values()) / max(1, len(trending_sell_checks))
    sell_score_uni = sum(universal_sell_checks.values()) / max(1, len(universal_sell_checks))
    sell_score_range = sum(ranging_sell_checks.values()) / max(1, len(ranging_sell_checks))

    buy_reasons = []
    sell_reasons = []

    if trending_market:
        strategy_buy = buy_score_trend * 0.6 + buy_score_uni * 0.3 + buy_score_range * 0.1
        strategy_sell = sell_score_trend * 0.6 + sell_score_uni * 0.3 + sell_score_range * 0.1
        buy_reasons.extend([k for k, v in trending_buy_checks.items() if v])
        sell_reasons.extend([k for k, v in trending_sell_checks.items() if v])
        buy_reasons.append(f"Trending Market (ADX: {adx_value:.1f})")
        sell_reasons.append(f"Trending Market (ADX: {adx_value:.1f})")
    elif ranging_market:
        strategy_buy = buy_score_range * 0.6 + buy_score_uni * 0.3 + buy_score_trend * 0.1
        strategy_sell = sell_score_range * 0.6 + sell_score_uni * 0.3 + sell_score_trend * 0.1
        buy_reasons.extend([k for k, v in ranging_buy_checks.items() if v])
        sell_reasons.extend([k for k, v in ranging_sell_checks.items() if v])
        buy_reasons.append(f"Ranging Market (ADX: {adx_value:.1f})")
        sell_reasons.append(f"Ranging Market (ADX: {adx_value:.1f})")
    else:
        strategy_buy = buy_score_range * 0.4 + buy_score_trend * 0.4 + buy_score_uni * 0.2
        strategy_sell = sell_score_range * 0.4 + sell_score_trend * 0.4 + sell_score_uni * 0.2
        buy_reasons.extend([k for k, v in ranging_buy_checks.items() if v])
        buy_reasons.extend([k for k, v in trending_buy_checks.items() if v])
        sell_reasons.extend([k for k, v in ranging_sell_checks.items() if v])
        sell_reasons.extend([k for k, v in trending_sell_checks.items() if v])
        buy_reasons.append(f"Transitional Market (ADX: {adx_value:.1f})")
        sell_reasons.append(f"Transitional Market (ADX: {adx_value:.1f})")

    # Hard filters
    if not rsi_not_overbought:
        strategy_buy = 0.0
    if not rsi_not_oversold:
        strategy_sell = 0.0

    sentiment_bonus_buy = 0.0
    sentiment_bonus_sell = 0.0
    if sentiment_score is not None:
        if sentiment_score > 0.2:
            sentiment_bonus_buy = 0.06
        elif sentiment_score < -0.2:
            sentiment_bonus_sell = 0.06

    ml_bonus_buy = 0.0
    ml_bonus_sell = 0.0
    if ml_prob_up is not None:
        if ml_prob_up > 0.58:
            ml_bonus_buy = 0.08
        elif ml_prob_up > 0.52:
            ml_bonus_buy = 0.04
        elif ml_prob_up < 0.42:
            ml_bonus_sell = 0.08
        elif ml_prob_up < 0.48:
            ml_bonus_sell = 0.04

    buy_score = min(1.0, strategy_buy * 0.92 + sentiment_bonus_buy + ml_bonus_buy)
    sell_score = min(1.0, strategy_sell * 0.92 + sentiment_bonus_sell + ml_bonus_sell)

    indicators = {
        "ema20": float(ema20),
        "ema50": float(ema50),
        "rsi14": float(rsi14),
        "macd": float(current_macd),
        "macd_signal": float(current_signal),
        "adx": float(adx) if adx is not None else 0.0,
        "volume": float(current_volume),
        "volume_avg20": float(volume_avg),
        "stoch_k": float(stoch_k) if stoch_k is not None else 0.0,
        "bb_lower": float(bb_lower_last) if bb_lower_last is not None else 0.0,
        "bb_upper": float(bb_upper_last) if bb_upper_last is not None else 0.0,
    }

    ml_supports_buy = ml_prob_up is None or ml_prob_up > 0.55
    ml_supports_sell = ml_prob_up is None or ml_prob_up < 0.45

    if buy_score >= 0.65 or (buy_score >= 0.55 and len(buy_reasons) >= 3 and ml_supports_buy):
        return Signal(
            action="BUY",
            score=buy_score,
            strategy_score=strategy_buy,
            reasons=buy_reasons,
            indicators=indicators,
            sentiment_score=sentiment_score,
            ml_prob_up=ml_prob_up,
        )
    if sell_score >= 0.65 or (sell_score >= 0.55 and len(sell_reasons) >= 3 and ml_supports_sell):
        return Signal(
            action="SELL",
            score=sell_score,
            strategy_score=strategy_sell,
            reasons=sell_reasons,
            indicators=indicators,
            sentiment_score=sentiment_score,
            ml_prob_up=ml_prob_up,
        )
    return Signal(
        action="HOLD",
        score=max(buy_score, sell_score),
        strategy_score=max(strategy_buy, strategy_sell),
        reasons=["No edge strong enough in current candle / Market Regime Filtered"],
        indicators=indicators,
        sentiment_score=sentiment_score,
        ml_prob_up=ml_prob_up,
    )

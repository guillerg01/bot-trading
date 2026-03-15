from __future__ import annotations

from strategy.indicators import atr_series


def triple_barrier_labels(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    atr_period: int = 14,
    tp_atr_mult: float = 2.0,
    sl_atr_mult: float = 1.5,
    max_bars: int = 24,
    atr_series_precomputed: list[float | None] | None = None,
) -> list[int | None]:
    """
    For each index i (from atr_period to n - 1), compute label:
    1 if price hits TP (entry + tp_atr_mult * ATR) first,
    0 if price hits SL (entry - sl_atr_mult * ATR) first,
    None if max_bars reached without hitting either (no trade).
    """
    n = len(closes)
    if n < atr_period + 1 or len(highs) != n or len(lows) != n:
        return []
    atr = atr_series_precomputed if atr_series_precomputed is not None else atr_series(highs, lows, closes, atr_period)
    labels: list[int | None] = [None] * n
    last_idx = n - 1 - max_bars
    for i in range(atr_period - 1, last_idx + 1):
        a = atr[i] if i < len(atr) else None
        if a is None or a <= 0:
            continue
        entry = closes[i]
        tp = entry + tp_atr_mult * a
        sl = entry - sl_atr_mult * a
        if sl <= 0:
            continue
        hit_tp = False
        hit_sl = False
        for j in range(i + 1, min(i + 1 + max_bars, n)):
            if highs[j] >= tp:
                hit_tp = True
                break
            if lows[j] <= sl:
                hit_sl = True
                break
        if hit_tp:
            labels[i] = 1
        elif hit_sl:
            labels[i] = 0
    return labels

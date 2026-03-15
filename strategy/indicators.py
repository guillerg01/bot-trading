from __future__ import annotations


def ema_series(values: list[float], period: int) -> list[float | None]:
    if period <= 0:
        raise ValueError("period must be positive")
    results: list[float | None] = [None] * len(values)
    if len(values) < period:
        return results

    multiplier = 2 / (period + 1)
    seed = sum(values[:period]) / period
    results[period - 1] = seed
    ema_value = seed

    for index in range(period, len(values)):
        ema_value = ((values[index] - ema_value) * multiplier) + ema_value
        results[index] = ema_value
    return results


def rsi_series(values: list[float], period: int = 14) -> list[float | None]:
    if period <= 0:
        raise ValueError("period must be positive")
    results: list[float | None] = [None] * len(values)
    if len(values) <= period:
        return results

    gains = []
    losses = []
    for index in range(1, period + 1):
        delta = values[index] - values[index - 1]
        gains.append(max(delta, 0.0))
        losses.append(abs(min(delta, 0.0)))

    average_gain = sum(gains) / period
    average_loss = sum(losses) / period
    results[period] = _rsi_value(average_gain, average_loss)

    for index in range(period + 1, len(values)):
        delta = values[index] - values[index - 1]
        gain = max(delta, 0.0)
        loss = abs(min(delta, 0.0))
        average_gain = ((average_gain * (period - 1)) + gain) / period
        average_loss = ((average_loss * (period - 1)) + loss) / period
        results[index] = _rsi_value(average_gain, average_loss)
    return results


def macd_series(
    values: list[float],
    fast_period: int = 12,
    slow_period: int = 26,
    signal_period: int = 9,
) -> tuple[list[float | None], list[float | None]]:
    fast = ema_series(values, fast_period)
    slow = ema_series(values, slow_period)
    macd_line: list[float | None] = []
    compact_macd: list[float] = []

    for fast_value, slow_value in zip(fast, slow, strict=True):
        if fast_value is None or slow_value is None:
            macd_line.append(None)
            continue
        value = fast_value - slow_value
        macd_line.append(value)
        compact_macd.append(value)

    compact_signal = ema_series(compact_macd, signal_period)
    signal_line: list[float | None] = []
    compact_index = 0
    for value in macd_line:
        if value is None:
            signal_line.append(None)
            continue
        signal_line.append(compact_signal[compact_index])
        compact_index += 1
    return macd_line, signal_line


def average(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def is_volume_spike(current_volume: float, reference_volumes: list[float], threshold: float = 1.2) -> bool:
    base = average(reference_volumes)
    if base <= 0:
        return False
    return current_volume >= base * threshold


def last_defined(values: list[float | None]) -> float | None:
    for value in reversed(values):
        if value is not None:
            return value
    return None


def last_two_defined(values: list[float | None]) -> tuple[float | None, float | None]:
    found: list[float] = []
    for value in reversed(values):
        if value is None:
            continue
        found.append(value)
        if len(found) == 2:
            return found[1], found[0]
    return None, None


def _rsi_value(average_gain: float, average_loss: float) -> float:
    if average_loss == 0:
        return 100.0
    relative_strength = average_gain / average_loss
    return 100 - (100 / (1 + relative_strength))


def sma_series(values: list[float], period: int) -> list[float | None]:
    if period <= 0:
        raise ValueError("period must be positive")
    results: list[float | None] = [None] * len(values)
    if len(values) < period:
        return results
    for i in range(period - 1, len(values)):
        results[i] = sum(values[i - period + 1 : i + 1]) / period
    return results


def atr_series(highs: list[float], lows: list[float], closes: list[float], period: int = 14) -> list[float | None]:
    if len(closes) < 2 or len(highs) != len(closes) or len(lows) != len(closes):
        return [None] * len(closes)
    tr_list: list[float] = []
    for i in range(len(closes)):
        if i == 0:
            tr_list.append(highs[0] - lows[0])
        else:
            tr = max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]),
            )
            tr_list.append(tr)
    return ema_series(tr_list, period)


def bollinger_series(
    values: list[float], period: int = 20, std_dev: float = 2.0
) -> tuple[list[float | None], list[float | None], list[float | None]]:
    sma = sma_series(values, period)
    upper: list[float | None] = [None] * len(values)
    lower: list[float | None] = [None] * len(values)
    for i in range(period - 1, len(values)):
        if sma[i] is None:
            continue
        segment = values[i - period + 1 : i + 1]
        variance = sum((x - sma[i]) ** 2 for x in segment) / period
        std = variance ** 0.5 if variance >= 0 else 0.0
        upper[i] = sma[i] + std_dev * std
        lower[i] = sma[i] - std_dev * std
    return upper, sma, lower


def stoch_series(
    highs: list[float], lows: list[float], closes: list[float],
    k_period: int = 14, d_period: int = 3,
) -> tuple[list[float | None], list[float | None]]:
    n = len(closes)
    k_list: list[float | None] = [None] * n
    for i in range(k_period - 1, n):
        high_n = max(highs[i - k_period + 1 : i + 1])
        low_n = min(lows[i - k_period + 1 : i + 1])
        if high_n == low_n:
            k_list[i] = 50.0
        else:
            k_list[i] = 100.0 * (closes[i] - low_n) / (high_n - low_n)
    k_filled = [k_list[i] if k_list[i] is not None else 50.0 for i in range(n)]
    d_list = sma_series(k_filled, d_period)
    return k_list, d_list


def roc_series(values: list[float], period: int = 10) -> list[float | None]:
    results: list[float | None] = [None] * len(values)
    for i in range(period, len(values)):
        if values[i - period] == 0:
            continue
        results[i] = 100.0 * (values[i] - values[i - period]) / values[i - period]
    return results


def adx_series(
    highs: list[float], lows: list[float], closes: list[float], period: int = 14
) -> list[float | None]:
    n = min(len(highs), len(lows), len(closes))
    if n < period + 1:
        return [None] * max(len(closes), 1)
    plus_dm = [0.0] * n
    minus_dm = [0.0] * n
    for i in range(1, n):
        up = highs[i] - highs[i - 1]
        down = lows[i - 1] - lows[i]
        if up > down and up > 0:
            plus_dm[i] = up
        if down > up and down > 0:
            minus_dm[i] = down
    tr_list = [highs[0] - lows[0]] + [
        max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
        for i in range(1, n)
    ]
    atr_list: list[float] = []
    for i in range(period, n):
        atr_list.append(sum(tr_list[i - period + 1 : i + 1]) / period)
    plus_di = [None] * n
    minus_di = [None] * n
    for i in range(period, n):
        atr_val = atr_list[i - period]
        plus_di[i] = 100.0 * sum(plus_dm[i - period + 1 : i + 1]) / period / atr_val if atr_val else 0
        minus_di[i] = 100.0 * sum(minus_dm[i - period + 1 : i + 1]) / period / atr_val if atr_val else 0
    adx_out: list[float | None] = [None] * n
    for i in range(period * 2 - 1, n):
        dx = 0.0
        if plus_di[i] is not None and minus_di[i] is not None:
            s = plus_di[i] + minus_di[i]
            if s > 0:
                dx = 100.0 * abs(plus_di[i] - minus_di[i]) / s
        if i == period * 2 - 1:
            adx_out[i] = dx
        else:
            prev = adx_out[i - 1] or dx
            adx_out[i] = (prev * (period - 1) + dx) / period
    return adx_out


def consecutive_direction(closes: list[float]) -> tuple[int, int]:
    if len(closes) < 2:
        return 0, 0
    up = 0
    down = 0
    for i in range(len(closes) - 1, 0, -1):
        if closes[i] > closes[i - 1]:
            if down > 0:
                break
            up += 1
        elif closes[i] < closes[i - 1]:
            if up > 0:
                break
            down += 1
        else:
            break
    return up, down


def distance_from_high_low(closes: list[float], lookback: int = 20) -> tuple[float, float]:
    if len(closes) < lookback or lookback <= 0:
        return 0.0, 0.0
    window = closes[-lookback:]
    high = max(window)
    low = min(window)
    current = closes[-1]
    if high == low:
        return 0.0, 0.0
    dist_high = 100.0 * (high - current) / high
    dist_low = 100.0 * (current - low) / low
    return dist_high, dist_low


def return_pct(closes: list[float], periods: int = 1) -> float:
    if len(closes) < periods + 1 or periods <= 0:
        return 0.0
    if closes[-1 - periods] == 0:
        return 0.0
    return 100.0 * (closes[-1] - closes[-1 - periods]) / closes[-1 - periods]

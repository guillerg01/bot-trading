from strategy.indicators import ema_series, rsi_series


def test_ema_series_returns_seeded_values() -> None:
    values = [1, 2, 3, 4, 5, 6]
    result = ema_series(values, 3)
    assert result[0] is None
    assert result[1] is None
    assert result[2] == 2
    assert result[-1] is not None


def test_rsi_series_returns_value_after_period() -> None:
    values = [44, 44.15, 43.9, 44.35, 44.8, 45.0, 44.7, 45.2, 45.6, 45.9, 46.1, 45.8, 46.3, 46.6, 46.9, 47.1]
    result = rsi_series(values, 14)
    assert result[13] is None
    assert result[14] is not None

from __future__ import annotations

import pickle
from dataclasses import dataclass

from strategy.indicators import (
    adx_series,
    atr_series,
    bollinger_series,
    consecutive_direction,
    distance_from_high_low,
    ema_series,
    last_defined,
    macd_series,
    return_pct,
    roc_series,
    rsi_series,
    stoch_series,
)


@dataclass(slots=True)
class PredictorFeatures:
    rsi: float
    ema20: float
    ema50: float
    macd: float
    macd_signal: float
    volume_ratio: float
    atr_pct: float
    bb_position: float
    stoch_k: float
    stoch_d: float
    adx: float
    roc: float
    consecutive_up: int
    consecutive_down: int
    dist_from_high_pct: float
    dist_from_low_pct: float
    return_1: float
    return_5: float

    def to_vector(self) -> list[float]:
        return [
            self.rsi / 100.0,
            self.ema20 / (self.ema50 or 1.0),
            self.macd / (abs(self.macd) + 1e-9) * 0.5 + 0.5,
            self.macd_signal / (abs(self.macd_signal) + 1e-9) * 0.5 + 0.5,
            min(self.volume_ratio, 5.0) / 5.0,
            min(self.atr_pct, 10.0) / 10.0,
            self.bb_position,
            self.stoch_k / 100.0,
            self.stoch_d / 100.0,
            min(self.adx, 60.0) / 60.0,
            max(-1.0, min(1.0, self.roc / 20.0)) * 0.5 + 0.5,
            min(self.consecutive_up, 10) / 10.0,
            min(self.consecutive_down, 10) / 10.0,
            min(self.dist_from_high_pct, 20.0) / 20.0,
            min(self.dist_from_low_pct, 20.0) / 20.0,
            max(-1.0, min(1.0, self.return_1 / 5.0)) * 0.5 + 0.5,
            max(-1.0, min(1.0, self.return_5 / 10.0)) * 0.5 + 0.5,
        ]


def build_features_from_ohlcv(
    closes: list[float],
    highs: list[float],
    lows: list[float],
    volumes: list[float],
    volume_avg: float,
) -> PredictorFeatures | None:
    n = len(closes)
    if n < 60 or len(volumes) < 60 or len(highs) < 60 or len(lows) < 60 or volume_avg <= 0:
        return None
    rsi = last_defined(rsi_series(closes, 14))
    ema20 = last_defined(ema_series(closes, 20))
    ema50 = last_defined(ema_series(closes, 50))
    macd_line, signal_line = macd_series(closes)
    macd = last_defined(macd_line)
    macd_sig = last_defined(signal_line)
    atr = last_defined(atr_series(highs, lows, closes, 14))
    bb_u, bb_m, bb_l = bollinger_series(closes, 20, 2.0)
    bu = last_defined(bb_u)
    bm = last_defined(bb_m)
    bl = last_defined(bb_l)
    stoch_k, stoch_d = stoch_series(highs, lows, closes, 14, 3)
    sk = last_defined(stoch_k)
    sd = last_defined(stoch_d)
    adx = last_defined(adx_series(highs, lows, closes, 14))
    roc = last_defined(roc_series(closes, 10))
    up_c, down_c = consecutive_direction(closes)
    dist_high, dist_low = distance_from_high_low(closes, 20)
    ret1 = return_pct(closes, 1)
    ret5 = return_pct(closes, 5)
    if None in (rsi, ema20, ema50, macd, macd_sig, ema50):
        return None
    price = closes[-1]
    atr_pct = 100.0 * (atr or 0) / price if price else 0.0
    bb_pos = 0.5
    if bu is not None and bl is not None and bu != bl:
        bb_pos = (price - bl) / (bu - bl)
        bb_pos = max(0.0, min(1.0, bb_pos))
    last_vol = volumes[-1] if volumes else 0.0
    vol_ratio = last_vol / volume_avg if volume_avg else 1.0
    return PredictorFeatures(
        rsi=float(rsi),
        ema20=float(ema20),
        ema50=float(ema50),
        macd=float(macd),
        macd_signal=float(macd_sig),
        volume_ratio=vol_ratio,
        atr_pct=atr_pct,
        bb_position=bb_pos,
        stoch_k=float(sk) if sk is not None else 50.0,
        stoch_d=float(sd) if sd is not None else 50.0,
        adx=float(adx) if adx is not None else 25.0,
        roc=float(roc) if roc is not None else 0.0,
        consecutive_up=up_c,
        consecutive_down=down_c,
        dist_from_high_pct=dist_high,
        dist_from_low_pct=dist_low,
        return_1=ret1,
        return_5=ret5,
    )


def build_features_from_closes_volume(
    closes: list[float],
    volumes: list[float],
    volume_avg: float,
) -> PredictorFeatures | None:
    if len(closes) < 60:
        return None
    highs = [c * 1.001 for c in closes]
    lows = [c * 0.999 for c in closes]
    return build_features_from_ohlcv(closes, highs, lows, volumes, volume_avg)


class MLPredictor:
    def __init__(self, horizon: int = 5, min_samples: int = 100) -> None:
        self.horizon = horizon
        self.min_samples = min_samples
        self._model = None
        self._scaler = None

    def _get_model_and_scaler(self):
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            return None, None
        return (
            LogisticRegression(max_iter=800, random_state=42, class_weight="balanced"),
            StandardScaler(),
        )

    def fit(
        self,
        closes: list[float],
        volumes: list[float],
        highs: list[float] | None = None,
        lows: list[float] | None = None,
        outcome_feedback: "OutcomeFeedback | None" = None,
    ) -> bool:
        model, scaler = self._get_model_and_scaler()
        if model is None or scaler is None:
            return False
        n = len(closes)
        if n < self.min_samples + self.horizon or len(volumes) != n:
            return False
        if highs is None or lows is None or len(highs) != n or len(lows) != n:
            highs = [c * 1.001 for c in closes]
            lows = [c * 0.999 for c in closes]
        X = []
        y = []
        for i in range(60, n - self.horizon):
            c_slice = closes[: i + 1]
            h_slice = highs[: i + 1]
            l_slice = lows[: i + 1]
            v_slice = volumes[: i + 1]
            vol_avg = sum(v_slice[-21:-1]) / 20 if len(v_slice) >= 21 else (sum(v_slice) / len(v_slice) if v_slice else 1.0)
            feats = build_features_from_ohlcv(c_slice, h_slice, l_slice, v_slice, vol_avg)
            if feats is None:
                continue
            future_close = closes[i + self.horizon]
            current_close = closes[i]
            label = 1 if future_close > current_close else 0
            X.append(feats.to_vector())
            y.append(label)
        if len(X) < 30:
            return False
        feat_len = len(X[0])
        if outcome_feedback is not None:
            for vec in outcome_feedback.get_loser_vectors(expected_length=feat_len, max_vectors=150):
                X.append(vec)
                y.append(0)
        X_scaled = scaler.fit_transform(X)
        model.fit(X_scaled, y)
        self._model = model
        self._scaler = scaler
        return True

    def predict_probability_up(self, features: PredictorFeatures) -> float | None:
        if self._model is None or self._scaler is None:
            return None
        vec = [features.to_vector()]
        scaled = self._scaler.transform(vec)
        proba = self._model.predict_proba(scaled)[0]
        classes = list(self._model.classes_)
        if 1 in classes:
            return float(proba[list(classes).index(1)])
        return 0.5

    @property
    def is_fitted(self) -> bool:
        return self._model is not None and self._scaler is not None

    def save_state(self, repository: "TradeRepository", symbol: str, interval: str = "1hour") -> bool:
        if self._model is None or self._scaler is None:
            return False
        try:
            model_blob = pickle.dumps(self._model)
            scaler_blob = pickle.dumps(self._scaler)
            repository.save_ml_state(symbol=symbol, interval=interval, model_blob=model_blob, scaler_blob=scaler_blob)
            return True
        except Exception:
            return False

    def load_state(self, repository: "TradeRepository") -> bool:
        try:
            row = repository.load_ml_state()
            if row is None:
                return False
            _symbol, _interval, model_blob, scaler_blob = row
            self._model = pickle.loads(model_blob)
            self._scaler = pickle.loads(scaler_blob)
            return True
        except Exception:
            return False

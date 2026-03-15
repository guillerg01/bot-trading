from __future__ import annotations

import pickle
from dataclasses import dataclass

from ai.labeling import triple_barrier_labels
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
    if None in (rsi, ema20, ema50, macd, macd_sig):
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
    def __init__(
        self,
        horizon: int = 5,
        min_samples: int = 100,
        use_triple_barrier: bool = True,
        tp_atr_mult: float = 2.0,
        sl_atr_mult: float = 1.5,
        barrier_max_bars: int = 24,
        model_backend: str = "auto",
        use_gpu: bool = False,
    ) -> None:
        self.horizon = horizon
        self.min_samples = min_samples
        self.use_triple_barrier = use_triple_barrier
        self.tp_atr_mult = tp_atr_mult
        self.sl_atr_mult = sl_atr_mult
        self.barrier_max_bars = barrier_max_bars
        self.model_backend = (model_backend or "auto").lower()
        self.use_gpu = use_gpu
        self._model = None
        self._scaler = None
        self._resolved_backend = "unknown"

    def _get_model_and_scaler(self):
        if self.model_backend in {"auto", "xgboost", "xgb"}:
            try:
                from xgboost import XGBClassifier
                from sklearn.preprocessing import StandardScaler

                device = "cuda" if self.use_gpu else "cpu"
                self._resolved_backend = f"xgboost:{device}"
                return (
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        tree_method="hist",
                        device=device,
                        random_state=42,
                    ),
                    StandardScaler(),
                )
            except ImportError:
                if self.model_backend in {"xgboost", "xgb"}:
                    print("[ML] xgboost no instalado; fallback a sklearn")
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            return None, None
        self._resolved_backend = "sklearn:logreg"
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
        try:
            model, scaler = self._get_model_and_scaler()
            if model is None or scaler is None:
                print("[ML] fit: no model/scaler (sklearn?)")
                return False
            n = len(closes)
            if len(volumes) != n:
                print(f"[ML] fit: len(volumes)={len(volumes)} != n={n}")
                return False
            if highs is None or lows is None or len(highs) != n or len(lows) != n:
                highs = [c * 1.001 for c in closes]
                lows = [c * 0.999 for c in closes]
            min_required = self.min_samples + max(self.horizon, self.barrier_max_bars) if self.use_triple_barrier else self.min_samples + self.horizon
            if n < min_required:
                print(f"[ML] fit: n={n} < min_required={min_required}")
                return False
            labels: list[int | None] = []
            use_tb = False
            if self.use_triple_barrier:
                labels = triple_barrier_labels(
                    closes, highs, lows,
                    atr_period=14,
                    tp_atr_mult=self.tp_atr_mult,
                    sl_atr_mult=self.sl_atr_mult,
                    max_bars=self.barrier_max_bars,
                )
                use_tb = len(labels) > 0
            print(f"[ML] fit: n={n} use_triple_barrier={use_tb} labels_valid={sum(1 for x in labels if x is not None)}")
            X = []
            y = []
            end_i = (n - 1 - self.barrier_max_bars) if use_tb else (n - self.horizon)
            for i in range(60, end_i + 1):
                c_slice = closes[: i + 1]
                h_slice = highs[: i + 1]
                l_slice = lows[: i + 1]
                v_slice = volumes[: i + 1]
                vol_avg = sum(v_slice[-21:-1]) / 20 if len(v_slice) >= 21 else (sum(v_slice) / len(v_slice) if v_slice else 1.0)
                feats = build_features_from_ohlcv(c_slice, h_slice, l_slice, v_slice, vol_avg)
                if feats is None:
                    continue
                if use_tb:
                    if i >= len(labels) or labels[i] is None:
                        continue
                    label = labels[i]
                else:
                    future_close = closes[i + self.horizon]
                    current_close = closes[i]
                    label = 1 if future_close > current_close else 0
                vec = feats.to_vector()
                if outcome_feedback is not None:
                    penalty = outcome_feedback.get_penalty_score(vec)
                    vec = vec + [penalty]
                X.append(vec)
                y.append(label)
            if len(X) < 30:
                print(f"[ML] fit: pocas muestras X={len(X)} < 30")
                return False
            feat_len = len(X[0])
            if outcome_feedback is not None:
                base_len = feat_len - 1
                for vec in outcome_feedback.get_loser_vectors(expected_length=base_len, max_vectors=150):
                    X.append(vec + [1.0])
                    y.append(0)
            X_scaled = scaler.fit_transform(X)
            
            # WFV (Walk-Forward Validation) and Hyperparameter Tuning
            from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
            
            # Use TimeSeriesSplit to avoid Data Leakage from future into past
            tscv = TimeSeriesSplit(n_splits=3)
            
            if "xgb" in self._resolved_backend:
                param_grid = {
                    "max_depth": [3, 4, 5, 6],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "n_estimators": [100, 200, 300],
                    "subsample": [0.8, 0.9, 1.0],
                    "colsample_bytree": [0.7, 0.8, 0.9],
                }
                n_jobs = 1  # Safe default for XGBoost
                n_iter_search = 5
            else:
                param_grid = {
                    "C": [0.01, 0.1, 1.0, 10.0],
                    "max_iter": [500, 800, 1000]
                }
                n_jobs = -1 # All cores for simpler models
                n_iter_search = 8

            print(f"[ML] Running Walk-Forward CV across {n_iter_search} iterations...")
            search = RandomizedSearchCV(
                estimator=model,
                param_distributions=param_grid,
                n_iter=n_iter_search,
                cv=tscv,
                scoring="neg_log_loss",
                n_jobs=n_jobs,
                random_state=42
            )
            
            search.fit(X_scaled, y)
            self._model = search.best_estimator_
            self._scaler = scaler
            self._fit_used_penalty_feature = outcome_feedback is not None
            print(f"[ML] fit: OK samples={len(X)} features={feat_len} backend={self._resolved_backend} best_params={search.best_params_}")
            return True
        except Exception as e:
            print(f"[ML] fit ERROR: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _penalty_in_vector(self) -> bool:
        return getattr(self, "_fit_used_penalty_feature", False)

    def predict_probability_up(
        self,
        features: PredictorFeatures,
        outcome_feedback: "OutcomeFeedback | None" = None,
    ) -> float | None:
        if self._model is None or self._scaler is None:
            return None
        vec = features.to_vector()
        if self._penalty_in_vector():
            penalty = outcome_feedback.get_penalty_score(vec) if outcome_feedback else 0.0
            vec = vec + [penalty]
        scaled = self._scaler.transform([vec])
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
            print("[ML] save_state: no model/scaler")
            return False
        try:
            payload = {
                "model": self._model,
                "scaler": self._scaler,
                "use_penalty_feature": getattr(self, "_fit_used_penalty_feature", False),
                "model_backend": self.model_backend,
                "resolved_backend": self._resolved_backend,
                "use_gpu": self.use_gpu,
            }
            model_blob = pickle.dumps(payload)
            scaler_blob = pickle.dumps(self._scaler)
            repository.save_ml_state(symbol=symbol, interval=interval, model_blob=model_blob, scaler_blob=scaler_blob)
            print(f"[ML] save_state: OK symbol={symbol} interval={interval} model_blob={len(model_blob)}B scaler_blob={len(scaler_blob)}B")
            return True
        except Exception as e:
            print(f"[ML] save_state ERROR: {e}")
            import traceback
            traceback.print_exc()
            return False

    def load_state(self, repository: "TradeRepository") -> bool:
        try:
            row = repository.load_ml_state()
            if row is None:
                print("[ML] load_state: no row in DB")
                return False
            _symbol, _interval, model_blob, scaler_blob = row
            data = pickle.loads(model_blob)
            if isinstance(data, dict) and "model" in data:
                self._model = data["model"]
                self._scaler = data["scaler"]
                self._fit_used_penalty_feature = data.get("use_penalty_feature", False)
                self.model_backend = data.get("model_backend", self.model_backend)
                self._resolved_backend = data.get("resolved_backend", self._resolved_backend)
                self.use_gpu = bool(data.get("use_gpu", self.use_gpu))
            else:
                self._model = data
                self._scaler = pickle.loads(scaler_blob)
                self._fit_used_penalty_feature = False
            print(f"[ML] load_state: OK symbol={_symbol} interval={_interval} model_blob={len(model_blob)}B")
            return True
        except Exception as e:
            print(f"[ML] load_state ERROR: {e}")
            import traceback
            traceback.print_exc()
            return False

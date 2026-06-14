"""Models, preprocessing, smoothing, and metrics for the EMAP pipeline.

Design choices:
  * Tree models (LightGBM / XGBoost) are fed RAW features -- they are invariant
    to monotone scaling and robust to the EEG band-power outliers we saw
    (range 1e-3 .. 4e8), so no transform is needed.
  * The linear baseline (Ridge) gets a log1p(|x|)*sign + RobustScaler + clip
    transform so the huge dynamic range and outliers do not dominate it.
  * Predictions within a trial are a smooth time course, so we expose a
    per-trial smoothing post-processor whose window is tuned on CV.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from config import SEED


# --------------------------------------------------------------------------
# preprocessing for linear models
# --------------------------------------------------------------------------
class SignedLog(BaseEstimator, TransformerMixin):
    """sign(x) * log1p(|x|) -- tames the EEG dynamic range while keeping sign."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.sign(X) * np.log1p(np.abs(X))

    def __sklearn_is_fitted__(self):
        return hasattr(self, "n_features_in_")


class Clip(BaseEstimator, TransformerMixin):
    """Clip to +/- `c` after scaling to neutralise residual outliers."""

    def __init__(self, c: float = 10.0):
        self.c = c

    def fit(self, X, y=None):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=np.float64), -self.c, self.c)

    def __sklearn_is_fitted__(self):
        return hasattr(self, "n_features_in_")


def _linear_steps():
    """Flattened preprocessing steps for linear models (no nested Pipeline)."""
    return [("slog", SignedLog()), ("scale", RobustScaler()), ("clip", Clip(10.0))]


# --------------------------------------------------------------------------
# model factory
# --------------------------------------------------------------------------
def make_regressor(name: str):
    """Return a fresh regressor. Tree models use raw features; ridge is piped."""
    name = name.lower()
    if name == "ridge":
        return Pipeline(_linear_steps() + [("model", Ridge(alpha=10.0))])
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            n_estimators=600, learning_rate=0.03, num_leaves=63,
            min_child_samples=50, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=5.0, n_jobs=-1,
            random_state=SEED, verbose=-1,
        )
    if name == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(
            n_estimators=600, learning_rate=0.03, max_depth=6,
            min_child_weight=10, subsample=0.8, colsample_bytree=0.6,
            reg_lambda=5.0, n_jobs=-1, random_state=SEED, tree_method="hist",
        )
    raise ValueError(f"unknown regressor: {name}")


def make_classifier(name: str = "lightgbm"):
    name = name.lower()
    if name == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.03, num_leaves=63,
            min_child_samples=50, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=5.0, n_jobs=-1,
            random_state=SEED, verbose=-1,
        )
    if name == "ridge":  # logistic as a linear baseline
        from sklearn.linear_model import LogisticRegression
        return Pipeline(_linear_steps() +
                        [("model", LogisticRegression(C=0.1, max_iter=1000))])
    raise ValueError(f"unknown classifier: {name}")


# --------------------------------------------------------------------------
# per-trial temporal smoothing
# --------------------------------------------------------------------------
def smooth_per_trial(pred: np.ndarray, meta: pd.DataFrame, window: int) -> np.ndarray:
    """Centred rolling mean of predictions within each (participant, trial).

    `meta` must align row-for-row with `pred` and contain participant/trial/t_idx.
    window <= 1 returns predictions unchanged. Trial boundaries are never crossed.
    """
    if window is None or window <= 1:
        return pred
    s = pd.DataFrame({"p": meta["participant"].to_numpy(),
                      "t": meta["trial"].to_numpy(),
                      "i": meta["t_idx"].to_numpy(),
                      "y": np.asarray(pred, dtype=np.float64)})
    s = s.sort_values(["p", "t", "i"])
    sm = (s.groupby(["p", "t"])["y"]
            .transform(lambda x: x.rolling(window, center=True, min_periods=1).mean()))
    s["y"] = sm.to_numpy()
    return s.sort_index()["y"].to_numpy()


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def rmse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def optimal_shrink(y, pred, mean: float) -> float:
    """Closed-form blend weight a in [0,1] minimising RMSE of

        a * pred + (1 - a) * mean

    a=0 reproduces the naive mean baseline, so the shrunk prediction can never
    be worse than naive on the fitting set -- a safety net for weak-signal
    targets (arousal, heart rate). a is clipped to [0,1] to avoid extrapolation.
    """
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64) - mean
    d = y - mean
    denom = float(p @ p)
    if denom <= 1e-12:
        return 0.0
    a = float(p @ d) / denom
    return min(1.0, max(0.0, a))


def apply_shrink(pred, mean: float, alpha: float):
    return alpha * np.asarray(pred, dtype=np.float64) + (1.0 - alpha) * mean

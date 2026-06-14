"""Shared-stimulus prior.

Every participant watches the *same* 24 trials, so trial T## identifies a
specific video clip. The average response to a clip -- its arousal / heart-rate
/ GSR trajectory over time -- is consistent across people and is therefore a
strong, legitimate predictor for held-out participants watching that clip. It is
derived purely from training labels (no test information).

We model the prior as the mean target per (trial, t_idx), optionally smoothed
along time to denoise, with graceful fallbacks (trial mean -> global mean) for
any (trial, t_idx) not seen in training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class StimulusPrior:
    def __init__(self, smooth_window: int = 5):
        self.smooth_window = smooth_window
        self.global_mean = 0.0
        self.by_ti = None       # Series indexed by (trial, t_idx)
        self.by_trial = None    # Series indexed by trial

    def fit(self, trial, t_idx, y) -> "StimulusPrior":
        df = pd.DataFrame({"trial": np.asarray(trial), "t_idx": np.asarray(t_idx),
                           "y": np.asarray(y, dtype=np.float64)}).dropna()
        self.global_mean = float(df["y"].mean())
        self.by_trial = df.groupby("trial")["y"].mean()
        proto = df.groupby(["trial", "t_idx"])["y"].mean()
        if self.smooth_window and self.smooth_window > 1:
            proto = (proto.groupby(level=0)
                     .transform(lambda s: s.rolling(self.smooth_window, center=True,
                                                    min_periods=1).mean()))
        self.by_ti = proto
        return self

    def predict(self, trial, t_idx) -> np.ndarray:
        df = pd.DataFrame({"trial": np.asarray(trial), "t_idx": np.asarray(t_idx)})
        p = df.set_index(["trial", "t_idx"]).index.map(self.by_ti).to_numpy(dtype=float)
        tr_fallback = df["trial"].map(self.by_trial).to_numpy(dtype=float)
        p = np.where(np.isnan(p), tr_fallback, p)
        p = np.where(np.isnan(p), self.global_mean, p)
        return p

    # -- persistence (for prediction.py) --
    def to_frame(self) -> pd.DataFrame:
        d = self.by_ti.reset_index()
        d.columns = ["trial", "t_idx", "proto"]
        d.attrs["global_mean"] = self.global_mean
        return d

    @classmethod
    def from_frames(cls, proto_df: pd.DataFrame, trial_means: pd.Series,
                    global_mean: float) -> "StimulusPrior":
        obj = cls(smooth_window=0)
        obj.by_ti = proto_df.set_index(["trial", "t_idx"])["proto"]
        obj.by_trial = trial_means
        obj.global_mean = float(global_mean)
        return obj

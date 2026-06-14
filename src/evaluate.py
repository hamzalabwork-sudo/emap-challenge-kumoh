"""Evaluation helpers: predicted-vs-actual time-course plots."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIGURES_DIR


def plot_timecourses(target: str, meta: pd.DataFrame, y_true, y_pred,
                     n_trials: int = 6, rmse_val: float | None = None):
    """Save a grid of predicted-vs-actual time courses for a few val trials."""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    df = meta.copy()
    df["y_true"] = np.asarray(y_true, dtype=np.float64)
    df["y_pred"] = np.asarray(y_pred, dtype=np.float64)
    keys = list(df.groupby(["participant", "trial"]).groups.keys())
    # pick a spread of trials
    pick = keys[:: max(1, len(keys) // n_trials)][:n_trials]

    rows = (len(pick) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(13, 2.6 * rows), squeeze=False)
    for ax, (p, t) in zip(axes.ravel(), pick):
        g = df[(df["participant"] == p) & (df["trial"] == t)].sort_values("t_idx")
        ax.plot(g["t_idx"], g["y_true"], label="actual", lw=1.8, color="#1f77b4")
        ax.plot(g["t_idx"], g["y_pred"], label="predicted", lw=1.8,
                color="#d62728", alpha=0.85)
        ax.set_title(f"P{p:03d}-T{t:02d}", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8, loc="best")
    title = f"{target}: predicted vs actual (val)"
    if rmse_val is not None:
        title += f"   RMSE={rmse_val:.4f}"
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(FIGURES_DIR, f"{target}_timecourse.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path

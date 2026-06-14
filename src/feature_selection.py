"""Subject-independent stability feature selection.

The challenge is explicitly about *feature selection*. We use an embedded,
model-based method made robust to the subject-independent setting:

  1. GroupKFold by participant (so importance is never inflated by a subject
     appearing in both train and validation of a fold).
  2. In each fold, fit a LightGBM regressor and read gain importances.
  3. Rank features within each fold, then aggregate across folds by:
        - mean gain importance (normalised per fold so folds weigh equally)
        - mean rank
        - stability = fraction of folds in which the feature lands in the top-K
  4. Keep the N highest mean-importance features.

This yields a compact, stable feature set plus a transparent importance table
that we export to outputs/selected_features/<target>_selected_features.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from config import N_FOLDS, SEED


def _fold_importances(X, y, groups, n_top, n_folds):
    import lightgbm as lgb

    feats = list(X.columns)
    gkf = GroupKFold(n_splits=n_folds)
    norm_imps = []        # per-fold importances normalised to sum 1
    top_hits = np.zeros(len(feats))

    for tr, _ in gkf.split(X, y, groups):
        model = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.05, num_leaves=63,
            min_child_samples=50, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_lambda=5.0, n_jobs=-1,
            random_state=SEED, verbose=-1,
        )
        model.fit(X.iloc[tr], y.iloc[tr])
        imp = model.booster_.feature_importance(importance_type="gain").astype(float)
        s = imp.sum()
        norm = imp / s if s > 0 else imp
        norm_imps.append(norm)
        top_idx = np.argsort(imp)[::-1][:n_top]
        top_hits[top_idx] += 1

    norm_imps = np.vstack(norm_imps)
    ranks = np.vstack([pd.Series(-row).rank(method="average").to_numpy()
                       for row in norm_imps])  # rank 1 == most important
    table = pd.DataFrame({
        "feature": feats,
        "mean_importance": norm_imps.mean(axis=0),
        "std_importance": norm_imps.std(axis=0),
        "mean_rank": ranks.mean(axis=0),
        "stability": top_hits / n_folds,    # fraction of folds in top-`n_top`
    })
    table = table.sort_values("mean_importance", ascending=False).reset_index(drop=True)
    return table


def select_features(X: pd.DataFrame, y: pd.Series, groups, n_select: int,
                    n_folds: int = N_FOLDS) -> tuple[list[str], pd.DataFrame]:
    """Return (selected_feature_names, full_ranked_importance_table)."""
    table = _fold_importances(X, y, groups, n_top=n_select, n_folds=n_folds)
    table["selected"] = False
    table.loc[: n_select - 1, "selected"] = True
    selected = table.loc[table["selected"], "feature"].tolist()
    return selected, table

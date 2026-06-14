"""Train the full EMAP pipeline and evaluate on the provided validation set.

For every regression target (arousal, heart rate, GSR):
  1. assemble the candidate feature pool and drop NaN-target rows
  2. subject-independent stability feature selection  -> selected_features.csv
  3. compare models (ridge / lightgbm) with GroupKFold out-of-fold predictions
  4. tune the per-trial smoothing window on the OOF predictions
  5. refit the winner on all of train, evaluate on val, save artifacts + plot

For the bonus classification task (binary arousal) we compare:
  * thresholding the smoothed arousal regression at 0.5
  * a dedicated LightGBM classifier
and keep whichever wins F1 out-of-fold.

Run:  python src/train.py            # all targets
      python src/train.py arousal    # a single target
"""
from __future__ import annotations

import json
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

from config import (AROUSAL_THRESHOLD, BLEND_WEIGHTS, FEATURE_POOL, FEATURES_DIR,
                    MODELS_DIR, N_FOLDS, N_SELECTED, PROTO_SMOOTH, REPORTS_DIR,
                    SMOOTHING_WINDOWS, TARGETS, USE_ENGINEERED, USE_STIMULUS_PRIOR)
from data import eeg_columns, feature_columns, load_split
from evaluate import plot_timecourses
from feature_engineering import engineer
from feature_selection import select_features
from models import (apply_shrink, make_classifier, make_regressor, optimal_shrink,
                    rmse, smooth_per_trial)
from stimulus_prior import StimulusPrior

META = ["participant", "trial", "t_idx", "t_norm"]


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Candidate-feature frame for a split (computed once, shared by all targets).

    With USE_ENGINEERED the 256 raw EEG features are enriched with regional
    powers, ratios, asymmetry and within-trial temporal context. Temporal
    features are computed on full trials here -- NaN-target rows are dropped
    later, per target, so temporal context is never truncated.
    """
    eeg = eeg_columns(df.columns)
    meta = df[META]
    if USE_ENGINEERED:
        return engineer(df, eeg, meta, include_raw=True).reset_index(drop=True)
    return df[eeg].reset_index(drop=True)


def add_pool_extras(X: pd.DataFrame, df: pd.DataFrame, target_name: str,
                    target_col: str) -> pd.DataFrame:
    """If a target's pool is 'all', append peripheral features (minus target)."""
    if FEATURE_POOL[target_name] == "eeg":
        return X
    extra = [c for c in feature_columns(df.columns)
             if c not in eeg_columns(df.columns) and c != target_col]
    return pd.concat([X, df[extra].reset_index(drop=True)], axis=1)


def oof_predict(model_name, X, y, groups, n_folds=N_FOLDS):
    """Subject-independent out-of-fold predictions aligned to X's row order."""
    oof = np.full(len(y), np.nan)
    gkf = GroupKFold(n_splits=n_folds)
    for tr, va in gkf.split(X, y, groups):
        m = make_regressor(model_name)
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict(X.iloc[va])
    return oof


def oof_prior(meta, y, groups, n_folds=N_FOLDS):
    """Leakage-safe out-of-fold stimulus-prior predictions (fit per fold)."""
    oof = np.full(len(y), np.nan)
    gkf = GroupKFold(n_splits=n_folds)
    tr_arr, ti_arr, y_arr = (meta["trial"].to_numpy(), meta["t_idx"].to_numpy(),
                             y.to_numpy())
    for tr, va in gkf.split(meta, y, groups):
        sp = StimulusPrior(PROTO_SMOOTH).fit(tr_arr[tr], ti_arr[tr], y_arr[tr])
        oof[va] = sp.predict(tr_arr[va], ti_arr[va])
    return oof


def oof_predict_clf(X, y_bin, groups, n_folds=N_FOLDS):
    oof = np.full(len(y_bin), np.nan)
    gkf = GroupKFold(n_splits=n_folds)
    for tr, va in gkf.split(X, y_bin, groups):
        m = make_classifier("lightgbm")
        m.fit(X.iloc[tr], y_bin.iloc[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return oof


def run_target(target_name: str, X_tr_full: pd.DataFrame, df_tr: pd.DataFrame,
               X_va_full: pd.DataFrame, df_va: pd.DataFrame) -> dict:
    cfg = TARGETS[target_name]
    target_col = cfg["col"]
    t0 = time.time()
    print(f"\n{'#'*70}\n# TARGET: {target_name}  ({target_col})\n{'#'*70}")

    X_tr_pool = add_pool_extras(X_tr_full, df_tr, target_name, target_col)
    X_va_pool = add_pool_extras(X_va_full, df_va, target_name, target_col)
    pool = list(X_tr_pool.columns)
    print(f"candidate features: {len(pool)}  "
          f"({FEATURE_POOL[target_name]} pool, engineered={USE_ENGINEERED})")

    # ---- assemble train (drop NaN target rows) -------------------------
    m = df_tr[target_col].notna().to_numpy()
    X = X_tr_pool.loc[m].reset_index(drop=True)
    y = df_tr.loc[m, target_col].reset_index(drop=True)
    meta = df_tr.loc[m, META].reset_index(drop=True)
    groups = meta["participant"].to_numpy()
    print(f"train rows: {len(X):,}  participants: {meta['participant'].nunique()}")

    # ---- feature selection (deterministic -> cached) -------------------
    os.makedirs(FEATURES_DIR, exist_ok=True)
    fs_path = os.path.join(FEATURES_DIR, f"{target_name}_selected_features.csv")
    if os.path.exists(fs_path) and not os.environ.get("EMAP_REFRESH_FS"):
        table = pd.read_csv(fs_path)
        selected = table.loc[table["selected"], "feature"].tolist()
        print(f"selecting features... reused cache ({fs_path})")
    else:
        print("selecting features (subject-independent stability)...")
        selected, table = select_features(X, y, groups, N_SELECTED)
        table.to_csv(fs_path, index=False)
    print(f"  kept {len(selected)}/{len(pool)} -> {fs_path}")
    print("  top 8:", ", ".join(selected[:8]))
    Xs = X[selected]

    # ---- model + prior-blend + smoothing + shrink selection (OOF) ------
    # Final prediction = shrink( w*prior + (1-w)*smoothed_eeg , mean , alpha ).
    #   * w     blends the shared-stimulus prior with the EEG model
    #   * alpha (closed form) shrinks toward the mean -> never worse than naive
    # All chosen on subject-independent out-of-fold predictions.
    train_mean = float(y.mean())
    naive_rmse = rmse(y, np.full(len(y), train_mean))
    proto_oof = (oof_prior(meta, y, groups) if USE_STIMULUS_PRIOR
                 else np.full(len(y), train_mean))
    weights = BLEND_WEIGHTS if USE_STIMULUS_PRIOR else [0.0]
    print(f"  prior OOF RMSE={rmse(y, proto_oof):.5f}  naive OOF RMSE={naive_rmse:.5f}")

    best = {"rmse": np.inf}
    for model_name in ("ridge", "lightgbm", "xgboost"):
        oof = oof_predict(model_name, Xs, y, groups)
        smoothed = {w: smooth_per_trial(oof, meta, w) for w in SMOOTHING_WINDOWS}
        for win in SMOOTHING_WINDOWS:
            for bw in weights:
                blend = bw * proto_oof + (1.0 - bw) * smoothed[win]
                a = optimal_shrink(y, blend, train_mean)
                r = rmse(y, apply_shrink(blend, train_mean, a))
                if r < best["rmse"]:
                    best = {"model": model_name, "window": win, "blend": bw,
                            "alpha": a, "rmse": r}
        print(f"  {model_name:9s} OOF RMSE raw={rmse(y, oof):.5f}")
    print(f"  -> winner: {best['model']} | window={best['window']} | "
          f"prior_w={best['blend']:.2f} | shrink={best['alpha']:.3f} | "
          f"CV RMSE={best['rmse']:.5f}")

    # ---- refit on all train --------------------------------------------
    model = make_regressor(best["model"])
    model.fit(Xs, y)
    prior = StimulusPrior(PROTO_SMOOTH).fit(meta["trial"], meta["t_idx"], y) \
        if USE_STIMULUS_PRIOR else None

    # ---- validation ----------------------------------------------------
    mv = df_va[target_col].notna().to_numpy()
    Xv = X_va_pool.loc[mv, selected]
    yv = df_va.loc[mv, target_col].to_numpy()
    metav = df_va.loc[mv, META].reset_index(drop=True)
    pv_raw = model.predict(Xv)
    pv_sm = smooth_per_trial(pv_raw, metav, best["window"])
    proto_v = (prior.predict(metav["trial"], metav["t_idx"]) if prior is not None
               else np.full(len(yv), train_mean))
    pv_blend = best["blend"] * proto_v + (1.0 - best["blend"]) * pv_sm
    pv = apply_shrink(pv_blend, train_mean, best["alpha"])
    val_rmse = rmse(yv, pv)
    val_rmse_raw = rmse(yv, pv_raw)
    val_naive = rmse(yv, np.full(len(yv), train_mean))
    print(f"VAL RMSE: raw={val_rmse_raw:.5f}  final={val_rmse:.5f}  "
          f"(naive={val_naive:.5f})")

    plot_timecourses(target_name, metav, yv, pv, rmse_val=val_rmse)

    # ---- save artifacts ------------------------------------------------
    tdir = os.path.join(MODELS_DIR, target_name)
    os.makedirs(tdir, exist_ok=True)
    joblib.dump(model, os.path.join(tdir, "model.joblib"))
    trial_means = {}
    if prior is not None:
        prior.to_frame().to_parquet(os.path.join(tdir, "prior.parquet"), index=False)
        trial_means = {int(k): float(v) for k, v in prior.by_trial.items()}
    artifact = {
        "target": target_name, "target_col": target_col,
        "feature_pool": FEATURE_POOL[target_name],
        "selected_features": selected,
        "model": best["model"], "smoothing_window": best["window"],
        "blend_weight": best["blend"], "use_prior": USE_STIMULUS_PRIOR,
        "prior_trial_means": trial_means,
        "shrink_alpha": best["alpha"], "train_mean": train_mean,
        "cv_rmse": best["rmse"], "naive_cv_rmse": naive_rmse,
        "val_rmse": val_rmse, "val_naive_rmse": val_naive,
        "val_rmse_unsmoothed": val_rmse_raw,
    }
    with open(os.path.join(tdir, "meta.json"), "w") as fh:
        json.dump(artifact, fh, indent=2)

    result = {"target": target_name, "cv_rmse": round(best["rmse"], 6),
              "val_rmse": round(val_rmse, 6), "val_naive": round(val_naive, 6),
              "model": best["model"], "window": best["window"],
              "prior_w": best["blend"], "shrink": round(best["alpha"], 3),
              "n_features": len(selected), "seconds": round(time.time() - t0, 1)}

    # ---- bonus: binary arousal classification --------------------------
    if target_name == "arousal":
        result.update(run_arousal_classification(
            Xs, y, meta, groups, selected, X_va_pool, df_va, model, best["window"]))
    print(f"[{target_name}] done in {result['seconds']}s")
    return result


def run_arousal_classification(Xs, y, meta, groups, selected, X_va_pool, df_va,
                               reg_model, smooth_window) -> dict:
    """Compare thresholded-regression vs a dedicated classifier (F1)."""
    print("-- bonus classification (binary arousal) --")
    y_bin = (y.to_numpy() > AROUSAL_THRESHOLD).astype(int)

    # approach A: threshold the smoothed regression OOF
    oof_reg = oof_predict("lightgbm", Xs, y, groups)
    oof_reg_s = smooth_per_trial(oof_reg, meta, smooth_window)
    f1_thresh = f1_score(y_bin, (oof_reg_s > AROUSAL_THRESHOLD).astype(int))

    # approach B: dedicated classifier OOF (smoothed probability)
    oof_prob = oof_predict_clf(Xs, pd.Series(y_bin), groups)
    oof_prob_s = smooth_per_trial(oof_prob, meta, smooth_window)
    f1_clf = f1_score(y_bin, (oof_prob_s > 0.5).astype(int))
    print(f"  OOF F1  threshold-reg={f1_thresh:.4f}  dedicated-clf={f1_clf:.4f}")

    use_clf = f1_clf >= f1_thresh
    # validation F1
    mv = df_va[TARGETS["arousal"]["col"]].notna().to_numpy()
    Xv = X_va_pool.loc[mv, selected]
    yv_bin = (df_va.loc[mv, TARGETS["arousal"]["col"]].to_numpy() > AROUSAL_THRESHOLD).astype(int)
    metav = df_va.loc[mv, META].reset_index(drop=True)

    clf = None
    if use_clf:
        clf = make_classifier("lightgbm")
        clf.fit(Xs, pd.Series(y_bin))
        probv = smooth_per_trial(clf.predict_proba(Xv)[:, 1], metav, smooth_window)
        predv = (probv > 0.5).astype(int)
    else:
        regv = smooth_per_trial(reg_model.predict(Xv), metav, smooth_window)
        predv = (regv > AROUSAL_THRESHOLD).astype(int)
    val_f1 = f1_score(yv_bin, predv)
    print(f"  approach={'dedicated-clf' if use_clf else 'threshold-reg'}  VAL F1={val_f1:.4f}")

    tdir = os.path.join(MODELS_DIR, "arousal")
    os.makedirs(tdir, exist_ok=True)
    if clf is not None:
        joblib.dump(clf, os.path.join(tdir, "classifier.joblib"))
    with open(os.path.join(tdir, "classification.json"), "w") as fh:
        json.dump({"approach": "dedicated-clf" if use_clf else "threshold-reg",
                   "threshold": AROUSAL_THRESHOLD, "smoothing_window": smooth_window,
                   "oof_f1": max(f1_thresh, f1_clf), "val_f1": val_f1}, fh, indent=2)
    return {"cls_approach": "dedicated-clf" if use_clf else "threshold-reg",
            "cls_oof_f1": max(f1_thresh, f1_clf), "cls_val_f1": val_f1}


def main():
    targets = sys.argv[1:] or list(TARGETS.keys())
    print("loading data...")
    df_tr = load_split("train")
    df_va = load_split("val")
    print(f"building feature frames (engineered={USE_ENGINEERED})...")
    X_tr_full = build_feature_frame(df_tr)
    X_va_full = build_feature_frame(df_va)
    print(f"  candidate pool: {X_tr_full.shape[1]} features")
    results = [run_target(t, X_tr_full, df_tr, X_va_full, df_va) for t in targets]

    os.makedirs(REPORTS_DIR, exist_ok=True)
    summ = pd.DataFrame(results)
    summ.to_csv(os.path.join(REPORTS_DIR, "summary.csv"), index=False)
    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    print(summ.to_string(index=False))
    print(f"\nsaved -> {os.path.join(REPORTS_DIR, 'summary.csv')}")


if __name__ == "__main__":
    main()

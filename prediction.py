"""EMAP challenge - inference / prediction entry point.

Loads the trained artifacts (per-target model, selected features, smoothing
window, and the binary-arousal classifier) and produces predictions for every
trial CSV in a test folder.

Usage
-----
    python prediction.py --test_dir path/to/test --out outputs/predictions

Each input file is `Features_P###-T##.csv` (one trial). The script rebuilds the
exact engineered feature set used in training, predicts arousal / heart rate /
GSR, applies per-trial temporal smoothing, derives the binary arousal class,
and writes:

    <out>/predictions.csv              # long table, one row per timepoint
    <out>/<target>_predictions.csv     # wide per-target tables
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, SRC)

from config import (AROUSAL_THRESHOLD, MODELS_DIR, PRED_DIR, TARGETS,  # noqa: E402
                    USE_ENGINEERED)
from data import _add_meta, _parse_name, eeg_columns, feature_columns  # noqa: E402
from feature_engineering import engineer  # noqa: E402
from models import apply_shrink, smooth_per_trial  # noqa: E402
from stimulus_prior import StimulusPrior  # noqa: E402

META = ["participant", "trial", "t_idx", "t_norm"]


def load_folder(test_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(test_dir, "Features_P*.csv")))
    if not files:
        raise SystemExit(f"no Features_P*.csv files found in {test_dir}")
    frames = [_add_meta(pd.read_csv(f), *_parse_name(f)) for f in files]
    print(f"loaded {len(files)} trial files from {test_dir}")
    return pd.concat(frames, ignore_index=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    eeg = eeg_columns(df.columns)
    meta = df[META]
    if USE_ENGINEERED:
        return engineer(df, eeg, meta, include_raw=True).reset_index(drop=True)
    return df[eeg].reset_index(drop=True)


def _load_artifact(target: str):
    tdir = os.path.join(MODELS_DIR, target)
    with open(os.path.join(tdir, "meta.json")) as fh:
        meta = json.load(fh)
    model = joblib.load(os.path.join(tdir, "model.joblib"))
    prior = None
    ppath = os.path.join(tdir, "prior.parquet")
    if meta.get("use_prior") and os.path.exists(ppath):
        proto_df = pd.read_parquet(ppath)
        tmeans = pd.Series({int(k): v for k, v in meta["prior_trial_means"].items()})
        prior = StimulusPrior.from_frames(proto_df, tmeans, meta["train_mean"])
    return model, meta, prior


def predict(test_dir: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    df = load_folder(test_dir)
    feats = build_features(df)
    metac = df[META].reset_index(drop=True)

    out = df[["participant", "trial", "t_idx"]].copy()
    for target in TARGETS:
        model, meta, prior = _load_artifact(target)
        cols = meta["selected_features"]
        missing = [c for c in cols if c not in feats.columns]
        if missing:
            raise SystemExit(f"[{target}] missing engineered features: {missing[:5]}")
        raw = model.predict(feats[cols])
        sm = smooth_per_trial(raw, metac, meta["smoothing_window"])
        bw = meta.get("blend_weight", 0.0)
        if prior is not None and bw > 0:
            proto = prior.predict(metac["trial"], metac["t_idx"])
            sm = bw * proto + (1.0 - bw) * sm
        pred = apply_shrink(sm, meta["train_mean"], meta["shrink_alpha"])
        out[f"pred_{target}"] = pred
        # tidy per-target wide file
        wide = df[["participant", "trial", "t_idx"]].copy()
        wide[f"pred_{target}"] = pred
        wide.to_csv(os.path.join(out_dir, f"{target}_predictions.csv"), index=False)
        print(f"  [{target}] predicted ({meta['model']}, smooth="
              f"{meta['smoothing_window']})")

    # binary arousal class
    cls_path = os.path.join(MODELS_DIR, "arousal", "classification.json")
    if os.path.exists(cls_path):
        with open(cls_path) as fh:
            cls = json.load(fh)
        if cls["approach"] == "dedicated-clf":
            clf = joblib.load(os.path.join(MODELS_DIR, "arousal", "classifier.joblib"))
            _, ameta, _ = _load_artifact("arousal")
            prob = smooth_per_trial(clf.predict_proba(feats[ameta["selected_features"]])[:, 1],
                                    metac, cls["smoothing_window"])
            out["pred_arousal_class"] = (prob > 0.5).astype(int)
        else:
            out["pred_arousal_class"] = (out["pred_arousal"] > AROUSAL_THRESHOLD).astype(int)
        print(f"  [arousal-class] approach={cls['approach']}")

    path = os.path.join(out_dir, "predictions.csv")
    out.to_csv(path, index=False)
    print(f"wrote {len(out):,} rows -> {path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_dir", required=True, help="folder of Features_P*.csv")
    ap.add_argument("--out", default=PRED_DIR, help="output directory")
    args = ap.parse_args()
    predict(args.test_dir, args.out)

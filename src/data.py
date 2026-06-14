"""Data loading and assembly for the EMAP challenge.

Merges the three split train folders into one frame, attaches participant /
trial / within-trial-index metadata (needed for subject-independent CV, for
per-trial temporal smoothing, and for time-course plots), and caches the
result to parquet so repeated runs are fast.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

from config import (CACHE_DIR, LABEL_COL, PERIPHERAL_COLS, TRAIN_DIRS, VAL_DIR)

FNAME_RE = re.compile(r"Features_P(\d+)-T(\d+)\.csv$")
META_COLS = ["participant", "trial", "t_idx", "t_norm"]


def eeg_columns(columns) -> list[str]:
    return [c for c in columns if c.startswith("EEG_")]


def feature_columns(columns) -> list[str]:
    """All model-usable feature columns (EEG + peripheral), excluding label/meta."""
    return [c for c in columns if c.startswith("EEG_") or c in PERIPHERAL_COLS]


def _list_files(dirs):
    files = []
    for d in dirs:
        files.extend(sorted(glob.glob(os.path.join(d, "Features_P*.csv"))))
    return files


def _parse_name(path):
    m = FNAME_RE.search(os.path.basename(path))
    if not m:
        raise ValueError(f"unexpected filename: {path}")
    return int(m.group(1)), int(m.group(2))


def _add_meta(df: pd.DataFrame, p: int, t: int) -> pd.DataFrame:
    """Prepend participant/trial/within-trial index columns without fragmenting."""
    n = len(df)
    meta = pd.DataFrame({
        "participant": np.full(n, p, dtype=np.int32),
        "trial": np.full(n, t, dtype=np.int32),
        "t_idx": np.arange(n, dtype=np.int32),
        "t_norm": np.arange(n, dtype=np.float64) / max(n - 1, 1),
    })
    return pd.concat([meta, df.reset_index(drop=True)], axis=1)


def _load_files(files) -> pd.DataFrame:
    frames = [_add_meta(pd.read_csv(f), *_parse_name(f)) for f in files]
    return pd.concat(frames, ignore_index=True)


def load_split(split: str, use_cache: bool = True) -> pd.DataFrame:
    """Return one tidy frame for 'train' or 'val'.

    Columns: participant, trial, t_idx, t_norm, <256 EEG>, <4 peripheral>, label.
    """
    assert split in ("train", "val")
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"{split}.parquet")
    if use_cache and os.path.exists(cache):
        return pd.read_parquet(cache)

    files = _list_files(TRAIN_DIRS if split == "train" else [VAL_DIR])
    df = _load_files(files)
    try:
        df.to_parquet(cache, index=False)
    except Exception as e:  # pyarrow/fastparquet missing -> fall back to pickle
        print(f"  [data] parquet cache failed ({e}); using pickle")
        df.to_pickle(cache.replace(".parquet", ".pkl"))
    return df


def load_trial_frame(path: str) -> pd.DataFrame:
    """Load a single test/val trial CSV with the same metadata columns.

    Used by prediction.py at inference time (one file == one trial).
    """
    p, t = _parse_name(path)
    return _add_meta(pd.read_csv(path), p, t)


if __name__ == "__main__":
    for split in ("train", "val"):
        df = load_split(split, use_cache=False)
        feats = feature_columns(df.columns)
        print(f"{split:5s}: {df.shape[0]:,} rows  {len(feats)} features  "
              f"{df['participant'].nunique()} participants  "
              f"{df.groupby(['participant','trial']).ngroups} trials  "
              f"label NaN={df[LABEL_COL].isna().sum()}")

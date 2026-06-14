"""Profile the EMAP dataset to confirm assumptions before building the pipeline.

Scans every train/val CSV and reports:
  - file / participant / trial counts
  - column schema (EEG vs peripheral vs label)
  - missing-value pattern (per column, and the first-row label quirk)
  - constant / near-constant columns
  - value ranges and label distribution per split
  - per-target row availability (arousal / heart rate / GSR)
"""
from __future__ import annotations

import glob
import os
import re
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIRS = [
    os.path.join(ROOT, "train", "P1-40"),
    os.path.join(ROOT, "train", "P41-80"),
    os.path.join(ROOT, "train", "P81-90"),
]
VAL_DIR = os.path.join(ROOT, "val")

FNAME_RE = re.compile(r"Features_P(\d+)-T(\d+)\.csv$")
LABEL_COL = "LABEL_SR_Arousal"
PERIPHERAL = ["heartrate_mean", "GSR_mean", "IRPleth_mean", "Respir_mean"]


def list_files(dirs):
    files = []
    for d in dirs:
        files.extend(sorted(glob.glob(os.path.join(d, "Features_P*.csv"))))
    return files


def parse_name(path):
    m = FNAME_RE.search(os.path.basename(path))
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def profile(split_name, files):
    print(f"\n{'='*70}\n{split_name.upper()}  ({len(files)} files)\n{'='*70}")
    participants = defaultdict(int)
    n_rows_total = 0
    row_counts = []
    first_row_label_nan = 0
    nan_counts = defaultdict(int)          # non-first-row NaNs per column
    col_min = {}
    col_max = {}
    label_vals = []
    cols_ref = None

    for f in files:
        p, t = parse_name(f)
        participants[p] += 1
        df = pd.read_csv(f)
        if cols_ref is None:
            cols_ref = list(df.columns)
        elif list(df.columns) != cols_ref:
            print(f"  !! column mismatch in {os.path.basename(f)}")
        n = len(df)
        row_counts.append(n)
        n_rows_total += n

        # first-row label quirk
        if pd.isna(df[LABEL_COL].iloc[0]):
            first_row_label_nan += 1

        # NaNs excluding the known first-row label
        body = df.iloc[1:]
        nulls = df.isna().sum()
        nulls[LABEL_COL] = body[LABEL_COL].isna().sum()  # exclude first-row label
        for c, v in nulls.items():
            if v:
                nan_counts[c] += int(v)

        # ranges
        num = df.select_dtypes(include=[np.number])
        mn, mx = num.min(), num.max()
        for c in num.columns:
            col_min[c] = mn[c] if c not in col_min else min(col_min[c], mn[c])
            col_max[c] = mx[c] if c not in col_max else max(col_max[c], mx[c])

        label_vals.append(df[LABEL_COL].dropna().to_numpy())

    # ---- report ----
    n_eeg = sum(1 for c in cols_ref if c.startswith("EEG_"))
    print(f"participants            : {len(participants)}")
    print(f"trials/participant      : min={min(participants.values())} "
          f"max={max(participants.values())}")
    fewer = {p: c for p, c in sorted(participants.items()) if c < 24}
    if fewer:
        print(f"participants <24 trials : {fewer}")
    print(f"total rows              : {n_rows_total:,}")
    print(f"rows/file               : min={min(row_counts)} max={max(row_counts)} "
          f"mean={np.mean(row_counts):.1f}")
    print(f"columns                 : {len(cols_ref)} "
          f"({n_eeg} EEG + {len(PERIPHERAL)} peripheral + 1 label)")
    print(f"files w/ NaN first label: {first_row_label_nan}/{len(files)}")

    if nan_counts:
        print("NaNs (excluding first-row label):")
        for c, v in sorted(nan_counts.items(), key=lambda x: -x[1])[:15]:
            print(f"    {c:24s} {v}")
    else:
        print("NaNs (excluding first-row label): NONE")

    # constant / near-constant columns
    const = [c for c in cols_ref if c in col_min and col_min[c] == col_max[c]]
    print(f"constant columns        : {len(const)} {const[:10]}")

    # label distribution
    lab = np.concatenate(label_vals)
    print(f"{LABEL_COL} (n={len(lab):,}): "
          f"min={lab.min():.4f} max={lab.max():.4f} mean={lab.mean():.4f} "
          f"std={lab.std():.4f}")
    lo = (lab <= 0.5).mean()
    print(f"    binary split  Low(<=0.5)={lo*100:.1f}%  High(>0.5)={(1-lo)*100:.1f}%")

    # peripheral target ranges
    print("peripheral target ranges:")
    for c in PERIPHERAL:
        print(f"    {c:18s} [{col_min[c]:.4g}, {col_max[c]:.4g}]")

    # EEG global range
    eeg_mins = [col_min[c] for c in cols_ref if c.startswith("EEG_")]
    eeg_maxs = [col_max[c] for c in cols_ref if c.startswith("EEG_")]
    print(f"EEG global range        : [{min(eeg_mins):.4g}, {max(eeg_maxs):.4g}]")
    return cols_ref


if __name__ == "__main__":
    train_files = list_files(TRAIN_DIRS)
    val_files = list_files([VAL_DIR])
    cols = profile("train", train_files)
    profile("val", val_files)
    print("\nDone.")

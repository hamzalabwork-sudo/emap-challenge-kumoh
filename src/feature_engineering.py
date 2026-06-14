"""Domain-informed feature engineering for EMAP.

Instantaneous EEG band power is a weak predictor of moment-to-moment affect,
so we enrich the 256 raw features with constructs known to track arousal /
physiological state, plus the temporal structure of a trial:

  * regional band powers   - mean log-power per scalp region x band
  * band ratios            - Beta/Alpha (engagement), Theta/Beta, Gamma/Beta ...
  * frontal asymmetry      - left/right alpha & beta imbalance (affect marker)
  * temporal context       - within-trial position + rolling means (slow drift)
  * within-trial z-scores  - remove per-subject/session baseline so the model
                             generalises to unseen subjects (subject-independent)

All temporal operations are computed strictly within a (participant, trial) so
they are valid at inference time, where one file == one trial.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

BANDS = ["Theta", "Alpha", "Beta", "Gamma"]

# scalp regions (10-20 montage) -> arousal/affect literature groups by region
REGIONS = {
    "front": ["Fp1", "Fp2", "AF7", "AF8", "AF3", "AF4", "AFz",
              "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "Fz"],
    "centr": ["FC1", "FC2", "FC3", "FC4", "FC5", "FC6", "FCz",
              "C1", "C2", "C3", "C4", "C5", "C6", "Cz",
              "CP1", "CP2", "CP3", "CP4", "CP5", "CP6", "CPz"],
    "temp":  ["FT7", "FT8", "FT9", "FT10", "T7", "T8",
              "TP7", "TP8", "TP9", "TP10"],
    "parie": ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "Pz",
              "PO3", "PO4", "PO7", "PO8", "POz"],
    "occip": ["O1", "O2", "Oz"],
}
# left/right pairs for frontal asymmetry
LEFT_FRONT = ["Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7"]
RIGHT_FRONT = ["Fp2", "AF8", "AF4", "F2", "F4", "F6", "F8"]

ROLL_WINDOW = 9     # rolling-mean window (within trial) for temporal context


def _col(ch, band):
    return f"EEG_{ch}_{band}"


def _safe_log(s):
    return np.log1p(np.clip(s, 0, None))


def _region_band_means(df, eeg):
    """Mean log band-power per region x band."""
    out = {}
    for band in BANDS:
        for reg, chans in REGIONS.items():
            cols = [_col(c, band) for c in chans if _col(c, band) in eeg]
            if cols:
                out[f"reg_{reg}_{band}"] = _safe_log(df[cols]).mean(axis=1)
    return pd.DataFrame(out, index=df.index)


def _global_band_means(df, eeg):
    out = {}
    for band in BANDS:
        cols = [c for c in eeg if c.endswith("_" + band)]
        out[f"glob_{band}"] = _safe_log(df[cols]).mean(axis=1)
    return pd.DataFrame(out, index=df.index)


def _band_ratios(glob):
    """Classic EEG indices from global band powers (log-space differences)."""
    g = glob
    out = pd.DataFrame(index=g.index)
    out["ratio_beta_alpha"] = g["glob_Beta"] - g["glob_Alpha"]          # engagement
    out["ratio_theta_beta"] = g["glob_Theta"] - g["glob_Beta"]          # inattention
    out["ratio_gamma_beta"] = g["glob_Gamma"] - g["glob_Beta"]
    out["ratio_theta_alpha"] = g["glob_Theta"] - g["glob_Alpha"]
    out["engagement"] = g["glob_Beta"] - np.logaddexp(g["glob_Alpha"], g["glob_Theta"])
    out["total_power"] = np.logaddexp.reduce(
        np.vstack([g[f"glob_{b}"].to_numpy() for b in BANDS]), axis=0)
    return out


def _frontal_asymmetry(df, eeg):
    out = pd.DataFrame(index=df.index)
    for band in ("Alpha", "Beta"):
        lc = [_col(c, band) for c in LEFT_FRONT if _col(c, band) in eeg]
        rc = [_col(c, band) for c in RIGHT_FRONT if _col(c, band) in eeg]
        if lc and rc:
            out[f"asym_{band}"] = _safe_log(df[rc]).mean(axis=1) - \
                                  _safe_log(df[lc]).mean(axis=1)
    return out


def _temporal(df, base_cols, meta):
    """Within-trial rolling mean and within-trial z-score of `base_cols`."""
    key = pd.Series(list(zip(meta["participant"], meta["trial"])), index=df.index)
    grp = df[base_cols].groupby(key, sort=False)
    roll = grp.transform(
        lambda x: x.rolling(ROLL_WINDOW, center=True, min_periods=1).mean())
    roll.columns = [f"{c}_roll" for c in base_cols]
    # within-trial z-score (subject/session baseline removal)
    mean = grp.transform("mean")
    std = grp.transform("std").replace(0, 1.0).fillna(1.0)
    wz = (df[base_cols] - mean) / std
    wz.columns = [f"{c}_wz" for c in base_cols]
    return pd.concat([roll, wz], axis=1)


def engineer(df: pd.DataFrame, eeg_cols: list[str], meta: pd.DataFrame,
             include_raw: bool = True) -> pd.DataFrame:
    """Return the full engineered candidate-feature frame (no label / meta)."""
    parts = []
    if include_raw:
        parts.append(df[eeg_cols])

    glob = _global_band_means(df, eeg_cols)
    reg = _region_band_means(df, eeg_cols)
    ratios = _band_ratios(glob)
    asym = _frontal_asymmetry(df, eeg_cols)
    parts += [glob, reg, ratios, asym]

    # temporal context on the compact aggregate set (cheap + informative)
    agg = pd.concat([glob, reg, ratios], axis=1)
    temporal = _temporal(agg, list(agg.columns), meta)
    parts.append(temporal)

    # within-trial position
    parts.append(pd.DataFrame({"t_norm": meta["t_norm"].to_numpy()}, index=df.index))

    out = pd.concat(parts, axis=1)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


if __name__ == "__main__":
    # quick self-test on a small slice
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from data import load_split, eeg_columns
    df = load_split("val").head(2000).reset_index(drop=True)
    eeg = eeg_columns(df.columns)
    meta = df[["participant", "trial", "t_idx", "t_norm"]]
    feats = engineer(df, eeg, meta)
    print("engineered shape:", feats.shape)
    print("n raw:", len(eeg), "n engineered total:", feats.shape[1])
    print("sample new cols:", [c for c in feats.columns if not c.startswith("EEG_")][:20])
    print("NaNs:", int(feats.isna().sum().sum()), "infs:",
          int(np.isinf(feats.to_numpy()).sum()))

"""Central configuration for the EMAP challenge pipeline.

One place to control feature pools, targets, CV, feature-selection size, and
the temporal post-processing. Keeping it here makes the whole run reproducible
and the report easy to describe.
"""
from __future__ import annotations

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_DIRS = [
    os.path.join(ROOT, "train", "P1-40"),
    os.path.join(ROOT, "train", "P41-80"),
    os.path.join(ROOT, "train", "P81-90"),
]
VAL_DIR = os.path.join(ROOT, "val")

OUT = os.path.join(ROOT, "outputs")
CACHE_DIR = os.path.join(OUT, "cache")
MODELS_DIR = os.path.join(OUT, "models")
FEATURES_DIR = os.path.join(OUT, "selected_features")
FIGURES_DIR = os.path.join(OUT, "figures")
REPORTS_DIR = os.path.join(OUT, "reports")
PRED_DIR = os.path.join(OUT, "predictions")

SEED = 42

# ---- schema -------------------------------------------------------------
LABEL_COL = "LABEL_SR_Arousal"
PERIPHERAL_COLS = ["heartrate_mean", "GSR_mean", "IRPleth_mean", "Respir_mean"]

# ---- prediction targets -------------------------------------------------
# name -> (column that holds the ground truth, kind)
TARGETS = {
    "arousal": {"col": LABEL_COL, "kind": "regression"},
    "heartrate": {"col": "heartrate_mean", "kind": "regression"},
    "gsr": {"col": "GSR_mean", "kind": "regression"},
}

# Candidate feature pool per target.
#   "eeg"  -> the 256 EEG band-power features only (leakage-free, consistent
#             across all three targets, and the scientifically clean framing:
#             predict affective / physiological state from brain activity).
#   "all"  -> EEG + peripheral features (minus the target column itself).
# Default to EEG-only so heart-rate is never trivially read off the PPG-derived
# IRPleth channel, and so the feature-selection story is identical for all
# three targets. Flip per target here if we decide multimodal arousal helps.
FEATURE_POOL = {
    "arousal": "eeg",
    "heartrate": "eeg",
    "gsr": "eeg",
}

# ---- cross-validation ---------------------------------------------------
N_FOLDS = 5            # GroupKFold by participant -> subject-independent

# ---- feature engineering ------------------------------------------------
# Enrich the 256 raw EEG features with regional powers, band ratios, frontal
# asymmetry, within-trial temporal context, and within-trial z-scores before
# feature selection. See feature_engineering.py.
USE_ENGINEERED = True

# ---- feature selection --------------------------------------------------
N_SELECTED = 64        # features kept per target (reported in selected_features csv)

# ---- shared-stimulus prior ---------------------------------------------
# All participants watch the same 24 clips, so the average per-(trial, t_idx)
# response is a strong, training-derived predictor for held-out participants.
# We blend it with the EEG model; the blend weight is tuned on OOF. Requires the
# test set to reuse the same trial numbering (same clips) -- true by design.
USE_STIMULUS_PRIOR = True
PROTO_SMOOTH = 5                                   # smooth prototype along time
BLEND_WEIGHTS = [0.0, 0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # weight on prior

# ---- temporal post-processing ------------------------------------------
# Predictions are smooth time courses within a trial; smoothing the per-trial
# prediction sequence reduces RMSE. Window is tuned on CV among these options.
SMOOTHING_WINDOWS = [1, 3, 5, 7, 9, 11, 15, 21, 31, 41, 61]   # 1 == no smoothing

# ---- classification -----------------------------------------------------
AROUSAL_THRESHOLD = 0.5    # Low (<=0.5) vs High (>0.5)

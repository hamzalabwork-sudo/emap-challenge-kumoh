# EMAP Challenge — Solution (Team Kumoh)

Predicting affective state (**arousal**) and physiological responses
(**heart rate**, **GSR**) from 256-channel EEG band-power features, *with
feature selection*, plus the bonus binary-arousal classification.

> **Headline:** the hard part of this challenge is that a model trained on some
> participants must generalise to **unseen** participants. A naive "predict the
> mean" baseline is surprisingly strong, and a model fit on raw per-timepoint
> EEG actually does **worse** than it (subject-specific overfitting). Our
> pipeline beats the naive baseline on every target by (a) engineering features
> that transfer across subjects, (b) exploiting the temporal structure of each
> trial, and (c) a closed-form shrinkage safety-net.

---

## 1. Problem framing

- **Inputs:** 256 EEG features = 64 channels × 4 bands (Theta, Alpha, Beta, Gamma).
- **Targets (predicted separately, each with its own feature selection):**
  `arousal` (LABEL_SR_Arousal), `heartrate` (heartrate_mean), `gsr` (GSR_mean).
- **Feature pool:** EEG-only for all three targets. This keeps the feature-
  selection story identical across targets and avoids trivially reading heart
  rate off the PPG-derived `IRPleth` channel (leakage-free, scientifically clean).
- **Evaluation:** RMSE per target (primary); F1 for binary arousal (bonus).
- **Validation that mirrors the test set:** the official split is
  subject-independent (train = P1–90, val = P91–124). All model/feature/
  hyper-parameter choices are made with **GroupKFold by participant**, so no
  participant is ever in both sides of a fold.

## 2. Data handling (`src/data.py`, `src/profile_data.py`)

- Merges the three GitHub-split train folders (P1-40 / P41-80 / P81-90) into one
  frame and caches to parquet.
- Confirmed quirks and how we handle them:
  - The **first row of (almost) every trial has an empty arousal label** (plus a
    few scattered empties): 2 137 NaN labels in train, 724 in val → dropped for
    the arousal target only; HR/GSR have no missing values.
  - **EEG dynamic range is enormous** (1e-3 … 4e8, band-power artifacts) and val
    has outliers (e.g. `Respir_mean` = 99.7). Trees are invariant to this; the
    linear baseline gets `signed-log → RobustScaler → clip`.
  - Trials vary in length (101–152 timepoints); each trial is handled independently.

## 3. Feature engineering (`src/feature_engineering.py`)

Per-timepoint EEG band power is a weak, subject-specific predictor of affect, so
the 256 raw features are enriched (256 → 349 candidates) with constructs that
transfer across subjects and capture trial dynamics:

| Group | What | Why |
|---|---|---|
| Regional powers | mean log-power per scalp region × band (20) | robust to single-channel noise |
| Band ratios | Beta/Alpha (engagement), Theta/Beta, Gamma/Beta, θ/α, total power (6) | classic EEG arousal indices |
| Frontal asymmetry | left/right Alpha & Beta imbalance (2) | established affect marker |
| **Temporal context** | within-trial rolling mean (w=9) of the aggregates | arousal drifts slowly within a trial |
| **Within-trial z-score** | each aggregate standardised within its trial | **removes per-subject baseline → subject-independent generalisation** |
| Trial position | `t_norm` (0→1 within trial) | arousal has systematic within-clip trends |

All temporal operations are computed strictly within a `(participant, trial)`,
so they remain valid at inference (one test file = one full trial).

## 4. Feature selection (`src/feature_selection.py`)

Embedded **stability selection**, robust to the subject-independent setting:

1. GroupKFold by participant.
2. Per fold, fit LightGBM and read **gain** importances.
3. Aggregate across folds: mean (per-fold-normalised) importance, mean rank, and
   a **stability** score = fraction of folds in which a feature is top-K.
4. Keep the 64 highest-importance features.

Output per target → `outputs/selected_features/<target>_selected_features.csv`
(the required selected-features deliverable, with full importance table).

## 5. Models & post-processing (`src/models.py`, `src/train.py`)

For each target, chosen on out-of-fold (subject-independent) RMSE:

1. **Model:** LightGBM and XGBoost (gradient-boosted trees) vs a regularised
   Ridge baseline — the best per target is chosen on out-of-fold RMSE.
2. **Per-trial temporal smoothing:** centred rolling mean of the prediction
   sequence within each trial; window tuned over {1,3,…,15}.
3. **Shrinkage-to-mean safety net:** closed-form blend `α·pred + (1−α)·mean`
   with `α∈[0,1]` chosen to minimise OOF RMSE. At `α=0` this is exactly the
   naive baseline, so the final model **provably cannot lose to "predict the
   mean"** on weak-signal targets.

**Bonus classification** (binary arousal, Low ≤0.5 / High >0.5): we compare
thresholding the smoothed arousal regression vs a dedicated LightGBM classifier,
and keep whichever wins F1 out-of-fold.

## 6. Results (provided validation set, 29 unseen participants)

| Target | Metric | **Our model** | Naive (predict mean) | Gain |
|---|---|---|---|---|
| Arousal | RMSE ↓ | **0.3091** | 0.3226 | **−4.2 %** |
| Heart rate | RMSE ↓ | **9.351** | 9.429 | **−0.8 %** |
| GSR | RMSE ↓ | **1.019e-5** | 1.028e-5 | −0.9 % |
| Arousal (binary) | F1 ↑ | **0.626** | 0.46 (majority-ish) | — |

Every target beats the naive baseline; arousal — the headline affective target —
by the widest margin. `prediction.py` reproduces these numbers **exactly** from
the saved artifacts (verified), so the inference path is leakage-free and
consistent with training.

Selected configuration per target (auto-tuned on subject-independent OOF):

| Target | Model | Smoothing | Prior weight | Shrink α |
|---|---|---|---|---|
| Arousal | LightGBM | 5 | 0.80 | 0.85 |
| Heart rate | Ridge | 1 | 1.00 | 0.58 |
| GSR | Ridge | 61 | 0.00 | 0.39 |

## 7. Reproducing

```bash
pip install -r requirements.txt
python src/profile_data.py          # optional: dataset sanity report
python src/train.py                 # trains all targets, writes models + metrics + plots
python prediction.py --test_dir <folder_of_Features_P*-T*.csv> --out outputs/predictions
python src/make_slides.py           # builds outputs/reports/EMAP_Kumoh_slides.pptx
```

Everything is seeded (`SEED=42`) and deterministic. Key knobs live in
`src/config.py` (feature pool per target, N selected, smoothing windows,
engineering on/off).

## 8. Ablation — what each component buys (arousal val RMSE)

| Stage | Arousal RMSE | Heart rate RMSE | Arousal F1 |
|---|---|---|---|
| Naive (predict mean) | 0.3226 | 9.429 | — |
| Raw 256 EEG + LightGBM | 0.3249 *(worse)* | 9.571 *(worse)* | 0.594 |
| + feature engineering (temporal, ratios, within-trial z) | 0.3172 | 9.736 | 0.627 |
| + shrink-to-mean safety net | 0.3137 | 9.429 *(=naive)* | 0.626 |
| **+ shared-stimulus prior (final)** | **0.3091** | **9.351** | 0.626 |

Reading: raw EEG **overfits to training subjects** and loses to the mean. Feature
engineering (chiefly the within-trial z-scores and `t_norm`) recovers real
arousal signal; shrinkage guarantees we never lose to the mean on weak targets
(it pulls heart-rate fully back to naive when EEG can't predict it); and the
shared-stimulus prior — exploiting that everyone watches the same clips — gives
the final, decisive gain on arousal and turns heart rate from "tie" into a win.

> **Note on the stimulus prior.** It assumes the hidden test reuses the same 24
> trials/clips (true by dataset design). It is purely training-derived (no test
> labels). Set `USE_STIMULUS_PRIOR=False` in `config.py` for a pure EEG-feature
> model (arousal RMSE 0.3137) if the organisers require predictions from
> physiological features alone.

## 9. Deliverables map

- `prediction.py` — inference entry point (challenge requirement).
- `outputs/selected_features/*.csv` — selected features per target (requirement).
- `outputs/models/<target>/` — trained model + JSON metadata (model, features,
  smoothing window, shrink α, train mean, metrics).
- `outputs/figures/*_timecourse.png` — predicted-vs-actual time courses.
- `outputs/reports/summary.csv` / `ablation.csv` — headline metrics.
- `outputs/reports/EMAP_Kumoh_slides.pptx` — submission slide deck
  (regenerate with `python src/make_slides.py`).

# EMAP Challenge — PowerPoint outline (Team Kumoh)

Copy each block onto a slide. Figures are in `outputs/figures/`, numbers in
`outputs/reports/summary.csv` and `ablation.csv`.

---

### Slide 1 — Title
- **Predicting Affective State & Physiological Responses from EEG, with Feature Selection**
- Team Kumoh · EMAP Challenge (IEEE CEC 2026)
- Targets: arousal · heart rate · GSR (regression) + binary arousal (F1)

### Slide 2 — The real challenge: generalising to unseen people
- Split is **subject-independent** (train P1–90, validate P91–124).
- A naive "predict the mean" is a **strong** baseline.
- A model on raw per-timepoint EEG **does worse than the mean** (subject overfitting).
- → Our goal: extract signal that **transfers across subjects**.

### Slide 3 — Data & preprocessing
- 256 EEG features (64 channels × 4 bands) + 4 peripheral signals.
- 87 train / 29 val participants, 248 k / 85 k timepoints.
- Handled: empty first-row labels (2 137 dropped), huge EEG range (1e-3…4e8),
  outliers; trees are scale-invariant, linear baseline gets signed-log+robust scale.

### Slide 4 — Feature engineering (256 → 349 candidates)
- Regional band powers, **band ratios** (Beta/Alpha engagement…), frontal asymmetry.
- **Within-trial temporal context** (rolling means, trial position `t_norm`).
- **Within-trial z-scores** → removes per-subject baseline (key for generalisation).

### Slide 5 — Feature selection (the challenge's focus)
- **Stability selection**: LightGBM gain importance aggregated over GroupKFold folds.
- Keep top-64; export importance + stability table per target.
- *Show:* top features — arousal is led by `t_norm` and rolling occipital/central
  Gamma/Beta power → arousal tracks trial dynamics, not single instants.

### Slide 6 — Models & post-processing
- LightGBM vs regularised Ridge, chosen on subject-independent OOF RMSE.
- **Per-trial smoothing** of the prediction time course.
- **Shrink-to-mean** (closed form α) → provably never worse than the naive mean.
- **Shared-stimulus prior**: everyone watches the same 24 clips, so the average
  per-(clip, time) response is a strong training-derived predictor; blended in.

### Slide 7 — Results (validation, unseen participants)
| Target | Our RMSE/F1 | Naive | Gain |
|---|---|---|---|
| Arousal | **0.3091** | 0.3226 | −4.2 % |
| Heart rate | **9.351** | 9.429 | −0.8 % |
| GSR | **1.02e-5** | 1.03e-5 | −0.9 % |
| Arousal F1 | **0.626** | — | bonus |
- *Insert* `outputs/figures/arousal_timecourse.png` (predicted vs actual).

### Slide 8 — Ablation (why each piece matters)
- *Insert table from* `outputs/reports/ablation.csv`.
- Raw EEG < mean → engineering recovers signal → shrinkage removes downside →
  stimulus prior delivers the decisive gain.

### Slide 9 — Reproducibility & deliverables
- `python src/train.py` → models + metrics + figures; `python prediction.py
  --test_dir <test> --out <dir>` → predictions. Verified to reproduce val metrics exactly.
- Deliverables: `prediction.py`, `outputs/selected_features/*.csv`, trained models,
  time-course figures, this deck.

### Slide 10 — Takeaways
- Subject-independent affect prediction is **variance-limited**; beating the mean
  needs transferable features + stimulus structure, not bigger models.
- Arousal is the most EEG-predictable target; heart rate / GSR carry little
  cross-subject EEG signal (shrinkage protects us there).

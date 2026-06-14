# EMAP Challenge | Team Kumoh

Open-source submission for the **EMAP Dataset Challenge** (IEEE CEC 2026):
predicting affective state (**arousal**) and physiological responses (**heart
rate**, **GSR**) from 256-channel EEG band-power features *with feature
selection*, plus the bonus **binary-arousal** classification.

## Headline results (validation set. 29 unseen participants)

| Target | Metric | **Ours** | Naive (predict mean) | Gain |
|---|---|---|---|---|
| Arousal | RMSE ↓ | **0.3091** | 0.3226 | **−4.2 %** |
| Heart rate | RMSE ↓ | **9.351** | 9.429 | **−0.8 %** |
| GSR | RMSE ↓ | **1.02e-5** | 1.03e-5 | −0.9 % |
| Arousal (binary) | F1 ↑ | **0.626** | — | bonus |

We beat the naive baseline on every target. The key idea: subject-independent
prediction is variance-limited, so we focus on features that **transfer across
people** (within-trial normalisation, temporal context) plus a **shared-stimulus
prior** (everyone watches the same 24 clips). Full methodology in
**[SOLUTION.md](SOLUTION.md)**.

## Repository layout

```
src/                      pipeline (data, features, selection, models, training, slides)
prediction.py             inference entry point (challenge deliverable)
outputs/models/           trained models + metadata per target
outputs/selected_features/ selected-feature CSVs per target (deliverable)
outputs/figures/          predicted-vs-actual time-course plots
outputs/reports/          metrics, ablation, and the submission slide deck (.pptx)
requirements.txt
SOLUTION.md               full write-up + ablation
```

## Quick start

```bash
pip install -r requirements.txt

# 1) get the data (NOT bundled here — see "Dataset" below) and place it as:
#    ./train/Features_P###-T##.csv   and   ./val/Features_P###-T##.csv

python src/train.py            # train all targets -> models, metrics, figures
python prediction.py --test_dir <folder_of_Features_P*-T*.csv> --out outputs/predictions
python src/make_slides.py      # rebuild outputs/reports/EMAP_Kumoh_slides.pptx
```

Everything is seeded (`SEED=42`) and deterministic; `prediction.py` reproduces
the reported validation metrics exactly. The included trained models let you run
`prediction.py` without retraining.

## Dataset

The EMAP dataset is **not redistributed** in this repository. Obtain it from the
official challenge:

- Challenge site / data request form: https://emapchallenge.github.io/
- Organisers' data repository: https://github.com/harisushehu/EMAP-dataset-challenge

Merge the three training sub-folders (`P1-40`, `P41-80`, `P81-90`) into a single
`train/` directory, and place the validation files in `val/`.

## License

Code released under the [MIT License](LICENSE). The EMAP dataset is the property
of its authors and governed by their terms.

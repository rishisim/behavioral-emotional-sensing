# Behavioral Emotional Sensing

## Project Overview
Research project exploring whether passive smartphone sensor data can predict emotional and psychological states (stress, mood, arousal, disturbance) using machine learning.

## Datasets

### K-EmoPhone (`Full K-EmoPhone Data/`)
- Korean study, 77 participants, smartphone + smartwatch sensors
- **Sensor/**: Raw CSVs per participant (P01–P77+) — accelerometer, ambient light, app usage, calls, GPS, HR, EDA, etc.
- **SubjData/**: Participant metadata and self-reported emotion labels (valence, arousal, stress, disturbance)
- **SupplementalCodes/**: ML pipeline (RF, XGBoost, sequence models, pretrained fine-tuning), LOSO cross-validation
- Phone-only models: ~55-60% balanced accuracy on binary classification (modestly above 50% baseline)

### StudentLife (`studentlife/dataset/`)
- Dartmouth study tracking college students via phone sensing + EMA
- **sensing/**: Activity, audio, bluetooth, conversation, GPS, phone lock/charge, WiFi
- **EMA/**: Self-report survey responses
- Also: app usage, call logs, SMS, calendar, dining, education data

## Pipeline (`pipeline/`)
Combined ML pipeline merging K-EmoPhone + StudentLife for cross-dataset emotion prediction.

- **config.py** — Central configuration (paths, windows, thresholds, model params)
- **studentlife_labels.py** — EMA label extraction (stress from Stress EMA, valence/arousal from PAM)
- **studentlife_extract.py** — Feature extraction from StudentLife sensors (525 features per sample)
- **harmonize.py** — Merges datasets: 'shared' (98 features) or 'extended' (3020 features)
- **evaluate.py** — 3-strategy evaluation: LOSO, cross-dataset, temporal split
- **baselines.py** — LightGBM (Optuna-tuned), XGBoost, CatBoost, RF, LogReg
- **multitask_model.py** — GRU/Transformer with multi-task classification heads
- **pretrain_combined.py** — Self-supervised pretraining + fine-tuning
- **run_all.py** — Master script (`python -m pipeline.run_all --quick`)

Run with: `Full K-EmoPhone Data/SupplementalCodes/venv/bin/python3.10 -m pipeline.run_all`

## Tech Stack
- Python 3.10 (K-EmoPhone venv)
- Libraries: scikit-learn, XGBoost, CatBoost, LightGBM, Optuna, PyTorch, pandas, numpy
- Environment managed via `environment.yml` and `venv` in SupplementalCodes

## Session Log
<!-- Append a brief summary after each work session -->
- **2026-04-10**: Initial setup. Created AGENTS.md. Project contains two datasets (K-EmoPhone, StudentLife) for emotion prediction from phone sensors. Awaiting direction on next steps.
- **2026-04-10**: Built complete pipeline (Phase 1-5). Created config.py, studentlife_labels.py (stress/valence/arousal from EMA), studentlife_extract.py (525 features, 48 participants), harmonize.py (shared: 98 features, extended: 3020), evaluate.py (LOSO/cross-dataset/temporal), baselines.py (LogReg/RF/XGBoost/CatBoost/LightGBM), multitask_model.py (GRU/Transformer), pretrain_combined.py (self-supervised + fine-tune), run_all.py. Initial results: ~62-64% balanced accuracy on stress (10-fold), cross-dataset K→S ~59%.
- **2026-04-14**: Q&A session clarifying pipeline architecture. Confirmed that raw sensor data (separate CSV files per sensor per participant) required an aggregation/extraction step (studentlife_extract.py for StudentLife, analysis.py for K-EmoPhone) to produce per-sample feature vectors before ML training.
- **2026-04-14**: Initialized a root git repository, added a publishable `.gitignore` and `README.md`, and committed the pipeline plus processed StudentLife extraction outputs while excluding the raw StudentLife and K-EmoPhone datasets.

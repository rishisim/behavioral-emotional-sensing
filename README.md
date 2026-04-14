# Behavioral Emotional Sensing

Research project exploring whether passive smartphone sensor data can predict emotional and psychological states such as stress, mood, arousal, and disturbance.

## Included in this repository

- The cross-dataset machine learning pipeline in `pipeline/`
- The processed StudentLife feature matrices in `pipeline_output/`
- Minimal project notes in `AGENTS.md` and `CLAUDE.md`

## Excluded from this repository

- Raw StudentLife sensor data in `studentlife/`
- Raw and intermediate K-EmoPhone data in `Full K-EmoPhone Data/`
- Local cache and training artifacts such as `catboost_info/`

These folders are excluded because they are large, contain raw source data, or are not practical for a standard GitHub repository.

## Processed StudentLife outputs

The following extraction outputs are included:

- `pipeline_output/studentlife_stress.pkl`
- `pipeline_output/studentlife_valence.pkl`
- `pipeline_output/studentlife_arousal.pkl`

They were produced by `pipeline/studentlife_extract.py` from the raw StudentLife sensing and EMA files.

## Running the pipeline

From the project root:

```bash
Full\ K-EmoPhone\ Data/SupplementalCodes/venv/bin/python3.10 -m pipeline.run_all --quick
```

## Notes on K-EmoPhone

K-EmoPhone requires its own raw-to-feature preprocessing through the original supplemental code. Those artifacts are intentionally not committed here because the dataset footprint is too large for a normal GitHub repository.

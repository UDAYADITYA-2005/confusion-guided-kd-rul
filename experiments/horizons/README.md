# Kaggle run guide • Multi-horizon bearing warnings

## Start a single private run

1. Download HORIZONS_GPU.ipynb. In Kaggle, create a notebook and use File → Import Notebook to upload it. Use a fresh session.
2. Select a GPU accelerator such as T4 and enable Internet. A single GPU is sufficient. If Kaggle blocks GPU or Internet, check account verification and remaining GPU quota.
3. Leave RESUME set to None. Save Version → Save & Run All. No weights, API keys, prior ZIPs or local datasets are needed.
4. The notebook verifies embedded files and runs short synthetic checks. It mounts both Kaggle datasets and checks folder coverage, then verifies each rig’s recordings before training on it. If automatic mounting fails, use Add Input for both exact mirrors and restart. Never bypass fingerprint checks.
   - [XJTU-SY on Kaggle](https://www.kaggle.com/datasets/mohitshrama/xjtu-sy-bearing-dataset-22)
   - [PRONOSTIA on Kaggle](https://www.kaggle.com/datasets/alanhabrony/ieee-phm-2012-data-challenge)
5. Allow all 30 fold and seed groups to finish. Each fits three models for 15 epochs. Download **horizons-evidence.zip** from Output and retain the final printed SHA-256. The separate warning-comparison.png is optional.

## Recover an interruption

If partial output survived, attach the prior output through Add Input. In a fresh session set RESUME to the full mounted path of horizons-results containing manifest.json. Select the same GPU model and software environment. The notebook rechecks inputs and completed group files, then repeats incomplete groups. If partial output was lost, restart cleanly.

## Read the results

The summary reports timely, early, missed and absent percentages. Absent is a subset of missed. A lead of −1 in decisions.csv means no confirmation. The same_threshold policy adds one minute of confirmation to the instant policy. The persistent policy selects its own validation threshold. Historical is the old 10-minute CNN rule.

Inspect decision.json and primary rows of effects.csv first. Positive timely changes and negative missed or early changes favor the proposed method. Means include cost scenarios, horizon Brier scores for event models, and capped RMSE in minutes. Only two validation bearings choose each threshold, so examine condition.csv and seed.csv for instability. Archive contains raw validation and held-out forecasts, decisions, checkpoint histories, splits, input hashes, versions and source. It excludes weights and raw recordings.

## Rebuild

From the repository root run `python experiments/horizons/build.py` to check the lock and regenerate the notebook. Use `PYTHONPATH=src python -m unittest discover -s tests -p test_horizons.py` for focused tests. The [protocol](PROTOCOL.md) defines the primary comparison. Cite the underlying XJTU-SY and PRONOSTIA datasets in the thesis.

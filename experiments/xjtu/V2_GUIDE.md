# XJTU-SY v2 • Kaggle run guide

## Why rerun?

The first Kaggle run reduced the large late error rate from 95.88% to 94.18%. The reduction came entirely from condition 2. In both other conditions, all 275 near-failure forecasts per condition exceeded truth by more than **20 minutes**. This cannot be explained by forecasts narrowly missing the ten-minute tolerance.

The following numbers come from the original run's verified lengths and saved predictions. Medians refer to actual remaining minutes across eligible 30-minute windows. Long runs contribute more training windows. Evaluation gives bearings equal weight.

| Held out | Train median | Test median | Train above cap | Test above cap | Train near failure |
|:--|--:|--:|--:|--:|--:|
| 1 | 909.5 | 53 | 88.16% | 0.21% | 1.18% |
| 2 | 1,005 | 188 | 88.11% | 62.21% | 1.28% |
| 3 | 101 | 1,005 | 40.67% | 91.16% | 6.99% |

In folds 1 and 2 the cap merges 2,509 distinct training labels into 131. Eight training bearings provide just 88 terminal windows per fold. Validation has only 22 terminal windows. Weighting changes their contribution without creating independent information. Actual vibration shift needs the raw records and will be measured during this run.

## Run once

1. Import XJTU_V2_GPU.ipynb into a fresh private Kaggle notebook. Select a GPU such as the T4, turn Internet on and keep RESUME = None. The notebook contains the model source.
2. Choose Save Version → Save & Run All. The notebook automatically requests mohitshrama/xjtu-sy-bearing-dataset-22. If KaggleHub cannot mount it, use Add Input to attach that same Kaggle dataset. Stop on a fingerprint mismatch.
3. Check the log for 15 folders, accelerator check, verified files and Training 1 501 through Training 3 505. The synthetic check is discarded. One GPU is used. Completion requires all 15 pairs. Do not run a duplicate interactive session.
4. Download xjtu-v2-evidence.zip from Output. Keep the original v1 archive separately. To resume, attach a saved partial v2 output and set RESUME to the directory containing its manifest.json. Use the same software, GPU model and notebook. Each completed pair can be restored. No v1 files are needed.
5. Read effects.csv for paired comparisons, shift.csv for label and feature diagnostics, conditions.csv and per_bearing.csv for consistency. Predictions are in minutes. Training logs for factorial models list late percentage, capped RMSE, near RMSE, early percentage and raw RMSE in that order. Grid controls log validation RMSE. A lower average can hide failure in one condition. The screen is exploratory.

# XJTU-SY v1 • frozen external transfer protocol

This is a prospective internal lock before fitting on XJTU-SY. No public registration is implied. Archive the digest before running. A raw file was inspected for format. Do not revise based on test performance. Report deviations separately with a new version. Do not pool results with engine cycles.

## Population and split

Use all 15 run-to-failure bearings from [Wang et al.](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) ([IEEE Transactions on Reliability](https://doi.org/10.1109/TR.2018.2882682)). Hold out each of the three operating conditions in turn. In each remaining condition bearing 3 is validation and the other four train. Each fold has 8 train, 2 validation and 5 test bearings. Every bearing is tested once per seed. Fix seeds 501 through 505 inclusive. No model, preprocessing or tuning state crosses folds. This tests retraining across operating conditions on a different asset type. It cannot establish aircraft safety.

Require complete numeric files 1 through N in each BearingC_B directory. Expected lengths by condition in bearing order are (123,161,158,122,52), (491,161,533,42,339), (2538,2496,371,1515,114). One 32768-by-2 vibration record per minute. Extract mean, population SD, RMS, absolute peak, peak-to-peak, standardized third and fourth central moments per axis. Floor SD at 1e-12 for moments. Standardize by pooled training records only, flooring SD at 1e-8. Use every 30-record trailing window, stride one, predicting minutes to final record N−t capped at 130. No ID, condition, timestamp or lifetime input. The 10-minute thresholds preserve the earlier numerical task as a stress test. They are not a validated maintenance interval.

## Models and selection

Use the accompanying config.json and original 5765-parameter max-pool CNN. Reset weights and batch shuffle for every fit. Use FP32 Adam, 15 epochs, cosine schedule, batch 256 and clip norm 1. Earliest minimum validation capped RMSE with equal bearing weights wins, including grid selection, ties by listed order. Predictions clipped to [0,130] for evaluation. No test-driven stopping, trial removal or seed replacement.

With normalized prediction error e = prediction − label, risk = mean(e² + 0.3 positive(e)²). Primary candidate is risk plus the mean over ALL windows of the squared positive dropout-free head error multiplied by I(true minutes ≤ 10). Primary comparator is risk. Also fit these secondary controls.

- MSE, global asymmetric coefficient grid 0.3, 1, 2 and pinball quantile grid 0.2, 0.35, 0.5. Reuse the risk fit. Tuning favors these alternatives over the fixed candidate in search budget.
- Smooth weighted MSE with weight 1 + 2(1 − normalized label). Risk plus a two-sided terminal clean penalty. Risk plus a one-sided terminal penalty using the original dropout prediction. Risk plus the global clean positive squared penalty.
- Subtract 0, 2, 5 or 10 minutes from clipped risk forecasts and clip again. Select the offset by minimum validation large near-failure overestimate rate then validation RMSE.
- Bidirectional LSTM with 8 hidden units per direction under risk. Bounded KD (blend-flat) and revised near-failure KD (terminal) use the original repository equations and a shared three-member negative-correlation BiLSTM ensemble per fold and seed. Train teachers for 18 epochs with the configured AdamW and earliest minimum pooled validation RMSE. Report the ensemble too.

## Decision and reporting

Primary endpoint is the percentage of windows with predicted minus true minutes strictly greater than 10 among endpoints with actual 0–10 minutes inclusive. Average per bearing then seed. Guardrail is overall capped RMSE, square root after averaging within-bearing MSE across bearings, then average seeds. Also report terminal RMSE, overall underestimates greater than ten and raw-label RMSE. Preserve all predictions.

Candidate minus risk is the sole primary contrast. Require both upper endpoints of paired two-sided percentile 95% intervals to be at most −1 percentage point for the primary rate and at most +1 minute for overall capped RMSE. These are proposed screening margins chosen before analysis, not operational limits. Otherwise report inconclusive or unfavorable. All alternative comparisons are exploratory, including tuned controls. No superiority claim against the full field from a primary pass.

Draw 10000 paired bootstrap samples with NumPy default_rng(506), resampling whole bearings within each fixed condition and five shared seed IDs with replacement. Keep all windows together. Report per-condition and per-seed results. Intervals condition on fitted models and these three operating conditions. Fifteen bearings, overlapping training pools and rare events limit precision. Seeds are not independent assets. Report failed runs and fix infrastructure without changing the design. Synthetic checks are excluded.

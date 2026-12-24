# Multi-horizon bearing warnings • internal freeze v1

This prospective lock covers a new comparison on two previously inspected benchmarks. Both are development evidence. The old PRONOSTIA decision stands. A claim of external validation requires another untouched cohort. Freeze the source digest before training. Keep all outcomes and document deviations separately.

## Population and controls

Use the existing verified Kaggle mirrors, full trajectories only, their final recordings as failure, 30-minute histories, 14 features and initial 20-minute relative transformation. Fit normalization on training units only. XJTU-SY uses 15 bearings at one-minute cadence and seeds 501–505. PRONOSTIA uses 17 bearings at ten-second cadence and seeds 601–605. Leave each of three conditions out once per rig. In the other two conditions reserve suffix 3 on XJTU-SY or 2 on PRONOSTIA for validation. Include short runs. Refit separately for each seed, fold and rig.

Train three arms with identical initial CNN weights, shuffles and optimizer schedule. Use the existing capped relative and balanced CNN as control (XJTU-SY relative_balance, PRONOSTIA candidate). Retain the 130-minute cap, 20% total terminal regression weight and one-sided auxiliary term. Use the archived config, Adam, batch 256, 15 epochs, gradient clipping at 1 and cosine decay. Select earliest minimum equal-bearing capped validation RMSE for every arm to isolate the training change. This favors regression and may limit event performance.

* cnn uses the existing regression objective.
* multi adds a linear head on the shared representation. Its first logit plus successive positive softplus increments orders cumulative risks at 5, 10, 20 and 30 minutes. Add 0.5 times mean unweighted binary cross entropy for raw remaining time at or below each horizon.
* consistent adds 1.0 times mean squared decrease in cumulative risk from one minute earlier, across horizons and valid same-bearing pairs. Gradients reach both time points. This soft penalty permits corrections and gives no guarantee of monotone forecasts.

## Decisions

Use predicted RUL at or below threshold for cnn and 20-minute risk at or above threshold for both event models. Compare immediate triggering with a full elapsed minute of uninterrupted positives (2 or 7 ticks inclusive). Timestamp the first confirmed alert. Reset at each bearing and any negative. Never backdate. A first alert 5–20 minutes before failure inclusive is timely. Above 20 is early. Below 5 or absent misses the deadline. Use raw lead time.

For each model, fold, seed and persistence rule choose among 101 equally spaced thresholds spanning [0,130] minutes or [0,1] risk. Maximize timely count on the two validation bearings, then minimize misses, then minimize summed excess minutes above 20, then take the least sensitive threshold. Evaluate the held-out fold only after selection. Also replay the historical CNN threshold of 10 without persistence, and apply persistence at each instant policy's unchanged threshold to isolate confirmation delay. No test tuning.

## Analysis

Primary contrast is consistent with persistence versus cnn with persistence, both validation selected. Count one decision per bearing per seed. Report paired percentage point differences, averaged equally over bearings and seeds per rig. Require a lower 95% endpoint above zero for timely improvement and upper endpoints at most +5 points for each of missed and premature changes, on both rigs. These are proposed research margins, not field requirements. No pooling or alternative primary if this fails.

Use 10,000 paired percentile bootstrap draws per rig (701 XJTU-SY, 702 PRONOSTIA), resampling whole bearings within each fixed condition and jointly resampling seed IDs. These descriptive intervals condition on the fits, validation choices and overlapping folds. Secondary results include single-trigger comparisons, consistency and persistence ablations, capped RMSE, Brier scores by horizon and illustrative cost at missed penalties 1, 2, 5, 10, 20, 50 plus one unit per hour of excess early lead. Report never-alert and first-eligible reference costs. All are exploratory. No financial or safety claim follows from these complete failure records.

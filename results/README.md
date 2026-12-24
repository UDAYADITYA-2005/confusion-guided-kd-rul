# Bearing study results

These tables summarize completed Kaggle GPU runs. The units of analysis are 15 XJTU-SY bearings and 17 PRONOSTIA bearings. Each bearing was tested under five training seeds. All primary comparisons are paired within a rig. No bearing appears in both training and testing in the same fold.

## Which model improved?

The [initial XJTU-SY comparison](baselines/means.csv) tested distillation and supervision on the same windows. Bounded distillation (`blend-flat`) reached 69.39 minutes of near-failure RMSE. A supervised CNN with a one-sided penalty (`candidate` in that first study) reached 64.49 minutes. That CNN became `original` in the subsequent comparisons.

The [XJTU-SY follow-up](../experiments/xjtu/V2.md) crossed three choices. Uncapped log-life models produced extreme errors. The capped combination of relative features and stage weighting (`relative_balance`) was selected **after** inspecting the results. The regression files here label that combination `candidate` on both rigs. These files cover the comparable capped controls. The XJTU-SY v2 notebook reports the full factorial study.

| Candidate minus original | XJTU-SY | PRONOSTIA |
|---|---:|---:|
| Near-failure RMSE (min) | −28.05 [−44.12, −16.82] | −30.39 [−42.27, −19.43] |
| Overall capped RMSE (min) | −6.43 [−13.77, +1.20] | −2.59 [−9.95, +4.82] |
| Large near-failure overestimates (percentage points) | −37.58 [−52.48, −23.27] | −9.08 [−20.71, −0.50] |
| Large underestimates (percentage points) | +0.71 [−11.19, +1.41] | +12.30 [+5.34, +20.14] |

The [PRONOSTIA protocol](../experiments/pronostia/PROTOCOL.md) required the upper bounds for large overestimates and capped RMSE to be at most −1 percentage point and +1 minute respectively. Both limits were exceeded. The contribution of the extra penalty remains uncertain. The matched model without it achieved a lower overall capped RMSE (57.77 vs 59.44 minutes).

Each RMSE takes the square root after averaging bearing MSE within a seed, then averages across seeds. Intervals use 10,000 paired bootstrap draws of bearings within fixed conditions and shared seed IDs. They describe uncertainty conditional on fitted models. Few bearings, overlapping training folds and model selection limit generalization.

| Regression data | Means | Paired changes | First alert leads |
|---|---|---|---|
| XJTU-SY | [CSV](regression/XJTU_means.csv) | [CSV](regression/XJTU_effects.csv) | [CSV](regression/XJTU_lead_minutes.csv) |
| PRONOSTIA | [CSV](regression/PRONOSTIA_means.csv) | [CSV](regression/PRONOSTIA_effects.csv) | [CSV](regression/PRONOSTIA_lead_minutes.csv) |

The first column of the means tables identifies the training method. Terminal metrics use the final 0–10 minutes. `late_pp` and `severe_pp` count terminal overestimates above 10 and 50 minutes. `early_pp` counts underestimates above 10 minutes across all capped targets. `rmse` uses a 130-minute cap, while `raw_rmse` compares forecasts to uncapped lifetimes. The lead tables record minutes left on the first prediction at or below 10 minutes, with −1 for no alert. `miss_pp` includes any lead below 5 minutes and `premature_pp` counts leads above 20. Rates are percentages and changes are percentage points.

## Did warning timing improve?

The [warning study](../experiments/horizons/PROTOCOL.md) reused both rigs and selected thresholds on two validation bearings per fold. It compared the revised CNN with models estimating failure within 5, 10, 20 and 30 minutes. For the primary comparison, the alert signal had to persist for one minute. Counts below use the first confirmed alert.

| Rig and model | Timely | Missed | Premature |
|---|---:|---:|---:|
| XJTU-SY revised CNN | 10 | 40 | 25 |
| XJTU-SY multi-horizon with consistency | 6 | 38 | 31 |
| PRONOSTIA revised CNN | 0 | 52 | 33 |
| PRONOSTIA multi-horizon with consistency | 0 | 34 | 51 |

On PRONOSTIA the 18 fewer misses coincided with 18 more premature interventions. The [policy means](warnings/means.csv) and [paired changes](warnings/effects.csv) cover all ablations. The illustrative costs use hours of excess early lead and a fixed penalty per miss. These are research scenarios.

## Reproduce the tables

Run `python results/plot.py` to rebuild the README figure from the published CSVs. For a full replay, place the four notebook output archives together and run the following from the repository root in the local Python environment.

```bash
bash results/replay.sh ./evidence ./runs/replay
```

[Archive hashes](archives.sha256) identify the original runs. New runs can differ in software versions, timestamps and predictions. The audit scripts check exact historic results, including the original decisions and matching control predictions across studies. Treat a difference as a new run to investigate. Keep original results separate. The replay writes more detailed diagnostics under the new output directory.

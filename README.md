# PrognosNet

**Risk-aware deep learning for remaining useful life prediction**

PrognosNet combines *prognostics* with *neural networks*. It uses vibration measurements to estimate how many minutes a bearing has left and tests whether those estimates give maintenance teams enough time to act.

**A 5,765-parameter CNN reduced root mean squared error (RMSE) in the final ten minutes of bearing life by 43.5% on XJTU-SY and 33.0% on PRONOSTIA.** The improvement did not reliably translate into timely warnings. On PRONOSTIA, only 2 of 85 bearing–seed replays produced a first alert 5–20 minutes before failure.

![Final-ten-minute RMSE and first warning outcomes on XJTU-SY and PRONOSTIA](results/bearing-results.png)

## Results at a glance

| Dataset | Bearings | Final 10 min RMSE | Overall capped RMSE | Large overestimates near failure |
|---|---:|---:|---:|---:|
| XJTU-SY | 15 | 64.49 → **36.44 min** | 51.79 → 45.36 min | 94.18% → 56.61% |
| PRONOSTIA | 17 | 92.10 → **61.71 min** | 62.03 → 59.44 min | 99.36% → 90.28% |

Arrows compare the original near-failure supervised CNN with the same architecture using relative features and balanced training weights. A large overestimate means predicting more than ten extra minutes of life when ten or fewer remain. The chart uses a first alert at predicted life ≤10 minutes. Each bearing contributes five replays, one per training seed.

**The main limitation is timing.** On PRONOSTIA, even the revised model predicted far too much remaining life in 90.28% of near-failure forecasts. The model missed the study’s joint validation criterion. A follow-up tested four failure horizons, a temporal consistency penalty and a one-minute confirmation rule. Neither the revised CNN nor the full multi-horizon model produced a timely persistent warning on PRONOSTIA.

[Results, confidence intervals and ablations](results/README.md) · [Warning policy comparisons](results/warnings/means.csv) · [Validation protocol](experiments/pronostia/PROTOCOL.md)

## How the model works

The project began with confusion-guided knowledge distillation for remaining useful life (RUL). On XJTU-SY, the supervised baseline achieved lower near-failure RMSE than bounded distillation. The bearing study therefore focused on two changes to supervised learning.

1. **Normalize each bearing to its starting condition.** Extract seven vibration statistics on each of two axes. Center and scale using the first 20 minutes, apply an inverse hyperbolic sine transform, then standardize using training bearings only.
2. **Give the last ten minutes more weight.** Assign 20% of total training weight to those windows. Retain the original asymmetric error and additional near-failure overprediction penalty.

The [multi-scale CNN](src/rul/models.py) uses a trailing 30-minute history and a 130-minute RUL cap. Each study holds out one operating condition at a time and trains from scratch on the other conditions with separate validation bearings. XJTU-SY informed model selection. PRONOSTIA tested the recipe on a second rig with new fits. The subsequent warning study used both datasets again.

## Run on Kaggle

Import a notebook into a fresh Kaggle session, enable a GPU and Internet, then select **Save Version → Save & Run All**. Each notebook contains its source and loads the dataset through KaggleHub. The notebooks can run independently.

| Research question | Notebook | Details |
|---|---|---|
| How does supervision compare with distillation? | [XJTU-SY baselines](experiments/xjtu/XJTU_GPU.ipynb) | [Guide](experiments/xjtu/README.md) |
| Which feature and loss changes helped? | [XJTU-SY factorial study](experiments/xjtu/XJTU_V2_GPU.ipynb) | [Design](experiments/xjtu/V2.md) |
| Does the revised CNN work on a second rig? | [PRONOSTIA](experiments/pronostia/PRONOSTIA_GPU.ipynb) | [Guide](experiments/pronostia/README.md) |
| Do failure probabilities improve warning timing? | [Both rigs](experiments/horizons/HORIZONS_GPU.ipynb) | [Protocol](experiments/horizons/PROTOCOL.md) |

If automatic loading fails, use **Add Input** for [XJTU-SY](https://www.kaggle.com/datasets/mohitshrama/xjtu-sy-bearing-dataset-22) or [PRONOSTIA](https://www.kaggle.com/datasets/alanhabrony/ieee-phm-2012-data-challenge). Keep the evidence ZIP from each completed run for [verification](results/README.md#reproduce-the-tables). Raw recordings, training archives and model weights are excluded from this repository.

## Test locally

Use Python 3.12 on Linux. The tests use synthetic inputs and require no GPU or bearing data.

```bash
git clone https://github.com/UDAYADITYA-2005/confusion-guided-kd-rul.git PrognosNet
cd PrognosNet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m unittest discover -s tests -v
python results/plot.py
```

The bearing studies use `src/rul/` and `experiments/`. The top-level Python scripts belong to the original engine experiments. The reported bearing metrics come from the notebooks above.

## Data and scope

- [Wang et al., XJTU-SY bearing datasets](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) · [Associated paper](https://doi.org/10.1109/TR.2018.2882682)
- Nectoux et al., *PRONOSTIA: An experimental platform for bearings accelerated degradation tests*, IEEE PHM 2012 · [Data and fingerprint references](experiments/pronostia/PROTOCOL.md)

These are accelerated run-to-failure experiments on 32 bearings. The warning window is an illustrative research criterion. Field safety and maintenance savings remain unverified.

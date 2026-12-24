# Running the PRONOSTIA GPU validation

**Use PRONOSTIA_GPU.ipynb in a new private Kaggle notebook.** The notebook includes its Python source, frozen plan, configuration and file fingerprints. No XJTU-SY data or weights are required. Only metadata and example bursts were used in preparation. Keep PRONOSTIA results unseen until the design has been archived.

## Before training

1. Save the [protocol](PROTOCOL.md), [checksums](protocol.sha256) and notebook. This internal freeze is distinct from a public preregistration. For a timestamped thesis record, register before running. If you have already used this dataset for tuning, disclose that limitation.
2. In Kaggle choose New Notebook → File → Import Notebook. Import PRONOSTIA_GPU.ipynb. Enable a T4 or another CUDA GPU and Internet. Keep RESUME = None. One GPU is used.
3. Choose Save Version → Save & Run All. KaggleHub requests [alanhabrony/ieee-phm-2012-data-challenge](https://www.kaggle.com/datasets/alanhabrony/ieee-phm-2012-data-challenge). If automatic mounting fails, use Add Input to attach the same Kaggle dataset directly. No manual download or token is needed.
4. Look for 17 bearing folders and the synthetic accelerator check. The program verifies 24,889 acceleration files against the PM-06 digest list. Stop on mismatches and retain the error log. Avoid editing thresholds or bypassing checks.
5. Wait for Training 1 601 through Training 3 605. Each cell fits 11 configurations. Eight selected methods are reported. Download pronostia-evidence.zip from Output. A complete predictions.csv contains 109,230 forecast rows with one column per method. The 5,135 terminal rows per method are repeated predictions from 17 bearings.

## If interrupted

Re-run in the same working directory or attach a saved partial pronostia-results folder to a fresh session. Set RESUME to the path of the attached directory containing manifest.json. Use the same device type and software. Complete pairs are restored after checking the inputs. Unfinished pairs restart. A lost session with no saved output cannot be recovered.

## Interpreting the archive

Read summary.json and effects.csv. Negative changes favor the candidate. Check conditions.csv, seeds.csv and per_bearing.csv as well as the overall decision. If primary_pass is false, penalty_pass is null by design. A missed gate is an inconclusive or unfavorable outcome. Even a pass cannot establish maintenance safety. The ZIP includes source, hashes, predictions, trial histories and decisions. Model weights and raw signals are excluded.

For local verification with Python 3.12, PyTorch, pandas, NumPy and matplotlib run the following from the project root.

```bash
(cd experiments/pronostia && sha256sum -c protocol.sha256)
python experiments/pronostia/build.py
PYTHONPATH=src python -m unittest discover -s tests -p test_pronostia.py
```

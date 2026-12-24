# Running the independent bearing study on Kaggle

1. Save [the frozen protocol](PROTOCOL.md) and [its hashes](protocol.sha256) before running. This is an internal lock. For a public timestamp, register this version before looking at results.
2. Import [XJTU_GPU.ipynb](XJTU_GPU.ipynb) as a new Kaggle notebook. In a fresh session select a GPU such as a T4 and enable Internet. Leave RESUME set to None for the first run.
3. Choose **Run All**. The notebook uses KaggleHub to load [mohitshrama/xjtu-sy-bearing-dataset-22](https://www.kaggle.com/datasets/mohitshrama/xjtu-sy-bearing-dataset-22) automatically. No manual download, upload, repository clone or token entry is needed. If Kaggle restricts automatic mounting, use **Add Input → Datasets** to attach that same Kaggle dataset directly, then rerun. The notebook checks existing mounts first.
4. Save a version with outputs. The CUDA check first fits each objective on synthetic data, then discards those results. Extraction reads roughly 12 GB. Each of 15 condition and seed pairs fits a shared teacher ensemble and 15 student or baseline configurations, including tuning trials. The final table reports 14 methods after validation selection. A complete run has 43,905 test forecasts per method and 825 near-failure forecasts per method. These are repeated observations of just 15 physical bearings.
5. Download `/kaggle/working/xjtu-evidence.zip`. Keep the full archive even if the primary comparison fails. The saved source, predictions, file hashes, metrics, chosen trials, training durations and validation histories support later analysis. Model weights are not retained. Cite [Wang et al. (2020)](https://doi.org/10.1109/TR.2018.2882682).

## Dataset identity

The [published PM-04 input manifest](https://github.com/jobinvargheset/pm04-tsfm-prognosis/blob/47739910551f235c1091e42b1dd4b37c7b27242f/results/final/data_manifest.json) associates this Kaggle mirror with all 15 bearings and 9,216 files. The [authors’ release](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) describes the experiment. KaggleHub requests the current mirror and the embedded mirror.json pins the expected content. The loader checks numbered files, CSV headers, dimensions and finite samples. For each bearing it verifies the SHA-256 of the concatenated hexadecimal file hashes in numeric order against PM-04, using CRLF line endings for comparison. Resume checks use the exact raw bytes. If content differs, stop and check the mirror version before continuing. Do not silently replace the reference hashes.

## Recovery

Keep the working directory for same-session retries. To resume across sessions, save the partial xjtu-results folder before losing the session. Attach it as an additional Kaggle input and set RESUME in the first code cell to the absolute directory containing manifest.json. Use the original raw inputs, source, versions and GPU model. The code checks fingerprints and reuses completed pairs. An interrupted pair runs again from its seed. A lost session without saved outputs cannot be restored. Do not mix partial results from different versions.

## Interpretation

The primary comparison is candidate minus risk. The first number in each summary.json contrast is the estimate, followed by its lower and upper paired bootstrap bounds. Negative values favor the candidate. The late_pp metric reports percentage points, not relative percent reduction. early_pp is measured against capped labels, raw_rmse against uncapped life using the same capped prediction. The result is a cross-asset stress test with fixed minute thresholds. It does not measure avoided failures, real maintenance costs or in-service engine accuracy.

## Rebuild from the project root

```bash
(cd experiments/xjtu && sha256sum -c protocol.sha256)
python experiments/xjtu/build.py
PYTHONPATH=src python -m unittest discover -s tests
```

Use the project Python environment for the build and tests. The notebook includes only the necessary model modules. A local CPU run can call experiments.xjtu.study.run with Path arguments for extracted inputs and a fresh output directory and device="cpu". Keep such results separate from a GPU study.

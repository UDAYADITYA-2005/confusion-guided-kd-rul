"""Create a self-contained Kaggle notebook from checked-in sources."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
cells = []


def cell(kind, text):
    c = {
        "cell_type": kind,
        "metadata": {},
        "source": text.strip().splitlines(True),
        "id": f"part-{len(cells)}",
    }
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    cells.append(c)


def code(text):
    cell("code", text)


def md(text):
    cell("markdown", text)


for line in (HERE / "protocol.sha256").read_text().splitlines():
    h, f = line.split()
    if hashlib.sha256((HERE / f).read_bytes()).hexdigest() != h:
        raise ValueError(f)
md("""# Does the near-failure penalty transfer to real bearings?
**XJTU-SY v1 · 15 bearings · 3 held-out conditions · 5 paired seeds**

Import into a fresh Kaggle GPU session, enable Internet and choose **Run All**. The notebook loads [XJTU-SY on Kaggle](https://www.kaggle.com/datasets/mohitshrama/xjtu-sy-bearing-dataset-22) through KaggleHub. No manual file transfer, API keys or repository clone are required. If Internet is disabled, use **Add Input** to attach that same Kaggle dataset directly. Save a version with outputs enabled.

Each bearing must match the [PM-04 file manifest](https://github.com/jobinvargheset/pm04-tsfm-prognosis/blob/47739910551f235c1091e42b1dd4b37c7b27242f/results/final/data_manifest.json) before training on the measurements. The notebook checks the [authors' dataset](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) record counts and hashes all 9,216 files.

The notebook contains its own source. Archive the protocol digest before running. Use the same runtime and GPU type to resume. If restarting in a fresh session, attach your own previous output and set RESUME to the directory containing manifest.json, leaving it as None otherwise. Only completed condition and seed pairs are reused. The same Kaggle input is loaded on every run.
""")
code("""import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
WORK = Path('/kaggle/working')
RESUME = None
OUT = WORK / 'xjtu-results'
SRC = WORK / 'xjtu-source'
SRC.mkdir(parents=True, exist_ok=True)
if RESUME is not None and not OUT.exists():
    previous = Path(RESUME)
    assert (previous/'manifest.json').is_file()
    shutil.copytree(previous, OUT)
sys.path.insert(0, str(SRC))
""")
md((HERE / "PROTOCOL.md").read_text())
md(
    "## Install the frozen local source\nThese cells write plain Python files under xjtu-source. No package installation is required."
)
files = {
    name: HERE / name
    for name in [
        "study.py",
        "PROTOCOL.md",
        "config.json",
        "protocol.sha256",
        "mirror.json",
    ]
}
for mod in ("__init__", "config", "data", "models", "reliability", "teachers"):
    name = f"rul/{mod}.py"
    files[name] = ROOT / "src" / name
for name, path in files.items():
    text = path.read_text()
    h = hashlib.sha256(text.encode()).hexdigest()
    code(f"""# {name}
path = SRC / {name!r}
path.parent.mkdir(exist_ok=True, parents=True)
path.write_text({text!a}, encoding='utf-8')
assert hashlib.sha256(path.read_bytes()).hexdigest() == '{h}'""")
    cells[-1]["metadata"] = {"jupyter": {"source_hidden": True}}
md("""## Check the runtime, inputs and accelerator
The synthetic check exercises every objective on CUDA before processing raw data. Its results are discarded. Failure here should be resolved before starting a study run.""")
code("""import numpy as np
import study as st
import torch

assert st.HERE == SRC.resolve()
st.verify()
print((SRC/'protocol.sha256').read_text())
assert torch.cuda.is_available(), 'Enable GPU in Kaggle notebook settings'
print(torch.__version__, torch.cuda.get_device_name())
ROOT = st.kaggle_root()
print("Dataset root", ROOT)
print(len(st.discover(ROOT)), 'bearing folders')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
cfg = json.loads((SRC/'config.json').read_text())
smoke = st.Config(**{**cfg,'device':'cuda','teacher_epochs':1,'epochs':1,'seed':9001})
rng = np.random.default_rng(912)
fake = {u:rng.normal(size=(46,14)) for u in st.LENGTHS}
check = st.cell(smoke,st.windows(fake,1))
assert set(check['pred']) == set(st.ARMS)
del fake, check
print('Accelerator check complete')
""")
md(
    "## Train and evaluate\nEach completed pair is saved atomically. The validation criteria and all method choices are fixed above. Wait for the complete grid before interpreting results."
)
code("""result = st.run(ROOT, OUT)
print('Completed all 15 condition and seed pairs')
""")
md("""## Read the primary comparison
Negative changes favor the candidate. The first metric measures percentage points. The remaining RMSE values use minutes. A failed decision can reflect insufficient precision or a worse outcome. Other contrasts are exploratory.""")
code("""import pandas as pd

table = pd.DataFrame(result['means']).T
contrast = pd.DataFrame(result['candidate_minus_control']['risk'],index=['change','low95','high95']).T
print('Primary decision', 'PASS' if result['passed'] else 'INCONCLUSIVE OR UNFAVORABLE')
display(contrast.round(3), table.round(3))
table.to_csv(OUT/'means.csv')
contrast.to_csv(OUT/'primary.csv')
for level in ['conditions','seeds']:
    frame = pd.concat({k:pd.DataFrame(v).T for k,v in result[level].items()})
    frame.to_csv(OUT/(level+'.csv'))
    display(frame.loc[(slice(None),['candidate','risk']),:].round(3))
""")
code("""import matplotlib.pyplot as plt

fig, axes = plt.subplots(1,2, figsize=(12,6), sharey=True, layout='constrained')
for ax, metric, title in zip(axes, ['late_pp','rmse'], ['Large near-failure overestimates (%)','Capped RMSE (minutes)']):
    ax.barh(table.index,table[metric],color=['#d26b37' if a=='candidate' else '#183c58' if a=='risk' else '#80b6b2' for a in table.index])
    ax.set_title(title)
    ax.grid(axis='x',alpha=.2)
fig.savefig(OUT/'comparison.png',dpi=160)
plt.show()
""")
md(
    "## Archive the evidence\nKeep the ZIP, including validation histories, predictions, file fingerprints, decision, source code and software versions. Cite Wang et al. (2020), DOI 10.1109/TR.2018.2882682."
)
code("""from zipfile import ZIP_DEFLATED, ZipFile

archive = WORK/'xjtu-evidence.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as bundle:
    for folder in [SRC, OUT]:
        for path in sorted(folder.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                bundle.write(path,path.relative_to(WORK))
print(archive)
""")
nb = {
    "cells": cells,
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "name": "python3",
            "display_name": "Python 3",
            "language": "python",
        },
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
}
(HERE / "XJTU_GPU.ipynb").write_text(json.dumps(nb, indent=1))

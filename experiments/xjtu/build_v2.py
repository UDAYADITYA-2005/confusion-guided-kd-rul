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
md("""# Which changes help when bearing lifetimes shift?
**XJTU-SY v2 · 15 bearings · 3 held-out conditions · 5 paired seeds**

Import into a fresh Kaggle GPU session, enable Internet and choose **Run All**. The notebook loads [XJTU-SY on Kaggle](https://www.kaggle.com/datasets/mohitshrama/xjtu-sy-bearing-dataset-22) through KaggleHub. No manual file transfer, API keys or repository clone are required. If Internet is disabled, use **Add Input** to attach that same Kaggle dataset directly. Save a version with outputs enabled.

Each bearing must match the [PM-04 file manifest](https://github.com/jobinvargheset/pm04-tsfm-prognosis/blob/47739910551f235c1091e42b1dd4b37c7b27242f/results/final/data_manifest.json) before training on the measurements. The notebook checks the [authors' dataset](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) record counts and hashes all 9,216 files.

The notebook contains its own source. Archive the protocol digest before running. Use the same runtime and GPU type to resume. If restarting in a fresh session, attach your own previous v2 output and set RESUME to the directory containing manifest.json, leaving it as None otherwise. Only completed condition and seed pairs are reused. The same Kaggle input is loaded on every run.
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
OUT = WORK / 'xjtu-v2-results'
SRC = WORK / 'xjtu-v2-source'
SRC.mkdir(parents=True, exist_ok=True)
if RESUME is not None and not OUT.exists():
    previous = Path(RESUME)
    assert (previous/'manifest.json').is_file()
    shutil.copytree(previous, OUT)
sys.path.insert(0, str(SRC))
""")
md((HERE / "V2.md").read_text())
md(
    "## Install the frozen local source\nThese cells write plain Python files under xjtu-v2-source. No package installation is required."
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
for name in ["rerun.py", "V2.md", "v2.sha256"]:
    files[name] = HERE / name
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
import rerun as v2
import study as st
import torch

assert st.HERE == SRC.resolve()
v2.verify()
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
check = v2.cell(smoke,v2.prepare(fake,1))
assert set(check['pred']) == set(v2.ARMS)
del fake, check
print('Accelerator check complete')
""")
md(
    "## Train and evaluate\nEach completed pair is saved atomically. The validation criteria and all method choices are fixed above. Wait for the complete grid before interpreting results."
)
code("""table, effects, passed = v2.run(ROOT, OUT)
print('Completed all 15 condition and seed pairs')
""")
md("""## Interpret the exploratory screen
Negative changes favor the first method. Read the condition and early-error tables before interpreting improvements. Feature shifts use the final observation in each window and pooled training statistics. Lower shift alone does not imply improved forecasts.""")
code("""import pandas as pd

print('Full versus original', 'Screen met' if passed else 'Screen missed')
display(table.round(3))
display(effects[effects.comparison=='full minus original'].round(3))
display(effects[effects.comparison.str.endswith('average effect')].round(3))
display(pd.read_csv(OUT/'shift.csv').round(3))
for level in ['conditions','seeds']:
    frame = pd.read_csv(OUT/(level+'.csv'),index_col=[0,1])
    display(frame.loc[(slice(None),['full','original','risk','quantile','full_selected']),:].round(3))
""")
code("""import matplotlib.pyplot as plt

fig, axes = plt.subplots(1,2, figsize=(12,6), sharey=True, layout='constrained')
for ax, metric, title in zip(axes, ['late_pp','rmse'], ['Large near-failure overestimates (%)','Capped RMSE (minutes)']):
    ax.barh(table.index,table[metric],color=['#d26b37' if a=='full' else '#183c58' if a=='original' else '#80b6b2' for a in table.index])
    ax.set_title(title)
    ax.grid(axis='x',alpha=.2)
fig.savefig(OUT/'comparison.png',dpi=160)
plt.show()
""")
md(
    "## Archive the evidence\nKeep the ZIP, including validation histories, predictions, file fingerprints, decision, source code and software versions. Cite Wang et al. (2020), DOI 10.1109/TR.2018.2882682."
)
code("""from zipfile import ZIP_DEFLATED, ZipFile

archive = WORK/'xjtu-v2-evidence.zip'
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
(HERE / "XJTU_V2_GPU.ipynb").write_text(json.dumps(nb, indent=1))

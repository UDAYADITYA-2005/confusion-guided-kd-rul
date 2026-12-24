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
md("""# PRONOSTIA • independent validation

Use a fresh private Kaggle GPU session. Enable Internet and choose Save Version → Save & Run All. KaggleHub loads [the challenge dataset](https://www.kaggle.com/datasets/alanhabrony/ieee-phm-2012-data-challenge). If unavailable use Add Input to attach that dataset. No previous results or weights are needed.

Keep RESUME = None on the first run. To resume from saved partial output in a fresh session attach that output and point RESUME to the pronostia-results directory containing manifest.json. Use the same runtime and GPU model. The raw files are always verified. Only completed pairs are reused.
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
OUT = WORK / 'pronostia-results'
SRC = WORK / 'pronostia-source'
SRC.mkdir(parents=True, exist_ok=True)
if RESUME is not None and not OUT.exists():
    previous = Path(RESUME)
    assert (previous/'manifest.json').is_file()
    shutil.copytree(previous, OUT)
sys.path.insert(0, str(SRC))
""")
md((HERE / "PROTOCOL.md").read_text())
md(
    "## Install the frozen local source\nThese cells write plain Python files under pronostia-source. No package installation is required."
)
files = {
    name: HERE / name
    for name in [
        "validation.py",
        "PROTOCOL.md",
        "config.json",
        "protocol.sha256",
        "reference.json",
    ]
}
files["study.py"] = HERE.parent / "xjtu" / "study.py"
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
import validation as pr

assert st.HERE == SRC.resolve()
pr.verify()
print((SRC/'protocol.sha256').read_text())
assert torch.cuda.is_available(), 'Enable GPU in Kaggle notebook settings'
print(torch.__version__, torch.cuda.get_device_name())
ROOT = pr.mount()
print("Dataset root", ROOT)
print(len(pr.discover(ROOT)), 'bearing folders')
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
cfg = json.loads((SRC/'config.json').read_text())
smoke = st.Config(**{**cfg,'device':'cuda','teacher_epochs':1,'epochs':1,'seed':9001})
rng = np.random.default_rng(912)
fake = {u:rng.normal(size=(255,14)) for u in pr.UNITS}
check = pr.cell(smoke,[pr.parts(fake,1,b) for b in (False,True)])
assert set(check['pred']) == set(pr.ARMS)
del fake,check
print('Accelerator check complete')
""")
md(
    "## Run the locked study\nVerify 24,889 acceleration files, then fit the matched controls. Keep all seeds."
)
code("""table, effects, decision = pr.run(ROOT, OUT)
print('Completed all 15 condition and seed pairs')
""")
md("""## Interpretation
Negative changes favor the candidate. A null penalty decision means the primary criterion failed, so the second comparison is descriptive only. Inspect large early errors and missed alerts alongside the main result.""")
code("""import pandas as pd

print(decision)
display(table.round(3))
display(effects[effects.control.isin(['original','no_aux'])].round(3))
for level in ['conditions','seeds']:
    frame = pd.read_csv(OUT/(level+'.csv'),index_col=[0,1])
    display(frame.loc[(slice(None),['candidate','original','no_aux','quantile']),:].round(3))
""")
code("""import matplotlib.pyplot as plt

fig, axes = plt.subplots(1,2, figsize=(12,6), sharey=True, layout='constrained')
for ax, metric, title in zip(axes, ['late_pp','rmse'], ['Large near-failure overestimates (%)','Capped RMSE (minutes)']):
    ax.barh(table.index,table[metric],color=['#d26b37' if a=='candidate' else '#183c58' if a=='original' else '#80b6b2' for a in table.index])
    ax.set_title(title)
    ax.grid(axis='x',alpha=.2)
fig.savefig(OUT/'comparison.png',dpi=160)
plt.show()
""")
md(
    "## Archive the evidence\nKeep the ZIP, including validation histories, predictions, file fingerprints, decision, source code and software versions. Cite Nectoux et al. (2012)."
)
code("""from zipfile import ZIP_DEFLATED, ZipFile

archive = WORK/'pronostia-evidence.zip'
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
(HERE / "PRONOSTIA_GPU.ipynb").write_text(json.dumps(nb, indent=1))

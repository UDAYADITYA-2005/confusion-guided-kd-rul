"""Package a locked notebook. Explicit --freeze is required to replace the lock."""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
names = ["experiments/horizons/" + s for s in ("PROTOCOL.md", "trial.py", "build.py")]
names += ["experiments/xjtu/" + s for s in ("study.py", "rerun.py", "mirror.json")]
names += [
    "experiments/pronostia/" + s
    for s in ("validation.py", "reference.json", "config.json")
]
names += [
    "src/rul/" + s + ".py"
    for s in ("__init__", "data", "config", "models", "reliability", "teachers")
]


def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


lock = "experiments/horizons/freeze.sha256"
content = "".join(f"{digest(n)}  {n}\n" for n in names)
if sys.argv[1:] == ["--freeze"]:
    (ROOT / lock).write_text(content)
if (ROOT / lock).read_text() != content:
    raise ValueError("Source differs from frozen protocol")
cells = []


def add(text, md=False, hidden=False):
    c = dict(
        cell_type="markdown" if md else "code",
        id=f"part-{len(cells)}",
        metadata={},
        source=text.strip().splitlines(True),
    )
    if not md:
        compile(text, "notebook", "exec")
        c.update(outputs=[], execution_count=None)
    if hidden:
        c["metadata"] = {"jupyter": {"source_hidden": True}}
    cells.append(c)


add(
    """# Can a CNN give timely maintenance warnings?
Run in a fresh private Kaggle GPU session with Internet enabled. Use Save Version → Save & Run All. Both datasets load automatically. If KaggleHub is unavailable, attach [XJTU-SY](https://www.kaggle.com/datasets/mohitshrama/xjtu-sy-bearing-dataset-22) and [PRONOSTIA](https://www.kaggle.com/datasets/alanhabrony/ieee-phm-2012-data-challenge) using Add Input.

Leave RESUME unset for a new study. To recover a partial run attach the previous output, set RESUME to its horizons-results folder and use the same GPU model and runtime. Only complete verified fold and seed groups are reused.
""",
    True,
)
add("""import os
import sys
import hashlib
import shutil
from pathlib import Path

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
WORK = Path('/kaggle/working')
SRC = WORK/'horizons-source'
OUT = WORK/'horizons-results'
RESUME = None
if RESUME is not None and not OUT.exists():
    assert (Path(RESUME)/'manifest.json').exists()
    shutil.copytree(RESUME,OUT)
sys.path[:0] = [str(SRC),str(SRC/'src')]
""")
add((HERE / "PROTOCOL.md").read_text(), True)
add(
    "## Restore and check the archived source\nNo package installation is required.",
    True,
)
for n in [*names, lock]:
    add(
        f"""path = SRC/{n!r}
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text({(ROOT / n).read_text()!a},encoding='utf-8')
assert hashlib.sha256(path.read_bytes()).hexdigest() == '{digest(n)}'
""",
        hidden=True,
    )
add("""import torch
from experiments.horizons import trial

assert trial.HERE == (SRC/'experiments/horizons').resolve()
print('Lock',trial.verify())
assert torch.cuda.is_available(), 'Enable GPU under notebook settings'
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
print(torch.__version__,torch.cuda.get_device_name())
trial.smoke('cuda')
""")
add("## Mount both datasets and verify folder coverage", True)
add("""roots = {'XJTU-SY':trial.st.kaggle_root(),'PRONOSTIA':trial.pr.mount()}
for rig,(module,_) in trial.RIGS.items():
    print(rig,roots[rig],len(module.discover(roots[rig])),'bearings')
""")
add(
    "## Verify recordings and train 90 models\nEach progress line covers one held-out condition and seed, including all three fits. Allow the full study to finish.",
    True,
)
add("""means,effects,decision = trial.run(roots,OUT)
print(decision)
display(means[['timely','missed','early','absent','cost5','immediate','rmse']].round(3))
display(effects[effects.primary].round(3))
""")
add(
    "## Save the evidence\nDownload horizons-evidence.zip from the Output tab. Preserve negative results. A joint pass refers only to this comparison on previously inspected data.",
    True,
)
add("""from zipfile import ZIP_DEFLATED,ZipFile

archive=WORK/'horizons-evidence.zip'
with ZipFile(archive,'w',ZIP_DEFLATED) as bundle:
    for folder in [SRC,OUT]:
        for path in sorted(folder.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                bundle.write(path,path.relative_to(WORK))
with ZipFile(archive) as bundle:
    assert bundle.testzip() is None
print(archive,hashlib.sha256(archive.read_bytes()).hexdigest())
""")
add("""import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
for ax,rig in zip(axes,trial.RIGS):
    frame=means.loc[rig][['timely','early','missed']]
    frame.index=[' / '.join(key) for key in frame.index]
    frame.plot.barh(stacked=True,ax=ax,color=['#168573','#6671a6','#ae4738'])
    ax.set_title(rig)
    ax.set_xlabel('First warning outcomes (%)')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3)
fig.savefig(WORK/'warning-comparison.png',dpi=180)
plt.show()
""")
nb = dict(
    cells=cells,
    nbformat=4,
    nbformat_minor=5,
    metadata=dict(
        kernelspec=dict(name="python3", display_name="Python 3", language="python"),
        language_info=dict(name="python"),
        accelerator="GPU",
    ),
)
(HERE / "HORIZONS_GPU.ipynb").write_text(json.dumps(nb, indent=1))

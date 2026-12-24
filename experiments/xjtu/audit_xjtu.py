"""Run from experiments/xjtu with PYTHONPATH=../../src python audit_xjtu.py xjtu-evidence.zip output_dir"""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import study as st

z = zipfile.ZipFile(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
assert z.testzip() is None


def load(f):
    return json.loads(z.read("xjtu-results/" + f + ".json"))


m = load("manifest")
s = load("summary")
for f in z.namelist():
    if f.startswith("xjtu-source/"):
        p = f.split("/", 1)[1]
        assert (
            z.read(f)
            == (Path("../../src" if p.startswith("rul/") else ".") / p).read_bytes()
        ), p
h = load("source/inputs")
assert len(h) == len(set(h.values())) == 9216
assert st.digest(z.read("xjtu-results/source/inputs.json")) == m["inputs"]
ref = json.loads(Path("mirror.json").read_text())["bearings"]
for u, n in st.LENGTHS.items():
    st.verify_bearing(u, [h[f"{u}/{i}.csv"] for i in range(1, n + 1)], ref[u])
tag = st.digest(json.dumps(m, sort_keys=True).encode())
d = pd.read_csv(z.open("xjtu-results/predictions.csv"), float_precision="round_trip")
A = st.ARMS
assert len(d) == 43905 and not d.duplicated(["bearing", "seed", "minute"]).any()
assert d[A].ge(0).all().all() and d[A].le(130).all().all()
for i in [1, 2, 3]:
    tr, va, te = st.split(i)
    assert [tr, va, te] == m["splits"][str(i)]
    for seed in st.SEEDS:
        r = load(f"{i}-{seed}")
        assert r["key"] == [tag, i, seed]
        assert (
            all(len(r["validation"][a]) == 15 for a in st.FITS)
            and len(r["teachers"]["teacher_val_rmse"]) == 18
        )
        for a, grid in [
            ("quantile", ["q20", "q35", "q50"]),
            ("tuned", ["risk", "a1", "a2"]),
        ]:
            assert r["selected"][a] == min(grid, key=lambda x: min(r["validation"][x]))
        q = d[(d.seed == seed) & (d.condition == i)]
        assert set(q.bearing) == set(te)
        for a in A:
            np.testing.assert_array_equal(q[a], r["pred"][a])
        np.testing.assert_array_equal(q.offset, (q.risk - r["offset"]).clip(lower=0))
        for b in te:
            np.testing.assert_array_equal(
                q[q.bearing == b].minute, np.arange(30, st.LENGTHS[b] + 1)
            )
assert (d.raw_rul == d.bearing.map(st.LENGTHS) - d.minute).all()
e = d[A].sub(d.raw_rul.clip(upper=130), axis=0)
near = e[d.raw_rul <= 10]


def group(v):
    return v.groupby([d.seed, d.bearing]).mean()


values = [
    group(near.gt(10)) * 100,
    group(e**2),
    group(near**2),
    group(e.lt(-10)) * 100,
    group(d[A].sub(d.raw_rul, axis=0) ** 2),
]
grid = np.stack([v.to_numpy() for v in values], axis=-1).reshape(5, 15, len(A), 5)
res = st.summarize(grid)
for k in ("means", "seeds", "conditions", "candidate_minus_control"):

    def compare(x, y):
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            for j in x:
                compare(x[j], y[j])
        else:
            np.testing.assert_allclose(x, y, atol=1e-9)

    compare(res[k], s[k])
assert res["passed"] == s["passed"]
print("verified", s["passed"])
b = values[0].groupby(level=1).mean()
b.to_csv(out / "bearing_rates.csv")
print(b[["risk", "candidate", "quantile", "offset"]].round(2))
print("seed change", values[0].groupby(level=0).mean().eval("candidate-risk").values)
print(
    "counts",
    near.gt(10).sum().to_dict(),
    "fix",
    ((near.risk > 10) & (near.candidate <= 10)).sum(),
    "new",
    ((near.risk <= 10) & (near.candidate > 10)).sum(),
)
for arm in [
    "risk",
    "candidate",
    "quantile",
    "offset",
    "terminal",
    "single",
    "symmetric",
    "tuned",
    "ensemble",
]:
    if arm != "candidate":
        print(
            arm,
            *[
                np.round(res["candidate_minus_control"][arm][k], 3)
                for k in ("late_pp", "rmse")
            ],
        )
print(
    "median last",
    d[d.raw_rul == 0].candidate.median(),
    "last >10",
    (d[d.raw_rul == 0].candidate > 10).sum(),
    "above cap",
    (d.raw_rul > 130).mean(),
)
for f in ("summary.json", "means.csv", "primary.csv", "conditions.csv", "seeds.csv"):
    (out / f).write_bytes(z.read("xjtu-results/" + f))
diagnostics = []
for i in (1, 2, 3):
    tr, va, te = st.split(i)

    def targets(ids):
        return np.concatenate([np.arange(st.LENGTHS[u] - 29) for u in ids])

    y = targets(tr)
    t = targets(te)
    q = d[(d.condition == i) & (d.raw_rul <= 10)]
    diagnostics.append(
        dict(
            condition=i,
            train_minutes=len(y),
            train_near_pct=100 * (y <= 10).mean(),
            train_above_cap=100 * (y > 130).mean(),
            test_above_cap=100 * (t > 130).mean(),
            near_median=q.candidate.median(),
            near_p10=q.candidate.quantile(0.1),
            near_p90=q.candidate.quantile(0.9),
            last_late_count=(q[q.raw_rul == 0].candidate > 10).sum(),
        )
    )
df = pd.DataFrame(diagnostics)
print(df.round(2).to_string(index=False))
df.to_csv(out / "diagnosis.csv", index=False)
print("paired flips by condition")
print(pd.crosstab(d.condition, [near.risk > 10, near.candidate > 10]))
print(
    "seed omit",
    [
        (
            i,
            (
                values[0].drop(i, level=0).candidate - values[0].drop(i, level=0).risk
            ).mean(),
        )
        for i in st.SEEDS
    ],
)
print("input hash", hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())

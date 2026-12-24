import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import rerun as r
import study as v

old, z = map(zipfile.ZipFile, sys.argv[1:3])
out = Path(sys.argv[3])
out.mkdir(exist_ok=True, parents=True)
p = "xjtu-v2-results/"


def load(f):
    return json.loads(z.read(p + f + ".json"))


assert z.testzip() is None
for f in z.namelist():
    if f.startswith("xjtu-v2-source/"):
        name = f.split("/", 1)[1]
        assert (
            z.read(f)
            == (
                Path("../../src" if name.startswith("rul/") else ".") / name
            ).read_bytes()
        ), name
m = load("manifest")
tag = v.digest(z.read(p + "manifest.json"))
assert (
    m["inputs"]
    == v.digest(z.read(p + "source/inputs.json"))
    == v.digest(old.read("xjtu-results/source/inputs.json"))
)
h = load("source/inputs")
assert len(h) == len(set(h.values())) == 9216
for u, b in json.loads(Path("mirror.json").read_text())["bearings"].items():
    v.verify_bearing(u, [h[f"{u}/{j}.csv"] for j in range(1, b["records"] + 1)], b)
d = pd.read_csv(z.open(p + "predictions.csv"), float_precision="round_trip")
a = pd.read_csv(old.open("xjtu-results/predictions.csv"), float_precision="round_trip")
A = r.ARMS
assert len(d) == 43905 and np.isfinite(d[A]).all().all() and d[A].min().min() >= 0
for k in [
    "seed",
    "bearing",
    "condition",
    "minute",
    "raw_rul",
    "original",
    "risk",
    "quantile",
    "offset",
    "tuned",
]:
    np.testing.assert_array_equal(d[k], a["candidate" if k == "original" else k])
assert (d.raw_rul == d.bearing.map(v.LENGTHS) - d.minute).all()
changed = 0
for f in [1, 2, 3]:
    assert m["splits"][str(f)] == list(v.split(f))
    for s in v.SEEDS:
        rec = load(f"{f}-{s}")
        q = d[(d.condition == f) & (d.seed == s)]
        assert rec["key"] == [tag, f, s] and len(rec["validation"]) == 16
        for u in v.split(f)[2]:
            np.testing.assert_array_equal(
                q[q.bearing == u].minute, np.arange(30, v.LENGTHS[u] + 1)
            )
        for k in A:
            np.testing.assert_array_equal(q[k], rec["pred"][k])
        assert all(len(t) == 15 for t in rec["validation"].values())
        for k, j in rec["epochs"].items():
            assert j == 1 + r.choose(
                rec["validation"]["full" if k == "full_selected" else k],
                k == "full_selected",
            )
        changed += rec["epochs"]["full"] != rec["epochs"]["full_selected"]
print("verified", changed, "epochs changed")


def group(x):
    return x.groupby([d.seed, d.bearing]).mean().to_numpy().reshape(5, 15, len(A))


near = d.raw_rul <= 10
e = d[A].sub(d.raw_rul, axis=0)
c = d[A].clip(upper=130).sub(d.raw_rul.clip(upper=130), axis=0)
g = np.stack(
    [
        group(e[near].gt(10)) * 100,
        group(c**2),
        group(e[near] ** 2),
        group(c.lt(-10)) * 100,
        group(e**2),
    ],
    axis=-1,
)
means, effects, decision = r.summarize(g, out)
assert decision == load("summary")["exploratory_screen"]
for name in ("means", "effects", "conditions", "seeds"):
    pd.testing.assert_frame_equal(
        pd.read_csv(out / (name + ".csv")),
        pd.read_csv(z.open(p + name + ".csv")),
        rtol=1e-9,
        atol=1e-9,
    )
print("screen", decision)
rng = np.random.default_rng(506)
u = np.hstack([rng.multinomial(5, [0.2] * 5, 10000) for _ in range(3)]) / 15
s = rng.multinomial(5, [0.2] * 5, 10000) / 5
boot = sum(
    r.root(np.einsum("du,uam->dam", u, g[i])) * s[:, i, None, None] for i in range(5)
)
rows = []
for arm, base in [
    ("relative_balance", k)
    for k in ["original", "risk", "quantile", "offset", "relative", "balance", "full"]
] + [("relative", "original"), ("balance", "original"), ("full_selected", "original")]:
    x, y = A.index(arm), A.index(base)
    ci = np.percentile(boot[:, x] - boot[:, y], [2.5, 97.5], axis=0)
    for j, key in enumerate(v.NAMES):
        rows.append(
            [arm, base, key, means.loc[arm, key] - means.loc[base, key], *ci[:, j]]
        )
    if base == "original":
        b = g[:, :, x, 0] - g[:, :, y, 0]
        print(arm, np.round(b.mean(1), 2), np.round(b.mean(0), 1))
        print(np.round(ci, 2))
pd.DataFrame(rows, columns=["arm", "base", "metric", "delta", "lo", "hi"]).to_csv(
    out / "additional.csv", index=False
)
tails = pd.DataFrame(
    dict(
        late_count=e[near].gt(10).sum(),
        near_median_abs=e[near].abs().median(),
        near_p95_abs=e[near].abs().quantile(0.95),
        max_near=d.loc[near, A].max(),
        max_all=d[A].max(),
        last_over10=e[d.raw_rul == 0].gt(10).sum(),
        over_max_life=d[A].gt(2538).sum(),
    )
)
tails.to_csv(out / "tails.csv")
print(
    tails.loc[
        ["original", "full", "full_selected", "relative_balance", "log", "quantile"]
    ]
    .round(2)
    .to_string()
)
for name in ("shift.csv", "per_bearing.csv"):
    (out / name).write_bytes(z.read(p + name))

interaction = np.zeros(len(A))
interaction[[0, 1, 4, 5]] = [1, -1, -1, 1]
effect = interaction @ means.values
lo, hi = np.percentile(np.einsum("a,dak->dk", interaction, boot), [2.5, 97.5], axis=0)
pd.DataFrame(dict(metric=v.NAMES, estimate=effect, lo=lo, hi=hi)).to_csv(
    out / "interaction.csv", index=False
)
pd.DataFrame({str(k): e[near].gt(k).sum() for k in [10, 20, 50, 100, 130, 500]}).to_csv(
    out / "sensitivity.csv"
)

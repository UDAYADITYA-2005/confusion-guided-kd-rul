"""Run beside PROTOCOL.md with PRONOSTIA zip, XJTU v2 zip and output folder."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

z, x = map(zipfile.ZipFile, sys.argv[1:3])
out = Path(sys.argv[3])
out.mkdir(exist_ok=True, parents=True)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(f):
    return z.read("pronostia-results/" + f)


def data(f):
    return json.loads(read(f + ".json"))


def table(f):
    return pd.read_csv(
        z.open("pronostia-results/" + f + ".csv"), float_precision="round_trip"
    )


m = data("manifest")
ref = json.loads(Path("reference.json").read_text())["bearings"]
assert z.testzip() is None and len(z.namelist()) == len(set(z.namelist()))
for line in Path("protocol.sha256").read_text().splitlines():
    h, n = line.split()
    assert sha(Path(n).read_bytes()) == h
for name in z.namelist():
    if not name.startswith("pronostia-source/"):
        continue
    k = name.split("/", 1)[1]
    folder = (
        "../../src" if k.startswith("rul/") else "../xjtu" if k == "study.py" else "."
    )
    assert z.read(name) == (Path(folder) / k).read_bytes(), k
    if Path(k).name in m["files"]:
        assert m["files"][Path(k).name] == sha(z.read(name))
assert sha(read("inputs.json")) == m["inputs"]
for b, info in ref.items():
    h = data("inputs")[b]
    assert len(h) == info["count"] and sha("".join(h).encode()) == info["sha256"]
p = table("predictions")
A = p.columns[5:].tolist()
assert len(p) == 109230 and (p.raw_rul <= 10).sum() == 5135
assert (
    np.isfinite(p[A]).all().all() and p[A].min().min() >= 0 and p[A].max().max() <= 130
)
for f in (1, 2, 3):
    te = [b for b in ref if b[7] == str(f)]
    va = [b for b in ref if b not in te and b.endswith("_2")]
    assert m["splits"][str(f)] == [[b for b in ref if b not in te + va], va, te]
    for s in range(601, 606):
        r = data(f"{f}-{s}")
        assert r["key"] == [sha(read("manifest.json")), f, s]
        q = p[(p.seed == s) & (p.condition == f)]
        for b in te:
            a = q[q.bearing == b]
            np.testing.assert_array_equal(a.record, np.arange(180, ref[b]["count"] + 1))
            np.testing.assert_array_equal(a.raw_rul, (ref[b]["count"] - a.record) / 6)
        for k in A:
            np.testing.assert_array_equal(q[k], r["pred"][k])
        assert len(r["validation"]) == 11 and all(
            len(h) == 15 and np.isfinite(h).all() for h in r["validation"].values()
        )
        for k, arms in [
            ("quantile", ["q20", "q35", "q50"]),
            ("tuned", ["risk", "a1", "a2"]),
        ]:
            assert r["selected"][k] == min(arms, key=lambda a: min(r["validation"][a]))
columns = [
    "late_pp",
    "rmse",
    "near_rmse",
    "early_pp",
    "raw_rmse",
    "severe_pp",
    "miss_pp",
    "premature_pp",
]


def score(df, arms):
    raw = df[arms].sub(df.raw_rul, axis=0)
    e = df[arms].sub(df.raw_rul.clip(upper=130), axis=0)
    end = df.raw_rul <= 10

    def mean(y):
        return y.groupby([df.seed, df.bearing]).mean()

    lead = (
        df[arms].le(10).mul(df.raw_rul + 1, axis=0).groupby([df.seed, df.bearing]).max()
        - 1
    )
    arr = [
        mean(raw[end] > 10) * 100,
        mean(e**2),
        mean(raw[end] ** 2),
        mean(e < -10) * 100,
        mean(raw**2),
        mean(raw[end] > 50) * 100,
        (lead < 5) * 100,
        (lead > 20) * 100,
    ]
    return np.stack([a.values for a in arr], axis=-1).reshape(5, -1, len(arms), 8), lead


def root(a):
    b = a.copy()
    b[..., [1, 2, 4]] = np.sqrt(b[..., [1, 2, 4]])
    return b


def analyze(g, arms, groups, seed, name):
    rng = np.random.default_rng(seed)
    units = np.concatenate(
        [rng.multinomial(n, np.ones(n) / n, 10000) for n in groups], 1
    ) / sum(groups)
    seeds = rng.multinomial(5, [0.2] * 5, 10000) / 5
    boot = sum(
        root(np.einsum("du,ujk->djk", units, g[i])) * seeds[:, i, None, None]
        for i in range(5)
    )
    values = root(g.mean(1)).mean(0)
    res = pd.DataFrame(values, index=arms, columns=columns)
    res.to_csv(out / (name + "_means.csv"))
    rows = []
    for j, k in enumerate(arms):
        if j == 1:
            continue
        ci = np.percentile(boot[:, 1] - boot[:, j], [2.5, 97.5], axis=0)
        for a, metric in enumerate(columns):
            rows.append([k, metric, values[1, a] - values[j, a], *ci[:, a]])
    effects = pd.DataFrame(
        rows, columns=["control", "metric", "change", "low95", "high95"]
    )
    effects.to_csv(out / (name + "_effects.csv"), index=False)
    return res, effects


g, lead = score(p, A)
res, eff = analyze(g, A, [7, 7, 3], 606, "PRONOSTIA")
pd.testing.assert_frame_equal(
    res, table("means").set_index("Unnamed: 0").rename_axis(None), atol=1e-9
)
pd.testing.assert_frame_equal(eff, table("effects"), atol=1e-9)
primary = eff[eff.control == "original"].set_index("metric")
assert primary.loc["late_pp", "high95"] > -1 and primary.loc["rmse", "high95"] > 1
assert data("summary")["decision"] == {"primary_pass": False, "penalty_pass": None}
for name in ("conditions", "seeds", "per_bearing"):
    (out / (name + ".csv")).write_bytes(read(name + ".csv"))
xx = pd.read_csv(
    x.open("xjtu-v2-results/predictions.csv"), float_precision="round_trip"
).rename(columns={"relative_balance": "candidate"})
B = ["original", "candidate", "relative", "balance", "risk", "tuned", "quantile"]
gx, xlead = score(xx, B)
xr, xe = analyze(gx, B, [5, 5, 5], 506, "XJTU")
old = pd.read_csv(x.open("xjtu-v2-results/means.csv"), index_col=0).rename(
    index={"relative_balance": "candidate"}
)
np.testing.assert_allclose(old.loc[B].values, xr.iloc[:, :5].values)
print("All checked", m["device"])
for name, L, G, arms in [("PRONOSTIA", lead, g, A), ("XJTU", xlead, gx, B)]:
    L.to_csv(out / (name + "_lead_minutes.csv"))
    print(name, "alert counts")
    print(
        pd.DataFrame(
            {
                "none": (L < 0).sum(),
                "late": ((L >= 0) & (L < 5)).sum(),
                "in_range": ((L >= 5) & (L <= 20)).sum(),
                "early": (L > 20).sum(),
            }
        )
    )
    delta = G[:, :, 1, 0] - G[:, :, 0, 0]
    print("per seed", delta.mean(1).round(2), "bearings", delta.mean(0).round(2))
    for j in [1, 2]:
        v = np.sqrt(G[:, :, 1, j].mean(0)) - np.sqrt(G[:, :, 0, j].mean(0))
        print(j, (v < 0).sum())
    loo = []
    for i, u in enumerate(L.index.get_level_values(1).unique()):
        vals = root(np.delete(G, i, axis=1).mean(1)).mean(0)
        loo.append([u, *(vals[1] - vals[0])])
    df = pd.DataFrame(loo, columns=["omitted", *columns])
    df.to_csv(out / (name + "_leave_one_out.csv"), index=False)
    print(df.late_pp.min(), df.late_pp.max())
print(lead[lead.candidate.between(5, 20)].candidate)
# Secondary cadence sensitivity and per-bearing table
thin = p[(p.record - 180) % 6 == 0]
gt, lt = score(thin, A)
rt, et = analyze(gt, A, [7, 7, 3], 606, "minute_stride")
print(rt.iloc[:2].round(2))
for label, arr, keys in [
    ("conditions", np.split(g, [7, 14], axis=1), [1, 2, 3]),
    ("seeds", np.split(g, 5, axis=0), range(601, 606)),
]:
    observed = table(label)
    expected = np.vstack([root(part.mean(1)).mean(0) for part in arr])
    np.testing.assert_allclose(expected, observed[columns].values)
np.testing.assert_allclose(root(g).reshape(-1, 8), table("per_bearing")[columns].values)
t = table("per_bearing").groupby(["bearing", "method"])[columns].mean().unstack()
t.to_csv(out / "bearing_means.csv")
print(
    "both",
    float(
        (t.late_pp.original - t.late_pp.candidate)
        .loc[["Bearing2_1", "Bearing2_2"]]
        .sum()
        / (t.late_pp.original - t.late_pp.candidate).sum()
    ),
)
print("relative", 100 * (1 - res.near_rmse.candidate / res.near_rmse.original))

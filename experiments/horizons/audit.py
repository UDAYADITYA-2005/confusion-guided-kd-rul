"""Read archives as data. Run in experiments/horizons with the frozen source tree."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

z = ZipFile(sys.argv[1])
out = Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parents[2]
base = "horizons-results/"


def js(n):
    return json.loads(z.read(base + n + ".json"))


def csv(n):
    return pd.read_csv(z.open(base + n + ".csv"), float_precision="round_trip")


def digest(data):
    return sha256(data).hexdigest()


assert z.testzip() is None and len(set(z.namelist())) == len(z.namelist())
lock = "experiments/horizons/freeze.sha256"
assert js("manifest")["lock"] == digest((root / lock).read_bytes())
assert z.read("horizons-source/" + lock) == (root / lock).read_bytes()
for line in (root / lock).read_text().splitlines():
    h, n = line.split()
    assert (
        digest(z.read("horizons-source/" + n)) == h == digest((root / n).read_bytes())
    )
print("Lock, frozen source, CRC verified", js("manifest"))
D = csv("decisions")
assert len(D) == 1600
effects = csv("effects")
diagnostics = []
choices = []
arms = ["cnn", "multi", "consistent"]


def lead(y, a, n, grid):
    # duration of uninterrupted positives for each threshold
    hit = a[:, None] >= grid
    end = np.arange(len(y))[:, None]
    streak = end - np.maximum.accumulate(np.where(hit, -1, end), axis=0)
    return np.where(streak >= n, y[:, None], -1).max(0)


for r, (rig, step, sub, key, inp) in enumerate(
    [
        ("XJTU-SY", 1, "xjtu-v2-results/", "relative_balance", "source/"),
        ("PRONOSTIA", 6, "pronostia-results/", "candidate", ""),
    ]
):
    old = ZipFile(sys.argv[2 + r])
    assert js(rig + "/inputs") == json.loads(old.read(sub + inp + "inputs.json"))
    prior = pd.read_csv(old.open(sub + "predictions.csv"), float_precision="round_trip")
    units = sorted(prior.bearing.unique())
    assert len(units) == [15, 17][r]
    runs = D[D.rig == rig]
    assert len(runs) == len(units) * 50
    for fold in range(1, 4):
        split = js(f"{rig}/fold{fold}")
        test = [u for u in units if int(u[7]) == fold]
        val = [u for u in units if u not in test and u.endswith("_" + str(3 - r))]
        assert split == dict(
            test=test, validation=val, train=[u for u in units if u not in test + val]
        )
        for seed in sorted(prior.seed.unique()):
            prefix = f"{rig}/{fold}-{seed}/"
            for name, h in js(prefix + "complete").items():
                assert digest(z.read(base + prefix + name)) == h
            history = js(prefix + "history")
            f = pd.read_csv(
                z.open(base + prefix + "forecasts.csv.gz"),
                compression="gzip",
                float_precision="round_trip",
            )
            checks = csv(prefix + "decisions")
            subset = runs[(runs.condition == fold) & (runs.seed == seed)]
            pd.testing.assert_frame_equal(
                checks.reset_index(drop=True),
                subset[checks.columns].reset_index(drop=True),
            )
            subset = checks
            assert len(f) == 3 * sum(
                len(prior[(prior.seed == seed) & (prior.bearing == u)])
                for u in test + val
            )
            for arm in arms:
                rec = history[arm]
                assert (
                    len(rec["validation"]) == 15
                    and rec["epoch"] == np.argmin(rec["validation"]) + 1
                )
                event = arm != "cnn"
                grid = np.linspace(0, 1 if event else 130, 101) * (1 if event else -1)
                curves = {}
                for u in val + test:
                    g = f[(f.arm == arm) & (f.bearing == u)]
                    assert set(g.split) == {"validation" if u in val else "test"}
                    y = g.raw_rul.to_numpy()
                    np.testing.assert_array_equal(y, np.arange(len(y))[::-1] / step)
                    a = (
                        g.p20.to_numpy().astype("float32").astype(float)
                        if event
                        else -g.rul.to_numpy()
                    )
                    curves[u] = (y, a)
                    assert g.rul.between(0, 130).all()
                    if u in val:
                        continue
                    prev = prior[(prior.seed == seed) & (prior.bearing == u)]
                    np.testing.assert_array_equal(y, prev.raw_rul)
                    if not event:
                        np.testing.assert_array_equal(-a, prev[key])
                    d = subset[(subset.arm == arm) & (subset.bearing == u)]
                    np.testing.assert_allclose(
                        d.mse, ((g.rul - y.clip(max=130)) ** 2).mean()
                    )
                    if event:
                        risks = g[["p5", "p10", "p20", "p30"]].to_numpy(dtype="float32")
                        assert ((risks >= 0) & (risks <= 1)).all() and (
                            np.diff(risks, axis=1) >= 0
                        ).all()
                        for i, h in enumerate([5, 10, 20, 30]):
                            np.testing.assert_allclose(
                                d[f"brier{h}"], np.mean((risks[:, i] - (y <= h)) ** 2)
                            )
                    b = np.lib.stride_tricks.sliding_window_view(a, step + 1).min(1)
                    yy = y[step:]
                    lo = b[yy > 20].max(initial=-np.inf)
                    hi = b[(yy <= 20) & (yy >= 5)].max()
                    diagnostics.append(
                        dict(
                            rig=rig,
                            arm=arm,
                            seed=seed,
                            bearing=u,
                            condition=fold,
                            feasible=hi > lo,
                            prior_peak=lo,
                            target_peak=hi,
                            near_mse=np.mean((g.rul[y <= 10] - y[y <= 10]) ** 2),
                            start=a[0],
                            end=a[-1],
                            decline=np.mean(np.maximum(0, a[:-step] - a[step:]) ** 2),
                            target_mean=a[(y >= 5) & (y <= 20)].mean(),
                            before=a[(y > 20) & (y <= 35)].mean()
                            if y[0] >= 35
                            else np.nan,
                        )
                    )
                policies = {}
                for policy, n in [("instant", 1), ("persistent", step + 1)]:
                    leads = np.stack([lead(*curves[u], n, grid) for u in val])
                    timely = ((leads >= 5) & (leads <= 20)).sum(0)
                    best = min(
                        range(101),
                        key=lambda i: (
                            -timely[i],
                            (leads[:, i] < 5).sum(),
                            np.maximum(leads[:, i] - 20, 0).sum(),
                            -grid[i],
                        ),
                    )
                    policies[policy] = (grid[best], n)
                    choices.append(
                        dict(
                            rig=rig,
                            arm=arm,
                            policy=policy,
                            seed=seed,
                            condition=fold,
                            threshold=abs(grid[best]),
                            val_timely=timely[best],
                        )
                    )
                policies["same_threshold"] = (policies["instant"][0], step + 1)
                if not event:
                    policies["historical"] = (-10.0, 1)
                for u in test:
                    d = subset[(subset.arm == arm) & (subset.bearing == u)].set_index(
                        "policy"
                    )
                    assert len(d) == len(policies)
                    for policy, (t, n) in policies.items():
                        x = d.loc[policy]
                        v = lead(*curves[u], n, np.array([t]))[0]
                        assert x.threshold == abs(t) and x.lead == v, (
                            rig,
                            seed,
                            arm,
                            u,
                            policy,
                            x.threshold,
                            t,
                            x.lead,
                            v,
                        )
                        assert (x.timely, x.missed, x.early, x.absent) == tuple(
                            100 * int(k) for k in [5 <= v <= 20, v < 5, v > 20, v < 0]
                        )
                        for cost in [1, 2, 5, 10, 20, 50]:
                            assert np.isclose(
                                x[f"cost{cost}"], cost * (v < 5) + max(v - 20, 0) / 60
                            )
    print(
        rig,
        "input hashes, baseline forecasts, thresholds, histories and decisions verified",
    )
    rng = np.random.default_rng(701 + r)
    ids = np.concatenate(
        [
            rng.choice(ix, (10000, len(ix)))
            for j in [1, 2, 3]
            if (ix := [i for i, u in enumerate(units) if int(u[7]) == j])
        ],
        1,
    )
    seeds = rng.integers(5, size=(10000, 5))
    for row in effects[(effects.rig == rig) & effects.primary].itertuples():

        def values(arm):
            return (
                runs[(runs.arm == arm) & (runs.policy == "persistent")]
                .pivot(index="bearing", columns="seed", values=row.metric)
                .loc[units]
                .values
            )

        delta = values("consistent") - values("cnn")
        boot = delta[ids[:, :, None], seeds[:, None, :]].mean((1, 2))
        np.testing.assert_allclose(
            [row.change, row.low, row.high],
            [delta.mean(), *np.quantile(boot, [0.025, 0.975])],
            atol=1e-10,
        )
    print(rig, "paired primary contrasts verified")
diag = pd.DataFrame(diagnostics)
diag.to_csv(out / "trajectory.csv", index=False)
pd.DataFrame(choices).to_csv(out / "selection.csv", index=False)
for name in ["decisions", "means", "effects", "condition", "seed"]:
    (out / (name + ".csv")).write_bytes(z.read(base + name + ".csv"))
print("Archive SHA256", digest(Path(sys.argv[1]).read_bytes()))
for rec in csv("means").itertuples():
    g = D[(D.rig == rec.rig) & (D.arm == rec.arm) & (D.policy == rec.policy)]
    for k in [
        "timely",
        "missed",
        "early",
        "absent",
        "immediate",
        "cost1",
        "cost2",
        "cost5",
        "cost10",
        "cost20",
        "cost50",
        "brier5",
        "brier10",
        "brier20",
        "brier30",
    ]:
        np.testing.assert_allclose(getattr(rec, k), g[k].mean(), equal_nan=True)
    np.testing.assert_allclose(rec.rmse, g.groupby("seed").mse.mean().pow(0.5).mean())
assert js("decision") == {
    "joint": False,
    "by_rig": {"XJTU-SY": False, "PRONOSTIA": False},
}
print("All checks passed")

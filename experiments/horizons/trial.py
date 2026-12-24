"""Matched bearing studies. Run from the project root or embedded notebook."""

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from experiments.pronostia import validation as pr
from experiments.xjtu import rerun
from experiments.xjtu import study as st

HERE = Path(__file__).resolve().parent
H = (5, 10, 20, 30)
ARMS = ("cnn", "multi", "consistent")
RIGS = {"XJTU-SY": (st, 1), "PRONOSTIA": (pr, 6)}
COSTS = (1, 2, 5, 10, 20, 50)


def config(seed, device, epochs=None):
    cfg = json.loads((pr.HERE / "config.json").read_text())
    cfg.update(seed=seed, device=device)
    if epochs is not None:
        cfg["epochs"] = epochs
    return st.Config(**cfg)


def parts(data, fold, step):
    if step == 6:
        return pr.parts(data, fold, True)
    return st.windows({k: rerun.relative(a) for k, a in data.items()}, fold)


def logits(z):
    return torch.cat([z[:, :1], F.softplus(z[:, 1:])], 1).cumsum(1)


def lag(ids, step):
    i = np.arange(len(ids))
    j = (i - step).clip(min=0)
    return np.where((i >= step) & (ids == ids[j]), j, i)


def penalty(now, old, valid):
    return ((old - now).relu().square().mean(1) * valid).sum() / valid.sum().clamp_min(
        1
    )


def fit(c, train, val, arm, step):
    if arm == "cnn":
        return pr.fit(c, train, val, "candidate")
    st.set_seed(c.seed)
    rng = torch.Generator().manual_seed(c.seed + 1)
    net = st.model(c, "candidate")
    net.events = torch.nn.Linear(2 * c.hidden, len(H)).to(c.device)
    opt = torch.optim.Adam(net.parameters(), lr=c.lr, weight_decay=c.decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c.epochs, eta_min=c.min_lr)
    x = train[0].to(c.device)
    y = st.target(train).to(c.device)
    w = torch.tensor(pr.weight(train[1]), dtype=torch.float32, device=c.device)
    target = torch.tensor(
        train[1][:, None] <= np.array(H), dtype=torch.float32, device=c.device
    )
    prev = torch.as_tensor(lag(train[2], step), device=c.device)
    hist = []
    for _ in range(c.epochs):
        net.train()
        for ix in torch.randperm(len(y), generator=rng).to(c.device).split(c.batch):
            opt.zero_grad(set_to_none=True)
            p, h = net(x[ix])
            e = p - y[ix]
            net.regressor.eval()
            clean = net.regressor(h).squeeze(-1)
            net.regressor.train()
            reg = (
                e.square()
                + 0.3 * e.relu().square()
                + (clean - y[ix]).relu().square() * (y[ix] <= 10 / 130)
            )
            z = logits(net.events(h))
            loss = (w[ix] * reg).mean() + 0.5 * F.binary_cross_entropy_with_logits(
                z, target[ix]
            )
            if arm == "consistent":
                net.eval()
                old = logits(net.events(net(x[prev[ix]])[1])).sigmoid()
                net.train()
                loss = loss + penalty(z.sigmoid(), old, prev[ix] != ix)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), c.clip, error_if_nonfinite=True
            )
            opt.step()
        sched.step()
        score = st.validation(st.predict(net, val[0], c), val)[1]
        if not hist or score < min(hist):
            best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        hist.append(score)
    net.load_state_dict(best)
    return net, hist


@torch.no_grad()
def forecast(net, part, c):
    net.eval()
    f = pd.DataFrame(
        dict(bearing=part[2], raw_rul=part[1], rul=st.predict(net, part[0], c))
    )
    if hasattr(net, "events"):
        risks = (
            torch.cat(
                [
                    logits(net.events(net(b.to(c.device))[1])).sigmoid()
                    for b in part[0].split(c.eval_batch)
                ]
            )
            .cpu()
            .numpy()
        )
        if not np.isfinite(risks).all() or (np.diff(risks, axis=1) < 0).any():
            raise ValueError("Invalid event risks")
        for j, h in enumerate(H):
            f[f"p{h}"] = risks[:, j]
    return f


def first(values, thresholds, n, event):
    # Convert each completed trailing window to its least supportive observation.
    result = np.full(len(thresholds), -1)
    if len(values) < n:
        return result
    blocks = np.lib.stride_tricks.sliding_window_view(values, n)
    support = blocks.min(1) if event else -blocks.max(1)
    k = np.searchsorted(
        np.maximum.accumulate(support), thresholds if event else -thresholds
    )
    return np.where(k < len(support), k + n - 1, -1)


def replay(frame, thresholds, n):
    event = "p20" in frame
    for unit, g in frame.groupby("bearing"):
        idx = first(g["p20" if event else "rul"].to_numpy(), thresholds, n, event)
        yield unit, np.r_[g.raw_rul.to_numpy(), -1.0][idx]


def choose(val, n):
    event = "p20" in val
    grid = np.linspace(0, 1 if event else 130, 101)
    leads = np.stack([v for _, v in replay(val, grid, n)])
    timely = ((leads >= 5) & (leads <= 20)).sum(0)
    miss = (leads < 5).sum(0)
    excess = np.maximum(leads - 20, 0).sum(0)
    i = np.lexsort((-grid if event else grid, excess, miss, -timely))[0]
    return float(grid[i])


def evaluate(c, views, step, folder):
    train, val, test = views
    decisions = []
    history = {}
    predictions = []
    for arm in ARMS:
        net, hist = fit(c, train, val, arm, step)
        v = forecast(net, val, c)
        instant = choose(v, 1)
        rules = {
            "instant": (1, instant),
            "persistent": (step + 1, choose(v, step + 1)),
            "same_threshold": (step + 1, instant),
        }
        if arm == "cnn":
            rules["historical"] = (1, 10.0)
        history[arm] = dict(
            validation=hist,
            epoch=int(np.argmin(hist)) + 1,
            parameters=sum(p.numel() for p in net.parameters()),
        )
        f = forecast(net, test, c)
        predictions.extend(
            [v.assign(arm=arm, split="validation"), f.assign(arm=arm, split="test")]
        )
        for policy, (n, t) in rules.items():
            for unit, (lead,) in replay(f, np.array([t]), n):
                g = f[f.bearing == unit]
                y = g.raw_rul.to_numpy()
                rec = dict(
                    bearing=unit,
                    arm=arm,
                    policy=policy,
                    threshold=t,
                    lead=lead,
                    timely=100 * int(5 <= lead <= 20),
                    missed=100 * int(lead < 5),
                    early=100 * int(lead > 20),
                    absent=100 * int(lead < 0),
                    mse=np.mean((g.rul.to_numpy() - y.clip(max=130)) ** 2),
                    immediate=max(y[0] - 20, 0) / 60,
                )
                for r in COSTS:
                    rec[f"cost{r}"] = r * int(lead < 5) + max(lead - 20, 0) / 60
                if arm != "cnn":
                    for h in H:
                        rec[f"brier{h}"] = np.mean(
                            (g[f"p{h}"].to_numpy() - (y <= h)) ** 2
                        )
                decisions.append(rec)
    folder.mkdir(exist_ok=True, parents=True)
    pd.concat(predictions).to_csv(folder / "forecasts.csv.gz", index=False)
    pd.DataFrame(decisions).to_csv(folder / "decisions.csv", index=False)
    st.save(folder / "history.json", history)


def summarize(df, out):
    metrics = [
        "timely",
        "missed",
        "early",
        "absent",
        "immediate",
        *[f"cost{r}" for r in COSTS],
        *[f"brier{h}" for h in H],
    ]
    keys = ["rig", "arm", "policy"]
    means = df.groupby(keys)[metrics].mean()
    means["rmse"] = (
        df.groupby([*keys, "seed"]).mse.mean().pow(0.5).groupby(level=keys).mean()
    )
    for r in COSTS:
        means[f"never{r}"] = r
    means.to_csv(out / "means.csv")
    for key in ["condition", "seed"]:
        df.groupby([*keys, key])[metrics].mean().to_csv(out / (key + ".csv"))
    comparisons = [
        ("consistent.persistent", "cnn.persistent"),
        ("consistent.persistent", "multi.persistent"),
        ("multi.persistent", "cnn.persistent"),
        ("consistent.instant", "cnn.instant"),
        ("consistent.persistent", "cnn.historical"),
    ]
    comparisons.extend(
        (arm + "." + rule, arm + ".instant")
        for arm in ARMS
        for rule in ["same_threshold", "persistent"]
    )
    rows = []
    passed = {}
    for number, rig in enumerate(RIGS):
        rng = np.random.default_rng(701 + number)
        g = df[df.rig == rig].copy()
        g["method"] = g.arm + "." + g.policy
        units = (
            g[["condition", "bearing"]]
            .drop_duplicates()
            .sort_values(["condition", "bearing"])
        )
        ix = np.concatenate(
            [
                rng.choice(np.flatnonzero(units.condition == cond), (10000, n))
                for cond, n in units.groupby("condition").size().items()
            ],
            1,
        )
        seeds = rng.integers(5, size=(10000, 5))
        passed[rig] = True
        for metric in ["timely", "missed", "early", "cost5"]:
            mat = {
                name: sub.pivot(index="bearing", columns="seed", values=metric)
                .loc[units.bearing]
                .to_numpy()
                for name, sub in g.groupby("method")
            }
            for j, (arm, base) in enumerate(comparisons):
                delta = mat[arm] - mat[base]
                assert delta.shape == (len(units), 5) and np.isfinite(delta).all()
                draws = delta[ix[:, :, None], seeds[:, None, :]].mean((1, 2))
                lo, hi = np.percentile(draws, [2.5, 97.5])
                if j == 0 and metric != "cost5":
                    passed[rig] &= bool(lo > 0 if metric == "timely" else hi <= 5)
                rows.append(
                    dict(
                        rig=rig,
                        primary=j == 0,
                        method=arm,
                        control=base,
                        metric=metric,
                        change=delta.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    effects = pd.DataFrame(rows)
    effects.to_csv(out / "effects.csv", index=False)
    verdict = dict(by_rig=passed, joint=all(passed.values()))
    st.save(out / "decision.json", verdict)
    return means, effects, verdict


def verify():
    root = HERE.parents[1]
    lock = HERE / "freeze.sha256"
    for line in lock.read_text().splitlines():
        digest, path = line.split()
        if st.digest((root / path).read_bytes()) != digest:
            raise ValueError("Frozen source mismatch " + path)
    return st.digest(lock.read_bytes())


def smoke(device):
    rng = np.random.default_rng(45)
    for rig, (module, step) in RIGS.items():
        units = pr.UNITS if step == 6 else st.LENGTHS
        fake = {u: rng.normal(size=(55 * step, 14)) for u in units}
        views = parts(fake, 1, step)
        for arm in ARMS:
            c = config(9001, device, 1)
            net, hist = fit(c, *views[:2], arm, step)
            f = forecast(net, views[1], c)
            assert np.isfinite(choose(f, step + 1)) and np.isfinite(hist).all()
        print("Synthetic check passed", rig)


def run(roots, out):
    manifest = dict(
        lock=verify(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        cudnn=torch.backends.cudnn.version(),
    )
    out.mkdir(exist_ok=True, parents=True)
    path = out / "manifest.json"
    if any(out.iterdir()) and (
        not path.exists() or json.loads(path.read_text()) != manifest
    ):
        raise ValueError("Run in a clean output folder or restore matching runtime")
    st.save(path, manifest)
    rows = []
    for rig, (module, step) in RIGS.items():
        folder = out / rig
        folder.mkdir(exist_ok=True)
        data = module.extract(roots[rig], folder)
        for fold in (1, 2, 3):
            views = parts(data, fold, step)
            split = module.split(fold)
            assert all(set(part[2]) == set(ids) for part, ids in zip(views, split))
            st.save(
                folder / f"fold{fold}.json",
                dict(zip(["train", "validation", "test"], split)),
            )
            for seed in module.SEEDS:
                dest = folder / f"{fold}-{seed}"
                done = dest / "complete.json"
                print(rig, fold, seed, "resume" if done.exists() else "fit", flush=True)
                if not done.exists():
                    evaluate(config(seed, "cuda"), views, step, dest)
                hashes = {
                    name: st.digest((dest / name).read_bytes())
                    for name in ["decisions.csv", "forecasts.csv.gz", "history.json"]
                }
                if done.exists() and json.loads(done.read_text()) != hashes:
                    raise ValueError("Damaged saved pair " + str(dest))
                st.save(done, hashes)
                d = pd.read_csv(dest / "decisions.csv")
                assert len(d) == 10 * len(split[2]) and set(d.bearing) == set(split[2])
                rows.append(d.assign(rig=rig, condition=fold, seed=seed))
    df = pd.concat(rows, ignore_index=True)
    assert (
        len(df) == 1600
        and not df.duplicated(["rig", "bearing", "seed", "arm", "policy"]).any()
    )
    df.to_csv(out / "decisions.csv", index=False)
    return summarize(df, out)

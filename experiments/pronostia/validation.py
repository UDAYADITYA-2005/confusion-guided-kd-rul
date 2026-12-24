"""Frozen PRONOSTIA out-of-condition validation."""

import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__:
    from ..xjtu import study as v
else:
    import study as v

HERE = Path(__file__).resolve().parent
REF = json.loads((HERE / "reference.json").read_text())
UNITS = list(REF["bearings"])
SEEDS = list(range(601, 606))
ARMS = [
    "original",
    "candidate",
    "no_aux",
    "relative",
    "balance",
    "risk",
    "tuned",
    "quantile",
]
METRICS = [
    "late_pp",
    "rmse",
    "near_rmse",
    "early_pp",
    "raw_rmse",
    "severe_pp",
    "miss_pp",
    "premature_pp",
]


def verify():
    for line in (HERE / "protocol.sha256").read_text().splitlines():
        h, n = line.split()
        if v.digest((HERE / n).read_bytes()) != h:
            raise ValueError("Protocol mismatch " + n)


def mount(inputs=Path("/kaggle/input")):
    handle = REF["handle"]
    for p in [
        inputs / "datasets" / handle,
        inputs / handle.split("/")[1],
        inputs / handle,
    ]:
        if p.is_dir():
            return p
    try:
        import kagglehub

        return Path(kagglehub.dataset_download(handle))
    except Exception as exc:
        raise RuntimeError("Use Add Input to attach " + handle + " then retry") from exc


def discover(root):
    folders = {}
    for p in root.rglob("Bearing*_*"):
        if p.parent.name not in ("Learning_set", "Full_Test_Set") or not p.is_dir():
            continue
        u = p.name
        if (
            u in folders
            or u not in UNITS
            or REF["bearings"][u]["folder"] != p.parent.name
        ):
            raise ValueError(f"Unexpected full run {p}")
        n = REF["bearings"][u]["count"]
        if {f.name for f in p.glob("acc_*.csv")} != {
            f"acc_{i:05d}.csv" for i in range(1, n + 1)
        }:
            raise ValueError(f"Incomplete acceleration files in {p}")
        folders[u] = p
    if set(folders) != set(UNITS):
        raise ValueError(
            f"Missing complete runs {set(UNITS) - set(folders)}. Attach "
            + REF["handle"]
        )
    return folders


def features(raw):
    x = np.loadtxt(io.BytesIO(raw), delimiter=";" if b";" in raw[:200] else ",")
    if x.shape != (2560, 6) or not np.isfinite(x).all():
        raise ValueError("Expected 2560 rows and six numeric columns")
    x = x[:, 4:6]
    m = x.mean(0)
    s = x.std(0)
    z = (x - m) / s.clip(1e-12)
    return np.stack(
        [
            m,
            s,
            np.sqrt((x * x).mean(0)),
            abs(x).max(0),
            np.ptp(x, axis=0),
            (z**3).mean(0),
            (z**4).mean(0),
        ],
        1,
    ).ravel()


def extract(root, out):
    folders = discover(root)
    data = {}
    hashes = {}
    for u, ref in REF["bearings"].items():
        print("Reading", u, ref["count"], flush=True)
        rows = []
        hashes[u] = []
        for i in range(1, ref["count"] + 1):
            raw = (folders[u] / f"acc_{i:05d}.csv").read_bytes()
            hashes[u].append(v.digest(raw))
            rows.append(features(raw))
        if v.digest("".join(hashes[u]).encode()) != ref["sha256"]:
            raise ValueError(f"{u} differs from reference dataset")
        data[u] = np.array(rows)
    v.save(out / "inputs.json", hashes)
    return data


def split(fold):
    test = [u for u in UNITS if int(u[7]) == fold]
    val = [u for u in UNITS if u not in test and u.endswith("_2")]
    return [u for u in UNITS if u not in test + val], val, test


def minutes(a, relative):
    if len(a) < 180:
        raise ValueError("Need 30 complete minutes")
    m = np.lib.stride_tricks.sliding_window_view(a, 6, axis=0).mean(-1)
    if relative:
        ref = m[:120:6]
        m = np.arcsinh(
            (m - np.median(ref, axis=0)) / np.sqrt((ref**2).mean(0)).clip(1e-8)
        )
    return m


def parts(data, fold, relative):
    ids = split(fold)
    m = {u: minutes(data[u], relative) for u in UNITS}
    train = np.concatenate([m[u] for u in ids[0]])
    mu = train.mean(0)
    sd = train.std(0).clip(1e-8)

    def make(keys):
        xs, ys, units = [], [], []
        for u in keys:
            a = (m[u] - mu) / sd
            x = np.lib.stride_tricks.sliding_window_view(a, 175, axis=0)[
                :, :, ::6
            ].transpose(0, 2, 1)
            xs.append(x)
            ys.extend(np.arange(len(x) - 1, -1, -1) / 6)
            units.extend([u] * len(x))
        return (
            torch.tensor(np.concatenate(xs), dtype=torch.float32),
            np.array(ys),
            np.array(units),
        )

    return tuple(make(k) for k in ids)


def weight(y):
    end = y <= 10
    p = end.mean()
    if not 0 < p < 1:
        raise ValueError("Both stages required")
    return np.where(end, 0.2 / p, 0.8 / (1 - p))


def loss(net, x, y, w, aux):
    p, h = net(x)
    e = p - y
    cost = e.square() + 0.3 * e.relu().square()
    if aux:
        previous_mode = net.regressor.training
        net.regressor.eval()
        clean = net.regressor(h).squeeze(-1)
        net.regressor.train(previous_mode)
        cost = cost + (clean - y).relu().square() * (y <= 10 / 130)
    return (w * cost).mean()


def fit(c, train, val, arm):
    v.set_seed(c.seed)
    rng = torch.Generator().manual_seed(c.seed + 1)
    net = v.model(c, "candidate")
    opt = torch.optim.Adam(net.parameters(), lr=c.lr, weight_decay=c.decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c.epochs, eta_min=c.min_lr)
    x = train[0].to(c.device)
    y = v.target(train).to(c.device)
    w = (
        torch.tensor(weight(train[1]), dtype=torch.float32, device=c.device)
        if arm in ("balance", "candidate", "no_aux")
        else torch.ones_like(y)
    )
    history = []
    for _ in range(c.epochs):
        net.train()
        for ix in torch.randperm(len(y), generator=rng).to(c.device).split(c.batch):
            opt.zero_grad(set_to_none=True)
            loss(net, x[ix], y[ix], w[ix], arm != "no_aux").backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), c.clip, error_if_nonfinite=True
            )
            opt.step()
        sched.step()
        score = v.validation(v.predict(net, val[0], c), val)[1]
        if not history or score < min(history):
            state = {k: a.detach().cpu().clone() for k, a in net.state_dict().items()}
        history.append(score)
    net.load_state_dict(state)
    return net, history


def cell(c, views):
    logs = {}
    models = {}
    start = time.perf_counter()
    raw, rel = views
    for a in ARMS[:5]:
        train, val, _ = rel if a in ("relative", "candidate", "no_aux") else raw
        models[a], logs[a] = fit(c, train, val, a)
    for a in ["risk", "a1", "a2", "q20", "q35", "q50"]:
        models[a], logs[a], _ = v.fit(c, a, *raw[:2], None)
    choices = {
        a: min(options, key=lambda k: min(logs[k]))
        for a, options in [
            ("tuned", ["risk", "a1", "a2"]),
            ("quantile", ["q20", "q35", "q50"]),
        ]
    }
    pred = {}
    for a in ARMS:
        test = rel[2] if a in ("relative", "candidate", "no_aux") else raw[2]
        pred[a] = v.predict(models[choices.get(a, a)], test[0], c).tolist()
    return dict(
        pred=pred,
        seconds=time.perf_counter() - start,
        validation=logs,
        selected=choices,
    )


def metrics(pred, y):
    e = pred - y.clip(max=130)
    near = y <= 10
    hits = np.flatnonzero(pred <= 10)
    lead = y[hits[0]] if len(hits) else -1
    return [
        100 * (e[near] > 10).mean(),
        np.mean(e**2),
        np.mean(e[near] ** 2),
        100 * (e < -10).mean(),
        np.mean((pred - y) ** 2),
        100 * (e[near] > 50).mean(),
        100 * int(lead < 5),
        100 * int(lead > 20),
    ]


def root(a):
    b = a.copy()
    b[..., [1, 2, 4]] = np.sqrt(b[..., [1, 2, 4]])
    return b


def summarize(grid, out):
    if grid.shape != (5, 17, len(ARMS), len(METRICS)) or not np.isfinite(grid).all():
        raise ValueError("Invalid grid")

    def frame(x):
        return pd.DataFrame(x, index=ARMS, columns=METRICS)

    means = root(grid.mean(1))
    table = frame(means.mean(0))
    table.to_csv(out / "means.csv")
    pd.concat({k: frame(row) for k, row in zip(SEEDS, means, strict=True)}).to_csv(
        out / "seeds.csv"
    )
    pd.concat(
        {
            f: frame(
                root(grid[:, [UNITS.index(u) for u in split(f)[2]]].mean(1)).mean(0)
            )
            for f in (1, 2, 3)
        }
    ).to_csv(out / "conditions.csv")
    pd.DataFrame(
        root(grid).reshape(-1, len(METRICS)),
        columns=METRICS,
        index=pd.MultiIndex.from_product(
            [SEEDS, UNITS, ARMS], names=["seed", "bearing", "method"]
        ),
    ).to_csv(out / "per_bearing.csv")
    rng = np.random.default_rng(606)
    u = (
        np.concatenate(
            [rng.multinomial(n, np.ones(n) / n, 10000) for n in (7, 7, 3)], 1
        )
        / 17
    )
    s = rng.multinomial(5, [0.2] * 5, 10000) / 5
    boot = sum(
        root((u @ grid[i].reshape(17, -1)).reshape(10000, len(ARMS), -1))
        * s[:, i, None, None]
        for i in range(5)
    )
    rows = []
    passed = {}
    for j, a in enumerate(ARMS):
        if a == "candidate":
            continue
        lo, hi = np.percentile(boot[:, 1] - boot[:, j], [2.5, 97.5], axis=0)
        passed[a] = bool(hi[0] <= -1 and hi[1] <= 1)
        for k, metric in enumerate(METRICS):
            rows.append(
                dict(
                    control=a,
                    metric=metric,
                    change=table.iloc[1, k] - table.iloc[j, k],
                    low95=lo[k],
                    high95=hi[k],
                )
            )
    effects = pd.DataFrame(rows)
    effects.to_csv(out / "effects.csv", index=False)
    decision = {
        "primary_pass": passed["original"],
        "penalty_pass": passed["no_aux"] if passed["original"] else None,
    }
    v.save(
        out / "summary.json",
        dict(decision=decision, means=table.to_dict("index"), effects=rows),
    )
    return table, effects, decision


def run(root_path, out, device="cuda"):
    verify()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=True)
    data = extract(root_path, out)
    import rul

    paths = (
        [
            HERE / f
            for f in ("validation.py", "config.json", "reference.json", "PROTOCOL.md")
        ]
        + [Path(v.__file__)]
        + [
            Path(rul.__file__).parent / (f + ".py")
            for f in ("config", "data", "models", "reliability", "teachers")
        ]
    )
    manifest = dict(
        dataset=REF["handle"],
        inputs=v.digest((out / "inputs.json").read_bytes()),
        files={p.name: v.digest(p.read_bytes()) for p in paths},
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
        splits={str(i): list(split(i)) for i in (1, 2, 3)},
        seeds=SEEDS,
    )
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Source, data or runtime changed. Use fresh outputs.")
    v.save(path, manifest)
    tag = v.digest(path.read_bytes())
    cfg = json.loads((HERE / "config.json").read_text())
    grid = np.full((5, 17, len(ARMS), len(METRICS)), np.nan)
    frames = []
    for f in (1, 2, 3):
        views = [parts(data, f, b) for b in (False, True)]
        _, y, ids = views[0][2]
        for i, seed in enumerate(SEEDS):
            path = out / f"{f}-{seed}.json"
            key = [tag, f, seed]
            if not path.exists():
                print("Training", f, seed, flush=True)
                c = v.Config(**{**cfg, "device": device, "seed": seed})
                v.save(path, dict(key=key, **cell(c, views)))
            else:
                print("Restoring", f, seed)
            rec = json.loads(path.read_text())
            if rec["key"] != key or set(rec["pred"]) != set(ARMS):
                raise ValueError("Invalid saved cell")
            df = pd.DataFrame(
                dict(
                    seed=seed,
                    condition=f,
                    bearing=ids,
                    record=[
                        len(data[u]) - round(n * 6) for u, n in zip(ids, y, strict=True)
                    ],
                    raw_rul=y,
                )
            )
            for j, a in enumerate(ARMS):
                p = np.array(rec["pred"][a])
                if (
                    p.shape != y.shape
                    or not np.isfinite(p).all()
                    or p.min() < 0
                    or p.max() > 130
                ):
                    raise ValueError("Invalid forecast")
                df[a] = p
                for u in split(f)[2]:
                    mask = ids == u
                    grid[i, UNITS.index(u), j] = metrics(p[mask], y[mask])
            frames.append(df)
    pd.concat(frames).to_csv(out / "predictions.csv", index=False)
    return summarize(grid, out)

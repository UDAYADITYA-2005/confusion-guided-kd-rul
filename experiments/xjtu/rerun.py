"""Exploratory XJTU-SY factorial experiment. Original study remains unchanged."""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__:
    from . import study as v
else:
    import study as v

HERE = Path(__file__).resolve().parent
FACTORS = ["relative", "log", "balance"]
COMBOS = [
    "original",
    "relative",
    "log",
    "relative_log",
    "balance",
    "relative_balance",
    "log_balance",
    "full",
]
ARMS = [
    *COMBOS,
    "full_no_aux",
    "full_selected",
    "capped_log",
    "risk",
    "tuned",
    "quantile",
    "offset",
]


def verify():
    v.verify()
    if (
        v.digest((HERE / "V2.md").read_bytes())
        != (HERE / "v2.sha256").read_text().split()[0]
    ):
        raise ValueError("V2 plan mismatch")


def relative(a):
    ref = a[:20]
    scale = np.sqrt(np.mean(ref**2, axis=0)).clip(1e-8)
    return np.arcsinh((a - np.median(ref, axis=0)) / scale)


def prepare(data, fold):
    return [
        v.windows(data, fold),
        v.windows({k: relative(a) for k, a in data.items()}, fold),
    ]


def diagnose(parts, fold):
    rows = []
    for i, p in enumerate(parts):
        train = p[0][0][:, -1].numpy()
        for split, (x, y, _) in zip(["train", "validation", "test"], p, strict=True):
            last = x[:, -1].numpy()
            delta = abs(last.mean(0) - train.mean(0)) / train.std(0).clip(1e-8)
            rows.append(
                dict(
                    fold=fold,
                    relative=i,
                    split=split,
                    windows=len(y),
                    terminal=int((y <= 10).sum()),
                    median_minutes=float(np.median(y)),
                    above_cap_pct=float((y > 130).mean() * 100),
                    mean_abs_standardized_shift=float(delta.mean()),
                    outside_train_range_pct=float(
                        100 * ((last < train.min(0)) | (last > train.max(0))).mean()
                    ),
                )
            )
    return rows


def encode(y, mode):
    if mode == "linear":
        return y.clip(max=130) / 130
    return np.log1p(y.clip(max=130) if mode == "capped_log" else y) / np.log(131)


def decode(z, mode):
    if not np.isfinite(z).all():
        raise ValueError("Invalid model output")
    if mode == "linear":
        return z.clip(0, 1) * 130
    with np.errstate(over="raise"):
        return np.expm1(z.clip(0, 1 if mode == "capped_log" else None) * np.log(131))


def weights(y):
    end = y <= 10
    p = end.mean()
    if not 0 < p < 1:
        raise ValueError("Both stages required")
    return np.where(end, 0.2 / p, 0.8 / (1 - p))


def scores(pred, part):
    _, y, ids = part
    rows = []
    for key in np.unique(ids):
        mask = ids == key
        a, b = pred[mask], y[mask]
        end = b <= 10
        e = a.clip(max=130) - b.clip(max=130)
        ne = a[end] - b[end]
        rows.append(
            [
                100 * (ne > 10).mean(),
                (e**2).mean(),
                (ne**2).mean(),
                100 * (e < -10).mean(),
                ((a - b) ** 2).mean(),
            ]
        )
    return np.array(rows)


def root(a):
    b = a.copy()
    b[..., [1, 2, 4]] = np.sqrt(b[..., [1, 2, 4]])
    return b


@torch.no_grad()
def forecast(net, x, c, mode):
    net.eval()
    z = torch.cat([net(b.to(c.device))[0] for b in x.split(c.eval_batch)])
    return decode(z.double().cpu().numpy(), mode)


def choose(hist, secondary=False):
    best = min(range(len(hist)), key=lambda i: hist[i][1])
    if not secondary:
        return best
    return min(
        (i for i, r in enumerate(hist) if r[1] <= hist[best][1] + 1),
        key=lambda i: tuple(hist[i][j] for j in (0, 2, 1)),
    )


def train(c, parts, name):
    bits = 7 if name == "full_no_aux" else (COMBOS.index(name) if name in COMBOS else 0)
    mode = "capped_log" if name == "capped_log" else ("log" if bits & 2 else "linear")
    (x, raw, _), val, test = parts[bits & 1]
    v.set_seed(c.seed)
    rng = torch.Generator().manual_seed(c.seed + 1)
    net = v.model(c, "candidate")
    opt = torch.optim.Adam(net.parameters(), lr=c.lr, weight_decay=c.decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c.epochs, eta_min=c.min_lr)
    x = x.to(c.device)
    y = torch.tensor(encode(raw, mode), dtype=torch.float32, device=c.device)
    near = torch.tensor(raw <= 10, device=c.device)
    w = (
        torch.tensor(weights(raw), dtype=torch.float32, device=c.device)
        if bits & 4
        else torch.ones_like(y)
    )
    hist = []
    states = []
    for _ in range(c.epochs):
        net.train()
        for ix in torch.randperm(len(y), generator=rng).to(c.device).split(c.batch):
            opt.zero_grad(set_to_none=True)
            p, h = net(x[ix])
            e = p - y[ix]
            loss = e.square() + c.late_penalty * e.relu().square()
            if name != "full_no_aux":
                net.regressor.eval()
                clean = net.regressor(h).squeeze(-1)
                net.regressor.train()
                loss = loss + near[ix] * (clean - y[ix]).relu().square()
            (w[ix] * loss).mean().backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), c.clip, error_if_nonfinite=True
            )
            opt.step()
        sched.step()
        hist.append(root(scores(forecast(net, val[0], c, mode), val).mean(0)).tolist())
        states.append(
            {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        )
    pred = {}
    epochs = {}
    for arm in [name, "full_selected"] if name == "full" else [name]:
        j = choose(hist, arm == "full_selected")
        net.load_state_dict(states[j])
        pred[arm] = forecast(net, test[0], c, mode).tolist()
        epochs[arm] = j + 1
    return pred, hist, epochs


def cell(c, parts):
    t = time.perf_counter()
    tr, val, test = parts[0]
    models = {}
    logs = {}
    for arm in ["risk", "a1", "a2", "q20", "q35", "q50"]:
        models[arm], logs[arm], p = v.fit(c, arm, tr, val, None)
        if arm == "risk":
            offset = min(
                [0, 2, 5, 10], key=lambda z: v.validation((p - z).clip(0), val)
            )
    selected = {
        a: min(arms, key=lambda k: min(logs[k]))
        for a, arms in [
            ("quantile", ["q20", "q35", "q50"]),
            ("tuned", ["risk", "a1", "a2"]),
        ]
    }
    pred = {
        a: v.predict(models[k], test[0], c).tolist()
        for a, k in {"risk": "risk", **selected}.items()
    }
    pred["offset"] = (np.array(pred["risk"]) - offset).clip(0).tolist()
    epochs = {}
    for arm in [*COMBOS, "full_no_aux", "capped_log"]:
        predictions, logs[arm], chosen = train(c, parts, arm)
        pred.update(predictions)
        epochs.update(chosen)
    return dict(
        pred=pred,
        validation=logs,
        epochs=epochs,
        selected=selected,
        offset=offset,
        seconds=time.perf_counter() - t,
    )


def summarize(grid, out):
    # Axes are seed, unit, method, metric.
    if grid.shape != (5, 15, len(ARMS), 5) or not np.isfinite(grid).all():
        raise ValueError("Invalid study grid")

    def frame(a):
        return pd.DataFrame(a, index=ARMS, columns=v.NAMES)

    seeds = root(grid.mean(1))
    conditions = root(grid.reshape(5, 3, 5, len(ARMS), 5).mean(2)).mean(0)
    for label, a, keys in [
        ("conditions", conditions, [1, 2, 3]),
        ("seeds", seeds, v.SEEDS),
    ]:
        pd.concat({k: frame(row) for k, row in zip(keys, a, strict=True)}).to_csv(
            out / f"{label}.csv"
        )
    means = seeds.mean(0)
    frame(means).to_csv(out / "means.csv")
    rng = np.random.default_rng(506)
    u = np.hstack([rng.multinomial(5, [0.2] * 5, 10000) for _ in range(3)]) / 15
    s = rng.multinomial(5, [0.2] * 5, 10000) / 5
    boot = np.zeros((10000, len(ARMS), 5))
    for i in range(5):
        boot += (
            root((u @ grid[i].reshape(15, -1)).reshape(10000, len(ARMS), 5))
            * s[:, i, None, None]
        )
    rows = []

    def contrast(label, d, b):
        lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
        for j, key in enumerate(v.NAMES):
            rows.append(
                dict(
                    comparison=label, metric=key, change=d[j], low95=lo[j], high95=hi[j]
                )
            )

    for i, a in enumerate(ARMS):
        if i != 7:
            contrast("full minus " + a, means[7] - means[i], boot[:, 7] - boot[:, i])
    for j, k in enumerate(FACTORS):
        sign = np.where(np.arange(8) & (1 << j), 1.0, -1.0) / 4
        contrast(
            k + " average effect",
            sign @ means[:8],
            np.einsum("a,dak->dk", sign, boot[:, :8]),
        )
    for a, b in [
        ("log", "capped_log"),
        ("capped_log", "original"),
        ("full_selected", "full"),
    ]:
        i, j = ARMS.index(a), ARMS.index(b)
        contrast(f"{a} minus {b}", means[i] - means[j], boot[:, i] - boot[:, j])
    effects = pd.DataFrame(rows)
    effects.to_csv(out / "effects.csv", index=False)
    primary = effects[effects.comparison == "full minus original"].set_index("metric")
    decision = bool(
        primary.loc["late_pp", "high95"] <= -1 and primary.loc["rmse", "high95"] <= 1
    )
    v.save(
        out / "summary.json",
        dict(
            exploratory_screen=decision,
            means=frame(means).to_dict("index"),
            effects=rows,
        ),
    )
    return frame(means), effects, decision


def run(root_path, out, device="cuda"):
    verify()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = out / "source"
    source.mkdir(parents=True, exist_ok=True)
    data = v.extract(root_path, source)
    import rul

    paths = [
        HERE / f
        for f in ("rerun.py", "study.py", "V2.md", "config.json", "mirror.json")
    ] + [
        Path(rul.__file__).parent / (f + ".py")
        for f in ("config", "data", "models", "reliability", "teachers")
    ]
    manifest = dict(
        inputs=v.digest((source / "inputs.json").read_bytes()),
        files={p.name: v.digest(p.read_bytes()) for p in paths},
        device=torch.cuda.get_device_name() if device == "cuda" else device,
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        workspace=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
        splits={str(i): list(v.split(i)) for i in (1, 2, 3)},
        seeds=list(v.SEEDS),
    )
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Source, data or runtime changed. Use fresh outputs.")
    v.save(path, manifest)
    tag = v.digest(path.read_bytes())
    cfg = json.loads((HERE / "config.json").read_text())
    grid = np.full((5, 15, len(ARMS), 5), np.nan)
    frames = []
    shifts = []
    for fold in (1, 2, 3):
        parts = prepare(data, fold)
        shifts.extend(diagnose(parts, fold))
        test = parts[0][2]
        for i, seed in enumerate(v.SEEDS):
            path = out / f"{fold}-{seed}.json"
            key = [tag, fold, seed]
            if not path.exists():
                print("Training", fold, seed, flush=True)
                c = v.Config(**{**cfg, "device": device, "seed": seed})
                v.save(path, dict(key=key, **cell(c, parts)))
            else:
                print("Restoring", fold, seed)
            r = json.loads(path.read_text())
            if r["key"] != key or set(r["pred"]) != set(ARMS):
                raise ValueError("Invalid saved cell")
            y, ids = test[1:]
            table = pd.DataFrame(
                dict(
                    seed=seed,
                    condition=fold,
                    bearing=ids,
                    minute=[len(data[u]) - n for u, n in zip(ids, y, strict=True)],
                    raw_rul=y,
                )
            )
            for j, a in enumerate(ARMS):
                p = np.array(r["pred"][a])
                if p.shape != y.shape or not np.isfinite(p).all() or p.min() < 0:
                    raise ValueError("Invalid predictions")
                table[a] = p
                grid[i, 5 * (fold - 1) : 5 * fold, j] = scores(p, test)
            frames.append(table)
    pd.concat(frames).to_csv(out / "predictions.csv", index=False)
    pd.DataFrame(shifts).to_csv(out / "shift.csv", index=False)
    pd.DataFrame(
        root(grid).reshape(-1, 5),
        columns=v.NAMES,
        index=pd.MultiIndex.from_product(
            [v.SEEDS, list(v.LENGTHS), ARMS], names=["seed", "bearing", "method"]
        ),
    ).to_csv(out / "per_bearing.csv")
    return summarize(grid, out)

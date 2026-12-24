"""Locked out-of-condition XJTU-SY study. Run with src on PYTHONPATH."""

import csv
import hashlib
import io
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from rul.config import Config, set_seed
from rul.models import Student, Teacher
from rul.reliability import RiskCalibration, terminal_loss
from rul.teachers import ensemble_predictions, train_teachers

HERE = Path(__file__).resolve().parent
COUNTS = (
    (123, 161, 158, 122, 52),
    (491, 161, 533, 42, 339),
    (2538, 2496, 371, 1515, 114),
)
LENGTHS = {
    f"Bearing{i}_{j}": n
    for i, row in enumerate(COUNTS, 1)
    for j, n in enumerate(row, 1)
}
SEEDS = tuple(range(501, 506))
FITS = [
    "risk",
    "candidate",
    "mse",
    "weighted",
    "symmetric",
    "single",
    "global",
    "lstm",
    "blend-flat",
    "terminal",
    "a1",
    "a2",
    "q20",
    "q35",
    "q50",
]
ARMS = [*FITS[:10], "tuned", "quantile", "offset", "ensemble"]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def verify():
    for line in (HERE / "protocol.sha256").read_text().splitlines():
        h, f = line.split()
        if digest((HERE / f).read_bytes()) != h:
            raise ValueError(f"Protocol mismatch {f}")


def kaggle_root(inputs=Path("/kaggle/input")):
    """Prefer an existing Kaggle mount, otherwise request a native KaggleHub input."""
    handle = json.loads((HERE / "mirror.json").read_text())["handle"]
    slug = handle.split("/")[1]
    for root in (inputs / "datasets" / handle, inputs / slug, inputs / handle):
        if root.is_dir():
            print("Using attached dataset", root)
            return root
    print("Requesting Kaggle dataset", handle, flush=True)
    try:
        import kagglehub

        root = Path(kagglehub.dataset_download(handle))
        if not root.is_dir():
            raise FileNotFoundError(root)
        return root
    except Exception as exc:
        raise RuntimeError(
            f"KaggleHub could not mount {handle}. Enable Internet and retry, "
            f"or choose Add Input, search for {handle}, add that Kaggle dataset "
            "and rerun. No local dataset upload is needed."
        ) from exc


def verify_bearing(unit, hashes, expected):
    # PM-04 hashes the concatenation of hex file digests in numeric minute order.
    if (
        len(hashes) != expected["records"]
        or digest("".join(hashes).encode("ascii")) != expected["sha256"]
    ):
        raise ValueError(
            f"{unit} does not match the reference Kaggle recordings. "
            "Check the input dataset and version before training."
        )


def read_record(raw):
    header = raw.splitlines()[0].decode("utf-8-sig").lower().split(",")
    if len(header) != 2 or "horizontal" not in header[0] or "vertical" not in header[1]:
        raise ValueError("Expected original horizontal and vertical CSV headers")
    x = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=1)
    if x.shape != (32768, 2) or not np.isfinite(x).all():
        raise ValueError("Invalid vibration record")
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


def discover(root):
    folders = {}
    for p in root.rglob("Bearing*_*"):
        if p.name in LENGTHS and p.is_dir():
            if p.name in folders:
                raise ValueError(f"Duplicate {p.name}")
            folders[p.name] = p
    if set(folders) != set(LENGTHS):
        raise ValueError(
            f"Missing folders {sorted(set(LENGTHS) - folders.keys())}. Attach all three extracted XJTU-SY conditions."
        )
    for u, n in LENGTHS.items():
        if {f.name for f in folders[u].glob("*.csv")} != {
            f"{i}.csv" for i in range(1, n + 1)
        }:
            raise ValueError(f"Unexpected file IDs in {u}")
    return folders


def extract(root, out):
    folders = discover(root)
    source = json.loads((HERE / "mirror.json").read_text())
    reference = source["bearings"]
    if {k: v["records"] for k, v in reference.items()} != LENGTHS:
        raise ValueError("Reference counts differ from the frozen protocol")
    data = {}
    hashes = {}
    seen = set()
    for u, n in LENGTHS.items():
        rows = []
        file_hashes = []
        print("Reading", u, n, flush=True)
        for i in range(1, n + 1):
            path = folders[u] / f"{i}.csv"
            raw = path.read_bytes()
            # Keep the raw hashes for resume. The Kaggle reference uses CRLF.
            canonical = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            h = digest(raw)
            file_hashes.append(h if canonical == raw else digest(canonical))
            if h in seen:
                raise ValueError(f"Duplicate recording {path}")
            seen.add(h)
            hashes[f"{u}/{i}.csv"] = h
            rows.append(read_record(raw))
        verify_bearing(u, file_hashes, reference[u])
        data[u] = np.array(rows)
    print("Verified all 15 bearings and 9,216 files against", source["reference"])
    path = out / "inputs.json"
    if path.exists() and json.loads(path.read_text()) != hashes:
        raise ValueError("Input files changed since the previous extraction")
    save(path, hashes)
    return data


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=1))
    tmp.replace(path)


def split(fold):
    test = [u for u in LENGTHS if u.startswith(f"Bearing{fold}_")]
    val = [u for u in LENGTHS if u not in test and u.endswith("_3")]
    return [u for u in LENGTHS if u not in test + val], val, test


def windows(data, fold):
    train, val, test = split(fold)
    pool = np.concatenate([data[u] for u in train])
    mu = pool.mean(0)
    sd = pool.std(0).clip(1e-8)

    def make(keys):
        xs, ys, ids = [], [], []
        for u in keys:
            a = (data[u] - mu) / sd
            x = np.lib.stride_tricks.sliding_window_view(a, 30, axis=0).transpose(
                0, 2, 1
            )
            xs.append(x)
            ys.extend(reversed(range(len(x))))
            ids.extend([u] * len(x))
        return (
            torch.tensor(np.concatenate(xs), dtype=torch.float32),
            np.array(ys),
            np.array(ids),
        )

    return make(train), make(val), make(test)


def metrics(p, y):
    e = p - y.clip(max=130)
    end = y <= 10
    return np.array(
        [
            100 * (e[end] > 10).mean(),
            np.mean(e**2),
            np.mean(e[end] ** 2),
            100 * (e < -10).mean(),
            np.mean((p - y) ** 2),
        ]
    )


def unit_scores(p, part):
    _, y, ids = part
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite forecast")
    return {u: metrics(p[ids == u], y[ids == u]) for u in np.unique(ids)}


def validation(p, part):
    v = np.mean(list(unit_scores(p, part).values()), axis=0)
    return float(v[0]), float(np.sqrt(v[1]))


class Peak(torch.nn.Module):
    # Equivalent to one-bin adaptive max pooling, with deterministic indexed backward.
    def forward(self, x):
        return x.max(dim=-1, keepdim=True).values


def model(c, arm):
    if arm == "lstm":
        return Teacher(14, c.hidden, c.layers, c.dropout).to(c.device)
    net = Student(c)
    for branch in net.branches:
        branch[-2] = Peak()
    return net.to(c.device)


def objective(arm, c, net, x, y, refs, cal, rng):
    p, h = net(x)
    e = p - y
    if arm == "blend-flat":
        return cal.loss(p, y, refs, arm, rng)[0]
    if arm == "weighted":
        return ((3 - 2 * y) * e.square()).mean()
    if arm.startswith("q"):
        q = int(arm[1:]) / 100
        return torch.maximum(-q * e, (1 - q) * e).mean()
    alpha = {"mse": 0, "a1": 1, "a2": 2}.get(arm, c.late_penalty)
    base = (e.square() + alpha * e.relu().square()).mean()
    if arm == "single":
        return base + terminal_loss(c, p, y)
    if arm not in ("candidate", "terminal", "symmetric", "global"):
        return base
    net.regressor.eval()
    clean = net.regressor(h).squeeze(-1)
    net.regressor.train()
    if arm == "symmetric":
        return base + ((clean - y).square() * (y <= 10 / 130)).mean()
    if arm == "global":
        return base + (clean - y).relu().square().mean()
    return base + terminal_loss(c, clean, y, refs if arm == "terminal" else ())


@torch.no_grad()
def predict(net, x, c):
    net.eval()
    return (
        torch.cat([net(b.to(c.device))[0] for b in x.split(c.eval_batch)])
        .clamp(0, 1)
        .double()
        .cpu()
        .numpy()
        * 130
    )


def target(part):
    return torch.tensor(part[1].clip(max=130) / 130, dtype=torch.float32)


def fit(c, arm, train, val, cache):
    set_seed(c.seed)
    rng = torch.Generator().manual_seed(c.seed + 1)
    net = model(c, arm)
    opt = torch.optim.Adam(net.parameters(), lr=c.lr, weight_decay=c.decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c.epochs, eta_min=c.min_lr)
    cal = RiskCalibration(c) if arm == "blend-flat" else None
    x = train[0].to(c.device)
    y = target(train).to(c.device)
    history = []
    best = float("inf")
    for _ in range(c.epochs):
        net.train()
        order = torch.randperm(len(y), generator=rng).to(c.device)
        for ix in order.split(c.batch):
            refs = (
                tuple(cache[:, ix].unbind())
                if arm in ("terminal", "blend-flat")
                else ()
            )
            opt.zero_grad(set_to_none=True)
            loss = objective(arm, c, net, x[ix], y[ix], refs, cal, rng)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), c.clip, error_if_nonfinite=True
            )
            opt.step()
        if cal is not None:
            cal.finish()
        sched.step()
        p = predict(net, val[0], c)
        score = validation(p, val)[1]
        history.append(score)
        if score < best:
            best = score
            state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
            selected = p
    net.load_state_dict(state)
    return net, history, selected


def cell(c, parts):
    train, val, test = parts
    set_seed(c.seed)
    start = time.perf_counter()
    loader = DataLoader(
        TensorDataset(train[0], target(train)),
        batch_size=c.batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(c.seed),
    )
    teacher_log = {}
    teachers = train_teachers(c, loader, (val[0], target(val)), teacher_log)
    cache = ensemble_predictions(teachers, train[0], c.eval_batch).to(c.device)
    elapsed = {"ensemble": time.perf_counter() - start}
    nets = {}
    logs = {}
    validation_preds = {}
    for arm in FITS:
        start = time.perf_counter()
        nets[arm], logs[arm], validation_preds[arm] = fit(c, arm, train, val, cache)
        elapsed[arm] = time.perf_counter() - start

    def choose(options):
        return min(options, key=lambda a: min(logs[a]))

    selected = {
        "tuned": choose(["risk", "a1", "a2"]),
        "quantile": choose(["q20", "q35", "q50"]),
    }
    offset = min(
        [0, 2, 5, 10],
        key=lambda z: validation((validation_preds["risk"] - z).clip(0), val),
    )
    pred = {
        a: predict(nets[selected.get(a, a)], test[0], c)
        for a in ARMS
        if a not in ("offset", "ensemble")
    }
    pred["offset"] = (pred["risk"] - offset).clip(0)
    pred["ensemble"] = (
        ensemble_predictions(teachers, test[0], c.eval_batch)
        .mean(0)
        .clamp(0, 1)
        .double()
        .numpy()
        * 130
    )
    for p in pred.values():
        unit_scores(p, test)
    return {
        "validation": logs,
        "teachers": teacher_log,
        "selected": selected,
        "offset": offset,
        "seconds": elapsed,
        "pred": {k: v.tolist() for k, v in pred.items()},
    }


NAMES = ["late_pp", "rmse", "near_rmse", "early_pp", "raw_rmse"]


def summarize(grid):
    # axes: seed, bearing, method, metric. Resample all arms jointly.
    def root(a):
        b = a.copy()
        b[..., [1, 2, 4]] = np.sqrt(a[..., [1, 2, 4]])
        return b

    if grid.shape != (5, 15, len(ARMS), 5) or not np.isfinite(grid).all():
        raise ValueError("Incomplete study")
    per_seed = root(grid.mean(1))
    per_condition = root(grid.reshape(5, 3, 5, len(ARMS), 5).mean(2)).mean(0)
    rng = np.random.default_rng(506)
    units = np.hstack([rng.multinomial(5, [0.2] * 5, 10000) for _ in range(3)]) / 15
    seeds = rng.multinomial(5, [0.2] * 5, 10000) / 5
    boot = np.zeros((10000, len(ARMS), 5))
    for i in range(5):
        boot += (
            root((units @ grid[i].reshape(15, -1)).reshape(10000, len(ARMS), 5))
            * seeds[:, i, None, None]
        )
    means = per_seed.mean(0)

    def report(arr):
        return {
            a: dict(zip(NAMES, row.tolist(), strict=True))
            for a, row in zip(ARMS, arr, strict=True)
        }

    effects = {}
    candidate = ARMS.index("candidate")
    for j, a in enumerate(ARMS):
        if j == candidate:
            continue
        lo, hi = np.percentile(boot[:, candidate] - boot[:, j], [2.5, 97.5], axis=0)
        effects[a] = {
            k: [float(d), float(low), float(h)]
            for k, d, low, h in zip(
                NAMES, means[candidate] - means[j], lo, hi, strict=True
            )
        }
    passed = effects["risk"]["late_pp"][2] <= -1 and effects["risk"]["rmse"][2] <= 1
    return {
        "passed": passed,
        "means": report(means),
        "candidate_minus_control": effects,
        "seeds": {str(s): report(v) for s, v in zip(SEEDS, per_seed, strict=True)},
        "conditions": {str(i): report(v) for i, v in enumerate(per_condition, 1)},
    }


def analyze(out, data):
    grid = np.full((5, 15, len(ARMS), 5), np.nan)
    with (out / "predictions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "condition", "bearing", "minute", "raw_rul", *ARMS])
        for fold in (1, 2, 3):
            test = windows(data, fold)[2]
            for i, s in enumerate(SEEDS):
                r = json.loads((out / f"{fold}-{s}.json").read_text())
                p = np.column_stack([r["pred"][a] for a in ARMS])
                if (
                    p.shape != (len(test[1]), len(ARMS))
                    or not np.isfinite(p).all()
                    or p.min() < 0
                    or p.max() > 130
                ):
                    raise ValueError("Invalid saved forecasts")
                for u, y, row in zip(test[2], test[1], p, strict=True):
                    w.writerow([s, fold, u, len(data[u]) - y, y, *row])
                for j, a in enumerate(ARMS):
                    for u, v in unit_scores(p[:, j], test).items():
                        grid[i, list(LENGTHS).index(u), j] = v
    result = summarize(grid)
    save(out / "summary.json", result)
    return result


def run(root, out, device="cuda"):
    verify()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a Kaggle GPU")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=True)
    rawdir = out / "source"
    rawdir.mkdir(exist_ok=True)
    data = extract(root, rawdir)
    import rul

    package = Path(rul.__file__).parent
    files = [
        HERE / n for n in ["study.py", "config.json", "PROTOCOL.md", "mirror.json"]
    ] + [
        package / (n + ".py")
        for n in ("config", "data", "models", "reliability", "teachers")
    ]
    manifest = {
        "dataset": json.loads((HERE / "mirror.json").read_text())["handle"],
        "source": {f.name: digest(f.read_bytes()) for f in files},
        "inputs": digest((rawdir / "inputs.json").read_bytes()),
        "seeds": list(SEEDS),
        "splits": {str(i): split(i) for i in [1, 2, 3]},
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    tag = digest(json.dumps(manifest, sort_keys=True).encode())
    path = out / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(
        json.dumps(manifest)
    ):
        raise ValueError("Changed inputs, runtime or code. Use a new output directory.")
    save(path, manifest)
    cfg = json.loads((HERE / "config.json").read_text())
    for fold in (1, 2, 3):
        parts = windows(data, fold)
        for s in SEEDS:
            path = out / f"{fold}-{s}.json"
            key = [tag, fold, s]
            if path.exists():
                if json.loads(path.read_text())["key"] != key:
                    raise ValueError("Mismatched resume file")
                print("Resume", fold, s)
                continue
            print("Training condition", fold, "seed", s, flush=True)
            c = Config(**{**cfg, "device": device, "seed": s})
            save(path, dict(key=key, **cell(c, parts)))
    return analyze(out, data)

"""C-MAPSS windows, split by engine before fitting any transformations."""

from pathlib import Path

import numpy as np
import torch


def read(path: Path) -> np.ndarray:
    """Validate 26 columns and one-based contiguous engine cycles."""
    a = np.loadtxt(path, ndmin=2)
    if a.shape[1] != 26 or not len(a) or not np.isfinite(a).all():
        raise ValueError(f"Invalid C-MAPSS rows in {path}")
    a = a[np.lexsort((a[:, 1], a[:, 0]))]
    if not np.array_equal(
        np.unique(a[:, 0]), np.arange(1, len(np.unique(a[:, 0])) + 1)
    ):
        raise ValueError("Expected consecutive engine IDs from 1")
    for engine in groups(a):
        if not np.array_equal(engine[:, 1], np.arange(1, len(engine) + 1)):
            raise ValueError("Duplicate or missing cycle")
    return a


def groups(a: np.ndarray) -> list[np.ndarray]:
    return np.split(a, np.flatnonzero(np.diff(a[:, 0])) + 1)


def labels(path: Path, count: int) -> np.ndarray:
    y = np.loadtxt(path, ndmin=1)
    if y.shape != (count,) or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Expected one nonnegative RUL per test engine")
    return y


SENSORS = (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)


def normalize(
    train: np.ndarray, test: np.ndarray, ids: np.ndarray, multi: bool
) -> None:
    """Scale retained columns in place per nominal altitude using training engines."""
    cols = np.asarray(SENSORS) + 4
    fit = np.isin(train[:, 0], ids)

    def regime(a: np.ndarray) -> np.ndarray:
        return np.rint(a[:, 2]) if multi else np.zeros(len(a))

    tr, te = regime(train), regime(test)
    for key in np.union1d(tr, te):
        block = train[np.ix_(fit & (tr == key), cols)]
        if not len(block):
            raise ValueError(f"No training observations for regime {key}")
        lo = block.min(0)
        span = np.ptp(block, axis=0)
        for a, keys in ((train, tr), (test, te)):
            ix = np.ix_(keys == key, cols)
            a[ix] = (a[ix] - lo) / np.where(span == 0, 1, span)


def last(x: np.ndarray, w: int) -> np.ndarray:
    """Keep the final w observations, left-padding with the first observed row."""
    return np.pad(x[-w:], ((max(0, w - len(x)), 0), (0, 0)), mode="edge")


def split_ids(n: int, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Partition one-based IDs with a local generator independent of model draws."""
    if n < 2 or not 0 < fraction < 1:
        raise ValueError("Need two engines and a proper training fraction")
    ids = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).numpy() + 1
    cut = max(1, int(n * fraction))
    return ids[:cut], ids[cut:]


def process_data(
    data_dir: str | Path,
    data_id: str,
    win_size: int = 30,
    max_rul: int = 130,
    seed: int = 42,
    fraction: float = 0.9,
) -> tuple[np.ndarray, ...]:
    """Return train/validation/test X [N,T,14], then aligned y [N], train and validation normalized, test in cycles."""
    if win_size < 1 or max_rul <= 0:
        raise ValueError("Positive window and RUL cap required")
    if data_id not in ("FD001", "FD002", "FD003", "FD004"):
        raise ValueError(data_id)
    root = Path(data_dir)
    tr, te = [read(root / f"{part}_{data_id}.txt") for part in ("train", "test")]
    y = labels(root / f"RUL_{data_id}.txt", int(te[-1, 0]))
    train, val = split_ids(int(tr[-1, 0]), fraction, seed)
    normalize(tr, te, train, data_id in ("FD002", "FD004"))
    cols = np.array(SENSORS) + 4
    engines = [e[:, cols].astype(np.float32) for e in groups(tr)]

    def windows(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for i in ids:
            x = engines[i - 1]
            if len(x) < win_size:
                raise ValueError(f"Engine {i} shorter than training window")
            view = np.lib.stride_tricks.sliding_window_view(x, win_size, axis=0)
            xs.append(view.swapaxes(1, 2))
            ys.append(
                np.minimum(np.arange(len(view) - 1, -1, -1, dtype=np.float32), max_rul)
                / max_rul
            )
        return np.concatenate(xs), np.concatenate(ys)

    x1, y1 = windows(train)
    x2, y2 = windows(val)
    x3 = np.stack([last(e[:, cols], win_size) for e in groups(te)]).astype(np.float32)
    return x1, x2, x3, y1, y2, np.minimum(y, max_rul).astype(np.float32)

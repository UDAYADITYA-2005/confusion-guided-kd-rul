import itertools
import math
import os
import random
from dataclasses import dataclass, fields

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed all process RNGs and fail on unsupported deterministic operations."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class Config:
    """Validated protocol. Paths and dataset identity are supplied by the CLI."""

    seed: int = 99
    split_seed: int = 42
    fraction: float = 0.9
    window: int = 30
    cap: int = 130
    device: str = "cpu"
    threads: int = 2
    teachers: int = 20
    k: int = 3
    teacher_epochs: int = 80
    epochs: int = 200
    batch: int = 64
    eval_batch: int = 256
    hidden: int = 32
    layers: int = 5
    student_width: int = 64
    kernel: int = 3
    stride: int = 2
    branches: tuple[tuple[int, int], ...] = ((3, 4), (5, 2), (7, 1))
    dropout: float = 0.5
    teacher_dropout: float | None = None
    teacher_lr: float = 0.001
    teacher_decay: float = 0.01
    diversity: float = 0.5
    lr: float = 0.0001
    min_lr: float = 0.00001
    decay: float = 0.00001
    clip: float = 1.0
    temperature: float = 0.05
    scale: float = 0.3
    eps: float = 1e-6
    std_floor: float = 0.1
    spread: float = 0.01
    sikd_schedule: tuple[tuple[float, ...], ...] = (
        (0.0, 0.1, 0.3, 0.6),
        (0.4, 0.1, 0.3, 0.6),
        (0.8, 0.3, 0.7, 0.0),
        (1.0, 1.0, 0.0, 0.0),
    )
    rl_schedule: tuple[tuple[float, ...], ...] = (
        (0.0, 0.0, 0.5, 0.5),
        (1.0, 0.5, 0.5, 0.0),
    )
    risk_bins: int = 13
    risk_cycles: float = 10.0
    risk_prior: float = 32.0
    imitation: float = 1.0
    late_penalty: float = 0.3
    q_width: int = 64
    q_lr: float = 0.0001
    gamma: float = 0.9
    retention: float = 0.999
    replay: int = 10000
    replay_batch: int = 32
    explore: float = 0.3
    explore_min: float = 0.05
    explore_decay: float = 0.003
    reward_scale: float = 4.0

    def __post_init__(self) -> None:
        if self.teacher_dropout is not None and not 0 <= self.teacher_dropout < 1:
            raise ValueError("Invalid teacher dropout")
        for f in fields(self):
            v = getattr(self, f.name)
            if f.type is int and (
                type(v) is not int or v < (0 if "seed" in f.name else 1)
            ):
                raise ValueError(f.name)
            if f.type is float and (not math.isfinite(v) or v < 0):
                raise ValueError(f.name)
        if (
            self.k > self.teachers
            or not 0 < self.fraction < 1
            or max(self.diversity, self.dropout, self.retention) >= 1
            or self.gamma > 1
            or not self.explore_min <= self.explore <= 1
        ):
            raise ValueError("Invalid ensemble or probability")
        if (
            min(
                self.clip,
                self.scale,
                self.temperature,
                self.eps,
                self.std_floor,
                self.lr,
                self.teacher_lr,
                self.q_lr,
            )
            <= 0
            or self.min_lr > self.lr
        ):
            raise ValueError("Invalid optimization settings")
        if self.risk_prior <= 0 or self.risk_cycles <= 0:
            raise ValueError("Positive reliability threshold and prior required")
        if not self.branches or any(
            type(k) is not int or type(d) is not int or min(k, d) < 1
            for k, d in self.branches
        ):
            raise ValueError("Invalid CNN branches")
        for schedule in (self.sikd_schedule, self.rl_schedule):
            if (
                not schedule
                or schedule[0][0] != 0
                or schedule[-1][0] != 1
                or any(a[0] >= b[0] for a, b in itertools.pairwise(schedule))
            ):
                raise ValueError("Schedule must span [0,1]")
            for row in schedule:
                if (
                    len(row) != 4
                    or not all(math.isfinite(x) and x >= 0 for x in row)
                    or not math.isclose(sum(row[1:]), 1)
                ):
                    raise ValueError("Expected progress plus three convex weights")

"""Training-only, reliability-aware scalar distillation for capped RUL."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .config import Config

TRANSFER = ("blend", "blend-flat")
VARIANTS = ("reliable", "ra-shuffled", "ra-unfiltered", "ra-symmetric", "ra")


@dataclass(frozen=True)
class Guidance:
    """One detached scalar per example, in normalized prediction units."""

    target: Tensor
    trust: Tensor
    confusion: Tensor
    event: Tensor


class RiskCalibration:
    """Estimate P(large student error | student-teacher gap) using the last epoch.

    Bin counts collected in one epoch cannot affect its own predictions. Empty
    bins revert to the previous epoch's base rate. Epoch one uses a flat prior.
    """

    def __init__(self, c: Config) -> None:
        self.c = c
        self.rate = torch.tensor(0.5, device=c.device)
        self.probabilities = self.rate.repeat(c.risk_bins)
        self.counts = torch.zeros(c.risk_bins, device=c.device)
        self.errors = torch.zeros_like(self.counts)

    @torch.no_grad()
    def finish(self) -> None:
        if self.counts.sum() <= 0:
            raise ValueError("Empty calibration epoch")
        self.rate = self.errors.sum() / self.counts.sum()
        self.probabilities = (self.errors + self.c.risk_prior * self.rate) / (
            self.counts + self.c.risk_prior
        )
        self.counts.zero_()
        self.errors.zero_()

    @torch.no_grad()
    def observe(
        self,
        pred: Tensor,
        y: Tensor,
        teachers: tuple[Tensor, ...],
        *,
        ensemble: bool = False,
    ) -> Guidance:
        """Use training labels for admission and future calibration only."""
        if (
            pred.ndim != 1
            or pred.shape != y.shape
            or not len(pred)
            or not teachers
            or any(t.shape != y.shape for t in teachers)
        ):
            raise ValueError("Expected aligned, nonempty RUL vectors")
        s = pred.clamp(0, 1)
        t = torch.stack(teachers).clamp(0, 1)
        center = torch.stack(teachers).mean(0).clamp(0, 1) if ensemble else t.mean(0)
        gap = (s - center).abs()
        bins = (gap * self.c.risk_bins).long().clamp(0, self.c.risk_bins - 1)
        prob = self.probabilities[bins]
        tolerance = self.c.risk_cycles / self.c.cap
        student_error = (s - y).abs()
        event = (student_error > tolerance).float()
        # Use a small indicator matrix instead of nondeterministic CUDA scatter.
        membership = (
            bins[:, None] == torch.arange(self.c.risk_bins, device=pred.device)
        ).float()
        self.counts += membership.sum(0)
        self.errors += (membership * event[:, None]).sum(0)
        if ensemble:
            # Bound the influence of a poor ensemble without rejecting hard windows.
            residual = center - y
            trust = tolerance / residual.abs().clamp_min(tolerance)
            return Guidance(center, trust, prob, event)
        error = (t - y).abs()
        quality = (1 - error / tolerance).clamp_min(0) * (error < student_error)
        mass = quality.sum(0)
        target = torch.where(
            mass > 0, (quality * t).sum(0) / torch.where(mass > 0, mass, 1.0), y
        )
        return Guidance(target, quality.amax(0), prob, event)

    def loss(
        self,
        pred: Tensor,
        y: Tensor,
        teachers: tuple[Tensor, ...],
        method: str,
        generator: torch.Generator,
    ) -> tuple[Tensor, Tensor]:
        """Return training loss and detached per-sample diagnostics [B,6]."""
        if method not in (*VARIANTS, *TRANSFER):
            raise ValueError(method)
        g = self.observe(pred, y, teachers, ensemble=method in TRANSFER)
        target = g.target
        gate = g.trust * g.confusion
        if method in TRANSFER:
            # A nonzero floor retains smoothing even at small student-teacher gaps.
            gate = g.trust * (1 + g.confusion) / 2
        if method in ("reliable", "blend-flat"):
            # Keep total imitation weight fixed on this batch, remove its
            # assignment by confusion. Reliability retains its relative weights.
            gate = g.trust * (gate.sum() / g.trust.sum().clamp_min(self.c.eps))
        elif method == "ra-shuffled":
            order = torch.randperm(len(y), generator=generator).to(y.device)
            gate = g.trust * g.confusion[order]
        elif method == "ra-unfiltered":
            target = torch.stack(teachers).detach().clamp(0, 1).mean(0)
            gate = g.confusion
        err = pred - y
        extra = 0.0 if method == "ra-symmetric" else self.c.late_penalty
        supervised = err.square() + extra * err.relu().square()
        strength = self.c.imitation * gate
        loss = (supervised + strength * (pred - target).square()).mean() / (
            1 + strength.mean()
        )
        if method in TRANSFER:
            # Shift the quadratic target while keeping late risk tied to truth.
            share = self.c.imitation / (1 + self.c.imitation)
            mixed = y + share * gate * (target - y)
            loss = ((pred - mixed).square() + extra * err.relu().square()).mean()
        stats = torch.stack(
            (
                g.confusion,
                g.event,
                (g.confusion - g.event).square(),
                (self.rate - g.event).square(),
                (g.trust > 0).float(),
                gate,
            ),
            dim=1,
        )
        return loss, stats

    def summarize(self, rows: list[Tensor]) -> dict[str, float]:
        """Brier scores are pre-update training diagnostics, not test calibration."""
        names = (
            "risk_probability",
            "event_rate",
            "brier",
            "prior_brier",
            "eligible",
            "gate_mean",
        )
        values = torch.cat(rows).mean(0).tolist()
        self.finish()
        return dict(zip(names, values, strict=True))


DIRECTIONAL = ("directional", "directional-flat")


@torch.no_grad()
def downward_shift(
    c: Config, student: Tensor, y: Tensor, teachers: tuple[Tensor, ...], method: str
) -> Tensor:
    """Bounded, detached shift in normalized units. Positive means subtract."""
    if (
        method not in DIRECTIONAL
        or not teachers
        or student.ndim != 1
        or student.shape != y.shape
        or any(t.shape != y.shape for t in teachers)
    ):
        raise ValueError("Expected aligned predictions and a directional method")
    center = torch.stack(teachers).mean(0).clamp(0, 1)
    tolerance = c.risk_cycles / c.cap
    available = (y - center).clamp(0, tolerance)
    # A continuous signed disagreement, independent of epoch-level bin counts.
    gate = ((student.clamp(0, 1) - center) / tolerance).clamp(0, 1)
    if method == "directional-flat":
        # Match total target shift given identical model states and windows.
        total = available.sum()
        gate = (gate * available).sum() / torch.where(total > 0, total, 1.0)
    return (c.imitation / (1 + c.imitation)) * available * gate


def terminal_loss(
    c: Config, clean: Tensor, y: Tensor, teachers: tuple[Tensor, ...] = ()
) -> Tensor:
    """One-sided auxiliary loss for labeled training windows close to failure.

    With no teachers, use the label-only control. A helpful teacher can be
    above truth. A teacher outside the late tolerance cannot guide the student.
    """
    if (
        clean.ndim != 1
        or y.shape != clean.shape
        or any(t.shape != y.shape for t in teachers)
    ):
        raise ValueError("Expected aligned RUL vectors")
    limit = c.risk_cycles / c.cap
    with torch.no_grad():
        active = y <= limit
        target = y
        if teachers:
            teacher = torch.stack(teachers).mean(0).clamp(0, 1)
            active = active & ((teacher - y) <= limit)
            target = torch.maximum(teacher, y)
    return c.imitation * ((clean - target).relu().square() * active).mean()

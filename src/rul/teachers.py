"""Negative correlation ensemble learning."""

import logging

import torch
from torch.utils.data import DataLoader

from .config import Config
from .data import SENSORS
from .models import Teacher


@torch.no_grad()
def ensemble_predictions(
    teachers: list[Teacher], x: torch.Tensor, batch: int
) -> torch.Tensor:
    """Return unclipped [teachers, windows] predictions on CPU in normalized units."""
    device = next(teachers[0].parameters()).device
    for teacher in teachers:
        teacher.eval()
    return torch.cat(
        [
            torch.stack([t(chunk)[0] for t in teachers]).cpu()
            for chunk in (b.to(device) for b in x.split(batch))
        ],
        dim=1,
    )


def train_teachers(
    c: Config,
    loader: DataLoader,
    validation: tuple[torch.Tensor, torch.Tensor] | None = None,
    history: dict[str, list[float]] | None = None,
) -> list[Teacher]:
    """Train on normalized [B] targets with a shared ensemble mean per batch."""
    dropout = c.dropout if c.teacher_dropout is None else c.teacher_dropout
    best = float("inf")
    checkpoint = None
    teachers = [
        Teacher(len(SENSORS), c.hidden, c.layers, dropout).to(c.device)
        for _ in range(c.teachers)
    ]
    optimizer = torch.optim.AdamW(
        [p for t in teachers for p in t.parameters()],
        lr=c.teacher_lr,
        weight_decay=c.teacher_decay,
    )
    for epoch in range(c.teacher_epochs):
        for teacher in teachers:
            teacher.train()
        for x, y in loader:
            x, y = x.to(c.device), y.to(c.device)
            optimizer.zero_grad(set_to_none=True)
            predictions = torch.stack([t(x)[0] for t in teachers])
            loss = (
                (
                    (predictions - y) ** 2
                    - c.diversity * (predictions - predictions.mean(0)) ** 2
                )
                .sum(0)
                .mean()
            )
            loss.backward()
            for t in teachers:
                torch.nn.utils.clip_grad_norm_(
                    t.parameters(), c.clip, error_if_nonfinite=True
                )
            optimizer.step()
        if validation is not None:
            vx, vy = validation
            outputs = ensemble_predictions(teachers, vx, c.eval_batch)
            residual = (outputs.mean(0).clamp(0, 1) - vy) * c.cap
            val = residual.double().square().mean().sqrt().item()
            if not torch.isfinite(residual).all():
                raise ValueError("Nonfinite teacher predictions")
            if history is not None:
                history.setdefault("teacher_val_rmse", []).append(val)
                history.setdefault("teacher_bias", []).append(float(residual.mean()))
                history.setdefault("teacher_spread", []).append(
                    float(outputs.std(0, unbiased=False).mean() * c.cap)
                )
            if val < best:
                best = val
                checkpoint = [
                    {k: v.detach().cpu().clone() for k, v in t.state_dict().items()}
                    for t in teachers
                ]
            logging.getLogger(__name__).info(
                "stage=teacher epoch=%d val_rmse=%.5f", epoch + 1, val
            )
    if checkpoint is not None:
        for t, state in zip(teachers, checkpoint, strict=True):
            t.load_state_dict(state)
    return [t.eval().requires_grad_(False) for t in teachers]

"""Rebuild the README figure directly from the published regression tables."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
rigs = ["XJTU", "PRONOSTIA"]
labels = ["XJTU-SY", "PRONOSTIA"]
tables = [pd.read_csv(OUT / "regression" / f"{r}_means.csv", index_col=0) for r in rigs]
fig, (error, alerts) = plt.subplots(1, 2, figsize=(11, 3.45))
fig.subplots_adjust(left=0.13, right=0.97, top=0.76, bottom=0.24, wspace=0.47)
y = np.array([1, 0])
for arm, offset, color, label in [
    ("original", 0.17, "#51657b", "Original CNN"),
    ("candidate", -0.17, "#00766a", "Relative + balanced CNN"),
]:
    values = [df.loc[arm, "near_rmse"] for df in tables]
    bars = error.barh(y + offset, values, 0.29, color=color, label=label)
    error.bar_label(bars, fmt="%.1f", padding=4, fontsize=10)

error.set_xlim(0, 110)
error.set_title("Final 10 minutes", loc="left", weight="bold", pad=29)
error.text(0, 1.055, "RMSE in minutes  ·  lower is better", transform=error.transAxes)
leads = [
    pd.read_csv(OUT / "regression" / f"{r}_lead_minutes.csv").candidate for r in rigs
]
left = np.zeros(2)
for label, color, rule in [
    ("Timely", "#00766a", lambda x: x.between(5, 20)),
    ("Early", "#cc7925", lambda x: x > 20),
    ("Missed", "#51657b", lambda x: x < 5),
]:
    sizes = np.array([rule(x).mean() for x in leads]) * 100
    alerts.barh(y, sizes, 0.39, left=left, color=color, label=label)
    left += sizes
np.testing.assert_allclose(left, 100)
for pos, values in zip(y, leads):
    alerts.text(
        0,
        pos + 0.26,
        f"{values.between(5, 20).sum()} of {len(values)} timely",
        weight="bold",
    )
alerts.set_ylim(-0.47, 1.61)
alerts.set_xlim(0, 100)
alerts.set_title("First maintenance warning", loc="left", weight="bold", pad=29)
alerts.text(
    0,
    1.055,
    "Relative + balanced CNN  ·  share of replays (%)",
    transform=alerts.transAxes,
)
for ax in [error, alerts]:
    ax.set_yticks(y, labels)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e5ebef")
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.19),
        ncol=3,
        frameon=False,
        handlelength=1.2,
        columnspacing=1.2,
        borderaxespad=0,
    )
fig.savefig(OUT / "bearing-results.png", dpi=160)

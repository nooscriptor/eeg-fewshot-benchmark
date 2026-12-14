#!/usr/bin/env python3
"""Step 6: summary figure for the task suite, built only from the CSVs of script 05."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
MODELS = {
    "universal_brain": ("Universal Brain (768-d)", "#1f5aa6", "o"),
    "classic_psd": ("Welch PSD, 62 ch × 5 bands", "#c94c24", "s"),
    "global_bandpower": ("5 scalp-average band powers", "#1baf7a", "D"),
    "nuisance": ("No EEG: order, age, sex, n windows", "#8a8a8a", "X"),
}
CONTEXTS = {
    "high_vs_low_bdi_outside": ("High vs low BDI, different periods (n=77)", "#8a8a8a", "X"),
    "high_vs_low_bdi_concurrent": ("High vs low BDI, same period (n=44)", "#4a3aa7", "o"),
    "late_vs_early_controls": ("Late vs early, low-BDI only (n=75)", "#b07a00", "s"),
}


def _rows(summary: pd.DataFrame, transfer: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    full = summary[summary["n_train"].astype(str) == "full"].rename(
        columns={"auroc_ci_low": "ci_low", "auroc_ci_high": "ci_high"}
    )
    out_in = transfer[transfer["direction"] == "outside_to_concurrent"]
    return [
        ("BDI, all subjects\n(order-confounded)", full[full["task"] == "bdi_full_cohort"]),
        ("BDI, same period\n(CV, n=44)", full[full["task"] == "bdi_concurrent"]),
        ("BDI, unseen period\n(train 77 → test 44)", out_in),
        ("Negative control:\nperiod in low-BDI", full[full["task"] == "period_in_controls"]),
        ("Positive control:\nsex", full[full["task"] == "sex"]),
    ]


def _interval(ax: Axes, d: pd.Series, value: str, y: float, color: str, marker: str) -> None:
    ax.plot([d["ci_low"], d["ci_high"]], [y, y], color=color, lw=2, solid_capstyle="round")
    ax.plot(d[value], y, marker, color=color, ms=8, mec="white", mew=1.2)


def _style(ax: Axes, labels: list[str], reference: float, title: str, xlabel: str) -> None:
    ax.axvline(reference, color=MUTED, lw=1, zorder=0)
    ax.set_yticks(range(len(labels)), labels, color=INK, fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=Path("results/ds003478/task_suite"))
    args = parser.parse_args()
    summary, transfer, bands = (
        pd.read_csv(args.dir / f"{n}.csv") for n in ("summary", "context_transfer", "band_effects")
    )

    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 6), width_ratios=[1.25, 1])
    rows = _rows(summary, transfer)
    for style_map, ax in ((MODELS, left), (CONTEXTS, right)):
        for label, color, marker in style_map.values():
            ax.plot([], [], marker, color=color, ms=8, mec="white", label=label)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.45, -0.12), ncols=2, frameon=False, fontsize=8.5
        )
    for i, (_, df) in enumerate(rows):
        indexed = df.set_index("representation")
        for (key, (_, color, marker)), off in zip(
            MODELS.items(), np.linspace(-0.27, 0.27, 4), strict=True
        ):
            _interval(left, indexed.loc[key], "auroc", i + off, color, marker)
    names = ["delta", "theta", "alpha", "beta", "gamma"]
    for (key, (_, color, marker)), off in zip(
        CONTEXTS.items(), np.linspace(-0.2, 0.2, 3), strict=True
    ):
        sub = bands[bands["contrast"] == key].set_index("band")
        for i, band in enumerate(names):
            _interval(right, sub.loc[band], "d", i + off, color, marker)

    _style(
        left,
        [r[0] for r in rows],
        0.5,
        "Does the EEG beat knowing nothing but logistics?",
        "AUROC, 95% CI (line = chance)",
    )
    left.set_xlim(0.2, 1.0)
    _style(
        right,
        names,
        0.0,
        "Alpha and delta shift with recording period",
        "Cohen's d of relative band power, 95% CI",
    )
    fig.tight_layout()
    out = args.dir / "task_suite.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()

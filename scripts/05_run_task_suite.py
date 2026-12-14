#!/usr/bin/env python3
"""Step 5: task suite with naive floors, an independent reference and controls.

Evaluation design adapted from CZI cz-benchmarks (task-based, several probes, every task ships a
baseline) and the Virtual Cell Challenge 2025/2026 (multiple metrics, scores anchored between a
naive predictor and an independent measurement, evaluation in unseen contexts).

Runs on the cached feature bank only: no EEG download and no GPU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from eeg_bench.biology import bootstrap_effect, effect_replication, fingerprint_scores
from eeg_bench.eval_fewshot import nadeau_bengio_paired_ttest
from eeg_bench.metrics import (
    METRICS,
    RANKING_METRICS,
    anchored_score,
    bootstrap_transfer_auroc,
    nb_mean_ci,
)
from eeg_bench.representations import global_bandpower, split_half_means
from eeg_bench.suite import Task, run_cv_task, run_transfer_task

FUSION = ("hybrid_ub_psd", ("universal_brain", "classic_psd"))
PAIRS = [
    ("universal_brain", "classic_psd"),
    ("universal_brain", "global_bandpower"),
    ("universal_brain", "nuisance"),
    ("classic_psd", "nuisance"),
    ("hybrid_ub_psd", "classic_psd"),
]


@dataclass(frozen=True)
class Bank:
    subject_ids: np.ndarray
    y: np.ndarray
    order: np.ndarray
    sex: np.ndarray
    in_window: np.ndarray
    reps: dict[str, np.ndarray]
    stai: np.ndarray


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    root = Path("outputs/kaggle_final")
    p.add_argument("--bank-dir", type=Path, default=root / "outputs/ds003478")
    p.add_argument(
        "--participants-tsv", type=Path, default=root / "cache/ds003478/participants.tsv"
    )
    p.add_argument("--config", type=Path, default=Path("configs/ds003478.yaml"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ds003478/task_suite"))
    return p.parse_args()


def load_bank(bank_dir: Path, tsv_path: Path, bands: list[str]) -> Bank:
    with np.load(bank_dir / "feature_bank.npz", allow_pickle=False) as b:
        sids, y = b["subject_ids"], b["labels"].astype(np.int64)
        X_ub, X_psd = b["X_ub_mean"], b["X_classic_mean"]
        names, n_windows = b["classic_feature_names"], b["n_windows"]
    meta = pd.read_csv(tsv_path, sep="\t", na_values=["n/a", "N/A", "NA", ""])
    meta = meta.set_index("participant_id").loc[sids]
    order = meta["Original_ID"].to_numpy(dtype=np.float64)
    nuisance = np.column_stack(
        [order, meta["age"].to_numpy(float), meta["sex"].to_numpy(float), n_windows]
    )
    reps = {
        "nuisance": nuisance,
        "global_bandpower": global_bandpower(X_psd, names, bands),
        "classic_psd": X_psd,
        "universal_brain": X_ub,
    }
    window = (order >= order[y == 1].min()) & (order <= order[y == 0].max())
    return Bank(
        subject_ids=sids,
        y=y,
        order=order,
        sex=(meta["sex"].to_numpy(float) == 2).astype(np.int64),
        in_window=window,
        reps=reps,
        stai=meta[["STAI"]].to_numpy(dtype=np.float64),
    )


def build_tasks(bank: Bank) -> list[Task]:
    everyone = np.arange(len(bank.y))
    window = np.flatnonzero(bank.in_window)
    controls = np.flatnonzero(bank.y == 0)
    late = (bank.order[controls] > np.median(bank.order[controls])).astype(np.int64)
    return [
        Task("bdi_full_cohort", "High vs low BDI, all subjects", "clinical", everyone, bank.y),
        Task(
            "bdi_concurrent",
            "High vs low BDI, subjects recruited in the same period",
            "clinical",
            window,
            bank.y[window],
        ),
        Task(
            "period_in_controls",
            "Early vs late recording among low-BDI controls",
            "negative_control",
            controls,
            late,
        ),
        Task("sex", "Participant sex", "positive_control", everyone, bank.sex),
    ]


def reps_for(task: Task, bank: Bank) -> dict[str, np.ndarray]:
    """Drop nuisance columns that define the label; add the STAI reference on clinical tasks."""
    order, age, sex, n_windows = bank.reps["nuisance"].T
    nuisance = {
        "period_in_controls": np.column_stack([age, sex, n_windows]),
        "sex": np.column_stack([order, age, n_windows]),
    }.get(task.name, bank.reps["nuisance"])
    reps = {**bank.reps, "nuisance": nuisance}
    return {**reps, "stai_reference": bank.stai} if task.role == "clinical" else reps


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics, NB-corrected AUROC interval and anchored AUROC per representation."""
    rows = []
    for (task, n_train, rep), g in raw.groupby(["task", "n_train_label", "representation"]):
        ratio = float(g["n_test"].mean() / g["n_train"].mean())
        lo, hi = nb_mean_ci(g["auroc"].to_numpy(), ratio)
        means = {m: float(g[m].mean()) for m in RANKING_METRICS}
        rows.append(
            {
                "task": task,
                "n_train": n_train,
                "representation": rep,
                **means,
                "auroc_sd": float(g["auroc"].std(ddof=1)),
                "auroc_ci_low": lo,
                "auroc_ci_high": hi,
            }
        )
    df = pd.DataFrame(rows)
    return pd.concat([add_anchors(g) for _, g in df.groupby(["task", "n_train"])])


def summarize_calibrated(raw: pd.DataFrame) -> pd.DataFrame:
    """All metrics for probes whose C was selected by log-loss (valid probabilities)."""
    rows = []
    for (task, rep), g in raw.groupby(["task", "representation"]):
        lo, hi = nb_mean_ci(g["auroc"].to_numpy(), float(g["n_test"].mean() / g["n_train"].mean()))
        means = {m: float(g[m].mean()) for m in METRICS}
        ci = {"auroc_ci_low": lo, "auroc_ci_high": hi}
        rows.append({"task": task, "representation": rep, **means, **ci})
    return pd.DataFrame(rows)


def add_anchors(group: pd.DataFrame) -> pd.DataFrame:
    """Anchor AUROC between max(0.5, nuisance) = 0 and STAI = 1."""
    auroc = group.set_index("representation")["auroc"]
    floor = max(0.5, auroc["nuisance"])
    ceiling = auroc.get("stai_reference", np.nan)
    return group.assign(
        floor_auroc=floor,
        ceiling_auroc=ceiling,
        anchored_auroc=[anchored_score(a, floor, ceiling) for a in group["auroc"]],
    )


def paired_tests(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, n_train), g in raw.groupby(["task", "n_train_label"]):
        ratio = float(g["n_test"].mean() / g["n_train"].mean())
        piv = g.pivot(index="split_id", columns="representation", values="auroc")
        for a, b in PAIRS:
            diff = (piv[a] - piv[b]).to_numpy()
            _, p = nadeau_bengio_paired_ttest(piv[a].to_numpy(), piv[b].to_numpy(), ratio)
            lo, hi = nb_mean_ci(diff, ratio)
            rows.append(
                {
                    "task": task,
                    "n_train": n_train,
                    "a": a,
                    "b": b,
                    "delta_auroc": float(diff.mean()),
                    "ci_low": lo,
                    "ci_high": hi,
                    "nb_p": p,
                }
            )
    return pd.DataFrame(rows)


def run_transfer(
    task: Task, bank: Bank, c_grid: list[float]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    inside, outside = np.flatnonzero(bank.in_window), np.flatnonzero(~bank.in_window)
    aurocs, deltas, probes = [], [], []
    eeg = {k: X for k, X in bank.reps.items() if k != "nuisance"}
    for name, train, test in [
        ("outside_to_concurrent", outside, inside),
        ("concurrent_to_outside", inside, outside),
    ]:
        out = run_transfer_task(task, reps_for(task, bank), train, test, c_grid, fusion=FUSION)
        boot = bootstrap_transfer_auroc(out["y"], out["prob"], PAIRS)
        size = {"direction": name, "n_train": len(train), "n_test": len(test)}
        aurocs += [{**size, "representation": k, **v} for k, v in boot["auroc"].items()]
        deltas += [{**size, "a": a, "b": b, **v} for (a, b), v in boot["delta"].items()]
        for probe in ("logreg", "knn", "rf"):
            out = run_transfer_task(task, eeg, train, test, c_grid, probe=probe)
            scores = {k: float(roc_auc_score(out["y"], p)) for k, p in out["prob"].items()}
            probes.append({"direction": name, "probe": probe, **scores})
    return pd.DataFrame(aurocs), pd.DataFrame(deltas), pd.DataFrame(probes)


def band_effects(bank: Bank, bands: list[str]) -> pd.DataFrame:
    """Scalp-average band effects per recruitment context, next to pure period drift."""
    controls = bank.y == 0
    late = (bank.order > np.median(bank.order[controls])).astype(np.int64)
    everyone = np.ones(len(bank.y), dtype=bool)
    contrasts = {
        "high_vs_low_bdi_full": (everyone, bank.y),
        "high_vs_low_bdi_outside": (~bank.in_window, bank.y),
        "high_vs_low_bdi_concurrent": (bank.in_window, bank.y),
        "late_vs_early_controls": (controls, late),
    }
    X = bank.reps["global_bandpower"]
    return pd.DataFrame(
        [
            {"contrast": c, "band": band, "n": int(m.sum()), **bootstrap_effect(X[m, j], lab[m])}
            for c, (m, lab) in contrasts.items()
            for j, band in enumerate(bands)
        ]
    )


def run_biology(bank: Bank, bank_dir: Path, bands: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    eeg = ["global_bandpower", "classic_psd", "universal_brain"]
    effects = [
        {
            "representation": k,
            "n_features": bank.reps[k].shape[1],
            **effect_replication(bank.reps[k], bank.y, ~bank.in_window),
        }
        for k in eeg[1:]  # a 5-value map is too short to correlate meaningfully
    ]
    halves: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"classic_psd": [], "ub": []}
    for sid in bank.subject_ids:
        with np.load(bank_dir / "per_subject" / f"{sid}.npz", allow_pickle=False) as d:
            halves["classic_psd"].append(split_half_means(d["classic_epochs"]))
            halves["ub"].append(split_half_means(d["ub_epochs"]))
            names = d["classic_feature_names"]
    psd = tuple(np.stack(h) for h in zip(*halves["classic_psd"], strict=True))
    ub = tuple(np.stack(h) for h in zip(*halves["ub"], strict=True))
    pairs = {
        "global_bandpower": tuple(global_bandpower(h, names, bands) for h in psd),
        "classic_psd": psd,
        "universal_brain": ub,
    }
    prints = [
        {"representation": k, **{m: float(v.mean()) for m, v in fingerprint_scores(a, b).items()}}
        for k, (a, b) in pairs.items()
    ]
    return pd.DataFrame(effects), pd.DataFrame(prints)


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    c_grid = [float(c) for c in cfg["evaluation"]["logreg_c_grid"]]
    bands = list(cfg["features_classic"]["bands"])
    bank = load_bank(args.bank_dir, args.participants_tsv, bands)
    tasks = build_tasks(bank)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw, probes, calibrated = [], [], []
    for task in tasks:
        reps = reps_for(task, bank)
        shots = cfg["evaluation"]["n_shots"] if task.name == "bdi_full_cohort" else []
        for n in [*shots, None]:
            print(f"[cv] {task.name} n_train={n or 'full fold'}", flush=True)
            df = run_cv_task(task, reps, c_grid, n_train=n, fusion=FUSION)
            raw.append(df.assign(n_train_label=str(n or "full")))
        calibrated.append(run_cv_task(task, reps, c_grid, fusion=FUSION, selection="neg_log_loss"))
        for probe in ("knn", "rf"):
            eeg = {k: reps[k] for k in ("global_bandpower", "classic_psd", "universal_brain")}
            probes.append(run_cv_task(task, eeg, c_grid, probe=probe))
    raw_df = pd.concat(raw, ignore_index=True)
    full_lr = raw_df[(raw_df["n_train_label"] == "full")]
    probe_df = pd.concat([full_lr, *probes], ignore_index=True)
    probe_df = probe_df[
        probe_df["representation"].isin(["global_bandpower", "classic_psd", "universal_brain"])
    ]
    transfer, transfer_delta, transfer_probes = run_transfer(tasks[0], bank, c_grid)
    effects, prints = run_biology(bank, args.bank_dir, bands)

    tables = {
        "summary": summarize(raw_df),
        "paired": paired_tests(raw_df),
        "probe_sensitivity": probe_df.groupby(["task", "representation", "probe"])["auroc"]
        .mean()
        .unstack("probe")
        .reset_index(),
        "probability_metrics": summarize_calibrated(pd.concat(calibrated)),
        "band_effects": band_effects(bank, bands),
        "context_transfer": transfer,
        "context_transfer_paired": transfer_delta,
        "context_transfer_probes": transfer_probes,
        "effect_replication": effects,
        "subject_discrimination": prints,
    }
    for name, df in tables.items():
        df.to_csv(args.out_dir / f"{name}.csv", index=False, float_format="%.4f")
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()

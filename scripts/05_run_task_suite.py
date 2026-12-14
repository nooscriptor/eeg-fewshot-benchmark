#!/usr/bin/env python3
"""Step 5: compare Universal Brain with simpler baselines, with and without the order confound.

Adds two baselines to the benchmark (five scalp-average band powers, and a model without EEG),
three classifiers, a test on subjects from an unseen recruitment period, and band-power effects
by recording period. Uses the cached feature bank only: no EEG download and no GPU.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from eeg_bench.effects import bootstrap_effect
from eeg_bench.eval_fewshot import nadeau_bengio_paired_ttest
from eeg_bench.metrics import bootstrap_transfer_auroc, nb_mean_ci
from eeg_bench.representations import global_bandpower
from eeg_bench.suite import Task, run_cv_task, run_transfer_task

EEG = ("global_bandpower", "classic_psd", "universal_brain")
PROBES = ("logreg", "knn", "rf")
PAIRS = [
    ("universal_brain", "classic_psd"),
    ("universal_brain", "global_bandpower"),
    ("universal_brain", "no_eeg"),
    ("classic_psd", "no_eeg"),
]


@dataclass(frozen=True)
class Bank:
    y: np.ndarray
    order: np.ndarray
    in_window: np.ndarray
    reps: dict[str, np.ndarray]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    root = Path("outputs/kaggle_final")
    p.add_argument("--feature-bank", type=Path, default=root / "outputs/ds003478/feature_bank.npz")
    p.add_argument(
        "--participants-tsv", type=Path, default=root / "cache/ds003478/participants.tsv"
    )
    p.add_argument("--config", type=Path, default=Path("configs/ds003478.yaml"))
    p.add_argument("--out-dir", type=Path, default=Path("results/ds003478/task_suite"))
    return p.parse_args()


def load_bank(bank_path: Path, tsv_path: Path, bands: list[str]) -> Bank:
    with np.load(bank_path, allow_pickle=False) as b:
        sids, y = b["subject_ids"], b["labels"].astype(np.int64)
        X_ub, X_psd = b["X_ub_mean"], b["X_classic_mean"]
        names, n_windows = b["classic_feature_names"], b["n_windows"]
    meta = pd.read_csv(tsv_path, sep="\t", na_values=["n/a", "N/A", "NA", ""])
    meta = meta.set_index("participant_id").loc[sids]
    order = meta["Original_ID"].to_numpy(dtype=np.float64)
    no_eeg = np.column_stack(
        [order, meta["age"].to_numpy(float), meta["sex"].to_numpy(float), n_windows]
    )
    reps = {
        "no_eeg": no_eeg,
        "global_bandpower": global_bandpower(X_psd, names, bands),
        "classic_psd": X_psd,
        "universal_brain": X_ub,
    }
    window = (order >= order[y == 1].min()) & (order <= order[y == 0].max())
    return Bank(y=y, order=order, in_window=window, reps=reps)


def build_tasks(bank: Bank) -> list[Task]:
    everyone = np.arange(len(bank.y))
    window = np.flatnonzero(bank.in_window)
    controls = np.flatnonzero(bank.y == 0)
    late = (bank.order[controls] > np.median(bank.order[controls])).astype(np.int64)
    return [
        Task("bdi_full_cohort", everyone, bank.y),
        Task("bdi_same_period", window, bank.y[window]),
        Task("period_in_controls", controls, late),
    ]


def reps_for(task: Task, bank: Bank) -> dict[str, np.ndarray]:
    """Recruitment order defines the label of the period task, so drop it from the no-EEG model."""
    if task.name != "period_in_controls":
        return bank.reps
    return {**bank.reps, "no_eeg": bank.reps["no_eeg"][:, 1:]}


def _ratio(g: pd.DataFrame) -> float:
    return float(g["n_test"].mean() / g["n_train"].mean())


def summarize(raw: pd.DataFrame, columns: tuple[str, ...] = ("auroc",)) -> pd.DataFrame:
    """Mean scores and Nadeau-Bengio AUROC interval per task, training size and feature set."""
    rows = []
    for (task, n_train, rep), g in raw.groupby(["task", "n_train_label", "representation"]):
        lo, hi = nb_mean_ci(g["auroc"].to_numpy(), _ratio(g))
        rows.append(
            {
                "task": task,
                "n_train": n_train,
                "representation": rep,
                **{c: float(g[c].mean()) for c in columns},
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows)


def paired_tests(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, n_train), g in raw.groupby(["task", "n_train_label"]):
        piv = g.pivot(index="split_id", columns="representation", values="auroc")
        for a, b in PAIRS:
            diff = (piv[a] - piv[b]).to_numpy()
            _, p = nadeau_bengio_paired_ttest(piv[a].to_numpy(), piv[b].to_numpy(), _ratio(g))
            lo, hi = nb_mean_ci(diff, _ratio(g))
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
    bank: Bank, c_grid: list[float]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train in one recruitment period and test in the other; same columns as the CV tables."""
    inside, outside = np.flatnonzero(bank.in_window), np.flatnonzero(~bank.in_window)
    aurocs, deltas, probes = [], [], []
    for name, train, test in [
        ("bdi_unseen_period", outside, inside),
        ("bdi_unseen_period_reverse", inside, outside),
    ]:
        y_test = bank.y[test]
        key = {"task": name, "n_train": str(len(train))}
        prob = run_transfer_task(bank.y, bank.reps, train, test, c_grid)
        boot = bootstrap_transfer_auroc(y_test, prob, PAIRS)
        aurocs += [{**key, "representation": k, **v} for k, v in boot["auroc"].items()]
        deltas += [{**key, "a": a, "b": b, **v} for (a, b), v in boot["delta"].items()]
        by_probe = {"logreg": prob}
        for probe in PROBES[1:]:
            eeg = {k: bank.reps[k] for k in EEG}
            by_probe[probe] = run_transfer_task(bank.y, eeg, train, test, c_grid, probe=probe)
        probes += [
            {
                "task": name,
                "representation": k,
                **{p: float(roc_auc_score(y_test, by_probe[p][k])) for p in PROBES},
            }
            for k in EEG
        ]
    return pd.DataFrame(aurocs), pd.DataFrame(deltas), pd.DataFrame(probes)


def band_effects(bank: Bank, bands: list[str]) -> pd.DataFrame:
    """Scalp-average band effects per recruitment period, next to pure period drift."""
    controls = bank.y == 0
    late = (bank.order > np.median(bank.order[controls])).astype(np.int64)
    contrasts = {
        "high_vs_low_bdi_different_periods": (~bank.in_window, bank.y),
        "high_vs_low_bdi_same_period": (bank.in_window, bank.y),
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


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    c_grid = [float(c) for c in cfg["evaluation"]["logreg_c_grid"]]
    bands = list(cfg["features_classic"]["bands"])
    bank = load_bank(args.feature_bank, args.participants_tsv, bands)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    raw, other_probes, log_loss = [], [], []
    for task in build_tasks(bank):
        reps = reps_for(task, bank)
        shots = cfg["evaluation"]["n_shots"] if task.name == "bdi_full_cohort" else []
        for n in [*shots, None]:
            print(f"[cv] {task.name} n_train={n or 'full fold'}", flush=True)
            df = run_cv_task(task, reps, c_grid, n_train=n)
            raw.append(df.assign(n_train_label=str(n or "full")))
        log_loss.append(run_cv_task(task, reps, c_grid, selection="neg_log_loss"))
        for probe in PROBES[1:]:
            other_probes.append(run_cv_task(task, {k: reps[k] for k in EEG}, c_grid, probe=probe))

    raw_df = pd.concat(raw, ignore_index=True)
    full = raw_df[(raw_df["n_train_label"] == "full") & raw_df["representation"].isin(EEG)]
    cv_probes = (
        pd.concat([full, *other_probes], ignore_index=True)
        .groupby(["task", "representation", "probe"])["auroc"]
        .mean()
        .unstack("probe")
        .reset_index()[["task", "representation", *PROBES]]
    )
    print("[transfer] unseen recruitment period", flush=True)
    transfer, transfer_delta, transfer_probes = run_transfer(bank, c_grid)
    log_loss_df = pd.concat(log_loss, ignore_index=True).assign(n_train_label="full")

    tables = {
        "summary": pd.concat([summarize(raw_df), transfer]),
        "paired": pd.concat([paired_tests(raw_df), transfer_delta]),
        "classifiers": pd.concat([cv_probes, transfer_probes]),
        "log_loss_selection": summarize(log_loss_df, ("auroc", "bal_acc")),
        "band_effects": band_effects(bank, bands),
    }
    for name, df in tables.items():
        df.to_csv(args.out_dir / f"{name}.csv", index=False, float_format="%.4f")
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")


if __name__ == "__main__":
    main()

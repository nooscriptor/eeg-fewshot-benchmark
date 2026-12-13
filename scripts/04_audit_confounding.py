#!/usr/bin/env python3
"""Step 4 Audit: Quantify recruitment-order (Original_ID) confounding on OpenNeuro ds003478.

Tests three methodological hypotheses on the full N=121 extracted feature bank:
  1. Recruitment-order shortcut: how well does Original_ID alone separate BDI >= 13 vs <= 7?
  2. Within-controls recording-period drift: among healthy controls ONLY (N=75, BDI <= 7),
     can frozen Universal Brain and Classical Welch PSD decode early vs late recording ID?
  3. Deconfounded clinical evaluation: how do both branches perform inside the concurrent
     recruitment overlap window (Original_ID 558..601, N=44: 19 high-BDI, 25 controls)
     where AUROC(Original_ID) = 0.440?
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eeg_bench.eval_fewshot import _fit_and_score_branch, nadeau_bengio_paired_ttest


def _one_sample_nb_vs_chance(scores: np.ndarray, test_to_train_ratio: float) -> tuple[float, float]:
    """One-sample Nadeau-Bengio corrected t-test against chance AUROC = 0.50."""
    chance = np.full_like(scores, 0.50, dtype=np.float64)
    return nadeau_bengio_paired_ttest(scores, chance, test_to_train_ratio=test_to_train_ratio)


def _run_cv_pair(
    X_ub: np.ndarray,
    X_cl: np.ndarray,
    y: np.ndarray,
    c_grid: list[float],
    n_splits: int = 5,
    n_repeats: int = 10,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    s_ub, s_cl, ratios = [], [], []
    for sid, (tr, te) in enumerate(rskf.split(X_ub, y)):
        m_ub = _fit_and_score_branch(X_ub[tr], y[tr], X_ub[te], y[te], c_grid, 3, seed + sid)
        m_cl = _fit_and_score_branch(X_cl[tr], y[tr], X_cl[te], y[te], c_grid, 3, seed + sid)
        s_ub.append(m_ub["auroc"])
        s_cl.append(m_cl["auroc"])
        ratios.append(len(te) / len(tr))
    return np.asarray(s_ub), np.asarray(s_cl), float(np.mean(ratios))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit recruitment-order confounding on ds003478.")
    parser.add_argument(
        "--feature-bank",
        type=Path,
        default=Path("outputs/kaggle_final/outputs/ds003478/feature_bank.npz"),
    )
    parser.add_argument(
        "--participants-tsv",
        type=Path,
        default=Path("outputs/kaggle_final/cache/ds003478/participants.tsv"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ds003478.yaml"),
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("results/ds003478/confounding_audit.csv"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    c_grid = [float(c) for c in cfg["evaluation"]["logreg_c_grid"]]

    with np.load(args.feature_bank, allow_pickle=False) as bank:
        sids = bank["subject_ids"]
        y = bank["labels"].astype(np.int64)
        X_ub = bank["X_ub_mean"]
        X_cl = bank["X_classic_mean"]

    tsv = pd.read_csv(args.participants_tsv, sep="\t", na_values=["n/a", "N/A", "NA", ""])
    tsv = tsv.set_index("participant_id").loc[sids].reset_index()
    orig_id = tsv["Original_ID"].to_numpy(dtype=np.float64)

    pos_min_id = float(orig_id[y == 1].min())
    neg_max_id = float(orig_id[y == 0].max())
    ov_mask = (orig_id >= pos_min_id) & (orig_id <= neg_max_id)

    auroc_id_full = float(roc_auc_score(y, orig_id))
    auroc_id_ov = float(roc_auc_score(y[ov_mask], orig_id[ov_mask]))

    print("=" * 72)
    print("DS003478 RECRUITMENT-ORDER CONFOUNDING AUDIT (N=121)")
    print("=" * 72)
    print(f"Full cohort Original_ID -> High-BDI AUROC : {auroc_id_full:.3f}")
    n_pre = int((orig_id < pos_min_id).sum())
    n_suf = int((orig_id > neg_max_id).sum())
    print(f"  Pure-control prefix (< {int(pos_min_id)}) : {n_pre} subjects")
    print(
        f"  Concurrent overlap  [{int(pos_min_id)}..{int(neg_max_id)}] : "
        f"{int(ov_mask.sum())} subjects (pos={int(y[ov_mask].sum())}, "
        f"neg={int((1 - y[ov_mask]).sum())}), Original_ID AUROC={auroc_id_ov:.3f}"
    )
    print(f"  Pure-high-BDI suffix (> {int(neg_max_id)}) : {n_suf} subjects")

    rows: list[dict[str, object]] = []

    # 1. Within-controls period drift (N=75, BDI <= 7)
    ctrl_mask = y == 0
    ctrl_ids = orig_id[ctrl_mask]
    med_id = float(np.median(ctrl_ids))
    y_period = (ctrl_ids > med_id).astype(np.int64)
    ub_p, cl_p, ratio_p = _run_cv_pair(X_ub[ctrl_mask], X_cl[ctrl_mask], y_period, c_grid)
    t_ub_p, p_ub_p = _one_sample_nb_vs_chance(ub_p, ratio_p)
    t_cl_p, p_cl_p = _one_sample_nb_vs_chance(cl_p, ratio_p)
    t_diff_p, p_diff_p = nadeau_bengio_paired_ttest(ub_p, cl_p, ratio_p)

    rows.append(
        {
            "experiment": f"within_controls_period_drift_ID_gt_{int(med_id)}",
            "n_subjects": int(ctrl_mask.sum()),
            "ub_auroc_mean": float(ub_p.mean()),
            "ub_auroc_std": float(ub_p.std(ddof=1)),
            "ub_vs_chance_nb_p": p_ub_p,
            "classic_auroc_mean": float(cl_p.mean()),
            "classic_auroc_std": float(cl_p.std(ddof=1)),
            "classic_vs_chance_nb_p": p_cl_p,
            "delta_mean": float((ub_p - cl_p).mean()),
            "paired_nb_t": t_diff_p,
            "paired_nb_p": p_diff_p,
        }
    )

    # 2. Deconfounded clinical evaluation trained & tested inside concurrent overlap window (N=44)
    ub_ov, cl_ov, ratio_ov = _run_cv_pair(X_ub[ov_mask], X_cl[ov_mask], y[ov_mask], c_grid)
    t_ub_ov, p_ub_ov = _one_sample_nb_vs_chance(ub_ov, ratio_ov)
    t_cl_ov, p_cl_ov = _one_sample_nb_vs_chance(cl_ov, ratio_ov)
    t_diff_ov, p_diff_ov = nadeau_bengio_paired_ttest(ub_ov, cl_ov, ratio_ov)

    rows.append(
        {
            "experiment": "concurrent_window_train_and_test_558_601",
            "n_subjects": int(ov_mask.sum()),
            "ub_auroc_mean": float(ub_ov.mean()),
            "ub_auroc_std": float(ub_ov.std(ddof=1)),
            "ub_vs_chance_nb_p": p_ub_ov,
            "classic_auroc_mean": float(cl_ov.mean()),
            "classic_auroc_std": float(cl_ov.std(ddof=1)),
            "classic_vs_chance_nb_p": p_cl_ov,
            "delta_mean": float((ub_ov - cl_ov).mean()),
            "paired_nb_t": t_diff_ov,
            "paired_nb_p": p_diff_ov,
        }
    )

    # 3. Full-cohort models (N=121, N_train~97) scored strictly on held-out concurrent subjects
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
    uses_alpha = "alpha" in inspect.signature(LogisticRegression.__init__).parameters
    pgrid = {"clf__alpha": [1.0 / c for c in c_grid]} if uses_alpha else {"clf__C": c_grid}

    ub_full_on_ov, cl_full_on_ov, ratios_full = [], [], []
    for sid, (tr, te) in enumerate(rskf.split(X_ub, y)):
        te_ov = ov_mask[te]
        if len(np.unique(y[te][te_ov])) < 2:
            continue
        scores_pair = []
        for Xmat in (X_ub, X_cl):
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(solver="lbfgs", max_iter=2000, random_state=42 + sid),
                    ),
                ]
            )
            gs = GridSearchCV(
                pipe,
                pgrid,
                cv=StratifiedKFold(3, shuffle=True, random_state=42 + sid),
                scoring="roc_auc",
            )
            gs.fit(Xmat[tr], y[tr])
            prob = gs.predict_proba(Xmat[te])[:, 1]
            scores_pair.append(float(roc_auc_score(y[te][te_ov], prob[te_ov])))
        ub_full_on_ov.append(scores_pair[0])
        cl_full_on_ov.append(scores_pair[1])
        ratios_full.append(len(te) / len(tr))

    ub_fo = np.asarray(ub_full_on_ov)
    cl_fo = np.asarray(cl_full_on_ov)
    r_fo = float(np.mean(ratios_full))
    _, p_ub_fo = _one_sample_nb_vs_chance(ub_fo, r_fo)
    _, p_cl_fo = _one_sample_nb_vs_chance(cl_fo, r_fo)
    t_diff_fo, p_diff_fo = nadeau_bengio_paired_ttest(ub_fo, cl_fo, r_fo)

    rows.append(
        {
            "experiment": "full_cohort_train_scored_on_heldout_concurrent_558_601",
            "n_subjects": int(len(y)),
            "ub_auroc_mean": float(ub_fo.mean()),
            "ub_auroc_std": float(ub_fo.std(ddof=1)),
            "ub_vs_chance_nb_p": p_ub_fo,
            "classic_auroc_mean": float(cl_fo.mean()),
            "classic_auroc_std": float(cl_fo.std(ddof=1)),
            "classic_vs_chance_nb_p": p_cl_fo,
            "delta_mean": float((ub_fo - cl_fo).mean()),
            "paired_nb_t": t_diff_fo,
            "paired_nb_p": p_diff_fo,
        }
    )

    out_df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print("\nConfounding Audit Summary:")
    print(out_df.to_string(index=False))
    print(f"\nSaved -> {args.out_csv}")


if __name__ == "__main__":
    main()

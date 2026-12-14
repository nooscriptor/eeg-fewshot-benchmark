"""Metrics, uncertainty and anchored scaling shared by every benchmark task.

Design borrowed from the Virtual Cell Challenge (Arc Institute, 2025/2026 wrap-ups):
several non-redundant metrics, each read against a naive reference (0) and an
independent measurement (1) instead of on its raw scale.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    roc_auc_score,
    roc_curve,
)

# Depend only on how subjects are ordered
RANKING_METRICS = ("auroc", "pr_auc", "sens_at_spec80")
# Also depend on probability values, so they need a probe selected by log-loss
METRICS = (*RANKING_METRICS, "bal_acc", "brier_skill")


def probability_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, train_prevalence: float
) -> dict[str, float]:
    """Score predicted probabilities on five complementary metrics.

    ``brier_skill`` is 1 - Brier / Brier(constant training prevalence): below 0 the model's
    probabilities are worse than ignoring the EEG and quoting the base rate.
    ``sens_at_spec80`` is the sensitivity reachable while keeping specificity >= 80%.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    brier = float(np.mean((p - y) ** 2))
    brier_ref = float(np.mean((train_prevalence - y) ** 2))
    fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "bal_acc": float(balanced_accuracy_score(y, (p >= 0.5).astype(int))),
        "brier_skill": 1.0 - brier / brier_ref,
        "sens_at_spec80": float(tpr[fpr <= 0.2 + 1e-12].max()),
    }


def anchored_score(value: float, floor: float, ceiling: float) -> float:
    """Rescale so the naive floor is 0 and the reference instrument is 1 (NaN if undefined)."""
    if ceiling <= floor:
        return float("nan")
    return (value - floor) / (ceiling - floor)


def nb_mean_ci(
    values: np.ndarray, test_to_train_ratio: float, level: float = 0.95
) -> tuple[float, float]:
    """CI of a resampled-CV mean using the Nadeau-Bengio corrected variance."""
    x = np.asarray(values, dtype=np.float64)
    k = len(x)
    half = stats.t.ppf(0.5 + level / 2, df=k - 1) * np.sqrt(
        (1.0 / k + test_to_train_ratio) * x.var(ddof=1)
    )
    return float(x.mean() - half), float(x.mean() + half)


def bootstrap_transfer_auroc(
    y_true: np.ndarray,
    probs: dict[str, np.ndarray],
    pairs: list[tuple[str, str]],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, dict]:
    """Class-stratified bootstrap over test subjects for AUROCs and paired differences.

    Captures test-subject sampling only: the trained model is held fixed.
    """
    y = np.asarray(y_true, dtype=np.int64)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    draws = [
        np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        for _ in range(n_boot)
    ]
    boot = {k: np.array([roc_auc_score(y[i], p[i]) for i in draws]) for k, p in probs.items()}
    point = {k: float(roc_auc_score(y, p)) for k, p in probs.items()}

    def _ci(x: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(x, [2.5, 97.5])
        return {"ci_low": float(lo), "ci_high": float(hi)}

    return {
        "auroc": {k: {"auroc": point[k], **_ci(boot[k])} for k in probs},
        "delta": {
            (a, b): {"delta": point[a] - point[b], **_ci(boot[a] - boot[b])} for a, b in pairs
        },
    }

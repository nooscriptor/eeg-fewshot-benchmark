"""Scores and 95% intervals shared by the model comparisons."""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def score_predictions(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """AUROC, plus balanced accuracy at a 0.50 cutoff.

    Balanced accuracy is only meaningful if the probe's C was selected by log-loss.
    """
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(y_prob, dtype=np.float64)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "bal_acc": float(balanced_accuracy_score(y, (p >= 0.5).astype(int))),
    }


def nb_mean_ci(
    values: np.ndarray,
    test_to_train_ratio: float,
    level: float = 0.95,
    bounds: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """CI of a resampled-CV mean using the Nadeau-Bengio corrected variance."""
    x = np.asarray(values, dtype=np.float64)
    k = len(x)
    half = stats.t.ppf(0.5 + level / 2, df=k - 1) * np.sqrt(
        (1.0 / k + test_to_train_ratio) * x.var(ddof=1)
    )
    lo, hi = float(x.mean() - half), float(x.mean() + half)
    if bounds is not None:
        lo = max(bounds[0], lo)
        hi = min(bounds[1], hi)
    return lo, hi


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
            (a, b): {"delta_auroc": point[a] - point[b], **_ci(boot[a] - boot[b])} for a, b in pairs
        },
    }

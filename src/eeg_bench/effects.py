"""Effect sizes of single EEG features between two groups of subjects."""

from __future__ import annotations

import numpy as np


def cohens_d_map(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-feature standardized mean difference, positive minus negative class."""
    a, b = X[y == 1], X[y == 0]
    pooled = ((len(a) - 1) * a.var(axis=0, ddof=1) + (len(b) - 1) * b.var(axis=0, ddof=1)) / (
        len(a) + len(b) - 2
    )
    return (a.mean(axis=0) - b.mean(axis=0)) / np.sqrt(pooled)


def bootstrap_effect(
    values: np.ndarray, y: np.ndarray, n_boot: int = 5000, seed: int = 42
) -> dict[str, float]:
    """Cohen's d of one scalar per subject with a class-stratified bootstrap 95% interval."""
    rng = np.random.default_rng(seed)
    x = np.asarray(values, dtype=np.float64)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    ip = rng.choice(pos, (n_boot, len(pos)))
    ineg = rng.choice(neg, (n_boot, len(neg)))
    boot_y = np.r_[np.ones(len(pos), int), np.zeros(len(neg), int)]
    # Resamples are the "features" axis, so cohens_d_map handles all of them at once
    boot = cohens_d_map(np.vstack([x[ip].T, x[ineg].T]), boot_y)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "d": float(cohens_d_map(x[:, None], y)[0]),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }

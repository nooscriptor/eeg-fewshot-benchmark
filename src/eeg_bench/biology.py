"""Interpretable, classifier-free metrics: effect-map replication and subject discrimination.

EEG counterparts of two Virtual Cell Challenge ideas:
* FIDELITY / differential expression -> do case-control effects keep direction and shape in
  subjects recruited in a different period?
* Perturbation Discrimination Score  -> is a subject's first half-recording closer to their own
  second half than to anybody else's?
"""

from __future__ import annotations

import numpy as np


def cohens_d_map(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-feature standardized mean difference, positive minus negative class."""
    a, b = X[y == 1], X[y == 0]
    pooled = ((len(a) - 1) * a.var(axis=0, ddof=1) + (len(b) - 1) * b.var(axis=0, ddof=1)) / (
        len(a) + len(b) - 2
    )
    return (a.mean(axis=0) - b.mean(axis=0)) / np.sqrt(pooled)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def effect_replication(
    X: np.ndarray,
    y: np.ndarray,
    discovery: np.ndarray,
    top_frac: float = 0.1,
    n_perm: int = 2000,
    n_ref: int = 200,
    seed: int = 42,
) -> dict[str, float]:
    """Compare the effect map of discovery subjects with that of all remaining subjects.

    ``perm_p`` shuffles labels in the replication set (keeps channel correlations intact).
    ``same_mix_corr`` is the reference: the mean map correlation over random splits with the
    same class counts, i.e. what replication looks like when both halves share recruitment mix.
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    disc = np.asarray(discovery, dtype=bool)
    d_disc = cohens_d_map(X[disc], y[disc])
    X_rep, y_rep = X[~disc], y[~disc]
    d_rep = cohens_d_map(X_rep, y_rep)
    observed = _corr(d_disc, d_rep)

    top = np.argsort(-np.abs(d_disc))[: max(1, int(round(top_frac * X.shape[1])))]
    null = np.array(
        [_corr(d_disc, cohens_d_map(X_rep, rng.permutation(y_rep))) for _ in range(n_perm)]
    )

    def _random_split_corr() -> float:
        mask = np.zeros(len(y), dtype=bool)
        for cls in (0, 1):
            members = np.flatnonzero(y == cls)
            mask[rng.choice(members, int((y[disc] == cls).sum()), replace=False)] = True
        return _corr(cohens_d_map(X[mask], y[mask]), cohens_d_map(X[~mask], y[~mask]))

    return {
        "effect_corr": observed,
        "perm_p": float((1 + np.sum(null >= observed)) / (1 + n_perm)),
        "top_direction_agreement": float(np.mean(np.sign(d_disc[top]) == np.sign(d_rep[top]))),
        "median_abs_d_discovery": float(np.median(np.abs(d_disc))),
        "median_abs_d_replication": float(np.median(np.abs(d_rep))),
        "same_mix_corr": float(np.mean([_random_split_corr() for _ in range(n_ref)])),
    }


def fingerprint_scores(half_a: np.ndarray, half_b: np.ndarray) -> dict[str, np.ndarray]:
    """Per-subject discrimination: share of other subjects farther than one's own other half.

    Cosine similarity on features standardized with first-half statistics (scale-insensitive,
    as in the 2026 PDS). Chance is 0.5, perfect is 1.0.
    """
    mu, sd = half_a.mean(axis=0), half_a.std(axis=0) + 1e-12
    a, b = (half_a - mu) / sd, (half_b - mu) / sd
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    sim = a @ b.T
    own = np.diag(sim)[:, None]
    closer_others = (sim > own).sum(axis=1)
    return {
        "discrimination": 1.0 - closer_others / (len(sim) - 1),
        "top1": (closer_others == 0).astype(np.float64),
    }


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

"""Task-based evaluation: one protocol applied to clinical tasks and to explicit controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .eval_fewshot import _stratified_subsample, fit_linear_probe
from .metrics import probability_metrics

Fusion = tuple[str, tuple[str, str]]


@dataclass(frozen=True)
class Task:
    """A benchmark question: who is included, what is predicted and what it is meant to show."""

    name: str
    question: str
    role: str  # "clinical" | "negative_control" | "positive_control"
    subjects: np.ndarray  # row indices into the feature bank
    labels: np.ndarray  # binary labels aligned with ``subjects``


def _predict(
    probe: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    c_grid: list[float],
    seed: int,
    selection: str = "roc_auc",
) -> np.ndarray:
    if probe == "logreg":
        model, _ = fit_linear_probe(X_train, y_train, c_grid, 3, seed, selection)
    elif probe == "knn":
        k = min(5, len(y_train))
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
        model.fit(X_train, y_train)
    elif probe == "rf":
        model = RandomForestClassifier(n_estimators=200, random_state=seed)
        model.fit(X_train, y_train)
    else:
        raise ValueError(f"Unknown probe '{probe}'.")
    return model.predict_proba(X_test)[:, 1]


def _predict_all(
    reps: dict[str, np.ndarray],
    y: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    c_grid: list[float],
    seed: int,
    probe: str,
    fusion: Fusion | None,
    selection: str = "roc_auc",
) -> dict[str, np.ndarray]:
    probs = {
        k: _predict(probe, X[train], y[train], X[test], c_grid, seed, selection)
        for k, X in reps.items()
    }
    if fusion is None:
        return probs
    name, (a, b) = fusion
    return {**probs, name: (probs[a] + probs[b]) / 2.0}


def run_cv_task(
    task: Task,
    representations: dict[str, np.ndarray],
    c_grid: list[float],
    n_train: int | None = None,
    n_splits: int = 5,
    n_repeats: int = 10,
    seed: int = 42,
    probe: str = "logreg",
    fusion: Fusion | None = None,
    selection: str = "roc_auc",
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Subject-wise repeated stratified CV; every representation sees identical splits.

    ``n_train`` subsamples the training fold (few-shot); ``None`` uses the whole fold.
    """
    y = np.asarray(task.labels, dtype=np.int64)
    reps = {k: X[task.subjects] for k, X in representations.items()}
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    def _one_split(split_id: int, train: np.ndarray, test: np.ndarray) -> list[dict]:
        # Seeds match scripts/03 (few-shot) and scripts/04 (full fold), so results line up
        split_seed = seed + split_id if n_train is None else seed + split_id * 1009 + n_train
        if n_train is not None:
            train = _stratified_subsample(train, y[train], n_train, seed=split_seed)
        probs = _predict_all(reps, y, train, test, c_grid, split_seed, probe, fusion, selection)
        return [
            {
                "task": task.name,
                "probe": probe,
                "representation": name,
                "split_id": split_id,
                "n_train": len(train),
                "n_test": len(test),
                **probability_metrics(y[test], p, train_prevalence=float(y[train].mean())),
            }
            for name, p in probs.items()
        ]

    splits = list(cv.split(np.zeros((len(y), 1)), y))
    rows = Parallel(n_jobs=n_jobs)(
        delayed(_one_split)(i, train, test) for i, (train, test) in enumerate(splits)
    )
    return pd.DataFrame([row for split_rows in rows for row in split_rows])


def run_transfer_task(
    task: Task,
    representations: dict[str, np.ndarray],
    train: np.ndarray,
    test: np.ndarray,
    c_grid: list[float],
    seed: int = 42,
    n_seeds: int = 20,
    probe: str = "logreg",
    fusion: Fusion | None = None,
) -> dict[str, object]:
    """Train on ``train`` subjects, predict ``test`` subjects from an unseen context.

    With a single split, the inner-CV seed alone can move AUROC by about 0.1 through the choice
    of C, so probabilities are averaged over ``n_seeds`` inner-CV seeds.
    """
    if np.intersect1d(train, test).size:
        raise ValueError("Train and test subjects overlap.")
    y = np.asarray(task.labels, dtype=np.int64)
    reps = {k: X[task.subjects] for k, X in representations.items()}
    runs = [
        _predict_all(reps, y, train, test, c_grid, seed + i, probe, fusion) for i in range(n_seeds)
    ]
    probs = {k: np.mean([r[k] for r in runs], axis=0) for k in runs[0]}
    return {"y": y[test], "prob": probs, "train_prevalence": float(y[train].mean())}

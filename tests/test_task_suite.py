"""Contract tests for the model comparisons: scores, intervals, splits and effect sizes."""

from __future__ import annotations

import numpy as np
import pytest

from eeg_bench.effects import bootstrap_effect, cohens_d_map
from eeg_bench.eval_fewshot import fit_linear_probe
from eeg_bench.metrics import bootstrap_transfer_auroc, nb_mean_ci, score_predictions
from eeg_bench.representations import global_bandpower
from eeg_bench.suite import Task, run_cv_task, run_transfer_task

C_GRID = [0.01, 1.0]


def test_nb_ci_is_wider_than_naive_ci():
    x = np.random.default_rng(0).normal(0.6, 0.1, 50)
    lo, hi = nb_mean_ci(x, test_to_train_ratio=0.25)
    naive = 2 * 2.01 * x.std(ddof=1) / np.sqrt(50)
    assert lo < x.mean() < hi
    assert (hi - lo) > 3 * naive
    lo_c, hi_c = nb_mean_ci(np.full(50, 0.9) + x - 0.6, test_to_train_ratio=1.5, bounds=(0.0, 1.0))
    assert 0.0 <= lo_c <= hi_c <= 1.0


def test_bootstrap_of_identical_models_gives_zero_delta():
    y = np.array([0, 1] * 15)
    p = np.random.default_rng(1).random(30)
    res = bootstrap_transfer_auroc(y, {"a": p, "b": p}, pairs=[("a", "b")], n_boot=200, seed=0)
    assert res["delta"][("a", "b")]["delta_auroc"] == 0.0
    assert res["delta"][("a", "b")]["ci_low"] == res["delta"][("a", "b")]["ci_high"] == 0.0


def test_global_bandpower_averages_relative_power_across_channels():
    names = np.array(["Cz_delta", "Cz_theta", "Oz_delta", "Oz_theta"])
    X = np.log10(np.array([[0.2, 0.8, 0.4, 0.6]]))
    G = global_bandpower(X, names, bands=["delta", "theta"])
    np.testing.assert_allclose(G, np.log10([[0.3, 0.7]]))


def test_cohens_d_sign_is_positive_minus_negative():
    y = np.array([0, 0, 0, 1, 1, 1])
    X = np.array([[0.0], [1.0], [2.0], [5.0], [6.0], [7.0]])
    assert cohens_d_map(X, y)[0] == pytest.approx(5.0)


def test_auroc_selection_collapses_probabilities_and_log_loss_selection_does_not():
    """Regression: a near-perfect predictor scored 0.50 balanced accuracy under AUROC selection."""
    rng = np.random.default_rng(0)
    y = np.array([0] * 60 + [1] * 37)
    X = (y * 4.0 + rng.normal(0, 0.5, 97))[:, None]
    grid = [1e-4, 1e-2, 1.0, 100.0]
    scored = {}
    for selection in ("roc_auc", "neg_log_loss"):
        model, _ = fit_linear_probe(X, y, grid, 3, seed=0, selection=selection)
        scored[selection] = score_predictions(y, model.predict_proba(X)[:, 1])
    assert scored["roc_auc"]["auroc"] == scored["neg_log_loss"]["auroc"] == 1.0
    assert scored["roc_auc"]["bal_acc"] == pytest.approx(0.5)
    assert scored["neg_log_loss"]["bal_acc"] > 0.95


def test_bootstrap_effect_matches_point_estimate_and_covers_it():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 30)
    x = y * 1.0 + rng.normal(size=60)
    e = bootstrap_effect(x, y, n_boot=500)
    assert e["d"] == pytest.approx(cohens_d_map(x[:, None], y)[0])
    assert e["ci_low"] < e["d"] < e["ci_high"]


def _noise() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(3)
    covariates = rng.normal(size=(60, 2))
    covariates[0, 0] = np.nan  # a missing covariate must be imputed inside the training fold
    return np.array([0, 1] * 30), {"eeg": rng.normal(size=(60, 50)), "no_eeg": covariates}


def test_cv_task_is_at_chance_on_noise():
    y, reps = _noise()
    df = run_cv_task(Task("noise", np.arange(60), y), reps, C_GRID, n_repeats=4, n_jobs=1)
    assert len(df) == 4 * 5 * 2
    assert df.groupby("representation")["auroc"].mean().between(0.35, 0.65).all()


def test_transfer_task_never_trains_on_test_subjects():
    y, reps = _noise()
    with pytest.raises(ValueError, match="overlap"):
        run_transfer_task(y, reps, np.arange(40), np.arange(39, 60), C_GRID)


def test_transfer_fails_when_only_a_shortcut_separates_training_classes():
    """A period shortcut aligned with the label in training must not transfer."""
    rng = np.random.default_rng(5)
    y = np.array([0] * 30 + [1] * 30 + [0, 1] * 20)
    period = np.concatenate([np.zeros(30), np.ones(30), rng.random(40)])
    X = np.column_stack([period * 5 + rng.normal(0, 0.1, 100), rng.normal(size=100)])
    prob = run_transfer_task(y, {"x": X}, np.arange(60), np.arange(60, 100), C_GRID)["x"]
    assert prob.shape == (40,)
    assert 0.25 < score_predictions(y[60:], prob)["auroc"] < 0.75

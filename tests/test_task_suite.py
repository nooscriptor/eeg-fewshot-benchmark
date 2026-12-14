"""Contract tests for the task suite: metrics, anchors, transfer splits and biology metrics."""

from __future__ import annotations

import numpy as np
import pytest

from eeg_bench.biology import bootstrap_effect, cohens_d_map, effect_replication, fingerprint_scores
from eeg_bench.eval_fewshot import fit_linear_probe
from eeg_bench.metrics import (
    anchored_score,
    bootstrap_transfer_auroc,
    nb_mean_ci,
    probability_metrics,
)
from eeg_bench.representations import global_bandpower, split_half_means
from eeg_bench.suite import Task, run_cv_task, run_transfer_task

C_GRID = [0.01, 1.0]


def test_prevalence_predictor_has_zero_brier_skill():
    y = np.array([1, 0, 0, 1, 0])
    m = probability_metrics(y, np.full(5, 0.38), train_prevalence=0.38)
    assert m["brier_skill"] == pytest.approx(0.0)
    assert m["auroc"] == pytest.approx(0.5)


def test_perfect_and_overconfident_wrong_predictions_bound_the_metrics():
    y = np.array([1, 1, 0, 0, 0])
    good = probability_metrics(y, y.astype(float), train_prevalence=0.4)
    bad = probability_metrics(y, 1.0 - y, train_prevalence=0.4)
    assert good["brier_skill"] == pytest.approx(1.0)
    assert good["sens_at_spec80"] == pytest.approx(1.0)
    assert bad["brier_skill"] < 0.0
    assert bad["sens_at_spec80"] == pytest.approx(0.0)


def test_anchored_score_endpoints_and_undefined_scale():
    assert anchored_score(0.6, floor=0.6, ceiling=0.9) == pytest.approx(0.0)
    assert anchored_score(0.9, floor=0.6, ceiling=0.9) == pytest.approx(1.0)
    assert anchored_score(0.5, floor=0.6, ceiling=0.9) < 0.0
    assert np.isnan(anchored_score(0.7, floor=0.9, ceiling=0.9))


def test_nb_ci_is_wider_than_naive_ci():
    x = np.random.default_rng(0).normal(0.6, 0.1, 50)
    lo, hi = nb_mean_ci(x, test_to_train_ratio=0.25)
    naive = 2 * 2.01 * x.std(ddof=1) / np.sqrt(50)
    assert lo < x.mean() < hi
    assert (hi - lo) > 3 * naive


def test_bootstrap_of_identical_models_gives_zero_delta():
    y = np.array([0, 1] * 15)
    p = np.random.default_rng(1).random(30)
    res = bootstrap_transfer_auroc(y, {"a": p, "b": p}, pairs=[("a", "b")], n_boot=200, seed=0)
    assert res["delta"][("a", "b")]["delta"] == 0.0
    assert res["delta"][("a", "b")]["ci_low"] == res["delta"][("a", "b")]["ci_high"] == 0.0


def test_global_bandpower_averages_relative_power_across_channels():
    names = np.array(["Cz_delta", "Cz_theta", "Oz_delta", "Oz_theta"])
    X = np.log10(np.array([[0.2, 0.8, 0.4, 0.6]]))
    G = global_bandpower(X, names, bands=["delta", "theta"])
    np.testing.assert_allclose(G, np.log10([[0.3, 0.7]]))


def test_split_half_means_use_disjoint_windows():
    a, b = split_half_means(np.array([[0.0], [2.0], [10.0], [20.0], [30.0]]))
    assert a[0] == 1.0
    assert b[0] == 20.0


def test_fingerprint_chance_and_perfect():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(60, 40))
    perfect = fingerprint_scores(A, A + 1e-6)
    chance = fingerprint_scores(A, rng.normal(size=(60, 40)))
    assert perfect["discrimination"].mean() == pytest.approx(1.0)
    assert perfect["top1"].mean() == pytest.approx(1.0)
    assert abs(chance["discrimination"].mean() - 0.5) < 0.12


def test_effect_replication_separates_signal_from_noise():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 60)
    disc = np.arange(120) < 70
    noise = rng.normal(size=(120, 100))
    signal = noise + np.outer(y, rng.choice([-1.5, 1.5], 100))
    kw = {"n_perm": 200, "n_ref": 20, "seed": 0}
    s = effect_replication(signal, y, disc, **kw)
    n = effect_replication(noise, y, disc, **kw)
    assert s["effect_corr"] > 0.8 and s["perm_p"] < 0.02
    assert s["top_direction_agreement"] > 0.95
    assert abs(n["effect_corr"]) < 0.35 and n["perm_p"] > 0.02


def test_cohens_d_sign_is_positive_minus_negative():
    y = np.array([0, 0, 0, 1, 1, 1])
    X = np.array([[0.0], [1.0], [2.0], [5.0], [6.0], [7.0]])
    assert cohens_d_map(X, y)[0] == pytest.approx(5.0)


def _noise_task() -> tuple[Task, dict[str, np.ndarray]]:
    rng = np.random.default_rng(3)
    y = np.array([0, 1] * 30)
    nuisance = rng.normal(size=(60, 2))
    nuisance[0, 0] = np.nan  # a missing covariate must be imputed inside the training fold
    reps = {"ub": rng.normal(size=(60, 50)), "psd": rng.normal(size=(60, 20)), "nuis": nuisance}
    task = Task("noise", "does noise predict noise?", "negative_control", np.arange(60), y)
    return task, reps


def test_cv_task_is_at_chance_on_noise_and_fusion_is_added():
    task, reps = _noise_task()
    df = run_cv_task(task, reps, C_GRID, n_repeats=4, fusion=("hybrid", ("ub", "psd")), n_jobs=1)
    assert set(df["representation"]) == {"ub", "psd", "nuis", "hybrid"}
    assert len(df) == 4 * 5 * 4
    assert df.groupby("representation")["auroc"].mean().between(0.35, 0.65).all()


def test_transfer_task_never_trains_on_test_subjects():
    task, reps = _noise_task()
    with pytest.raises(ValueError, match="overlap"):
        run_transfer_task(task, reps, np.arange(40), np.arange(39, 60), C_GRID)


def test_transfer_fails_when_only_a_shortcut_separates_training_classes():
    """A period shortcut aligned with the label in training must not transfer."""
    rng = np.random.default_rng(5)
    y = np.array([0] * 30 + [1] * 30 + [0, 1] * 20)
    period = np.concatenate([np.zeros(30), np.ones(30), rng.random(40)])
    X = np.column_stack([period * 5 + rng.normal(0, 0.1, 100), rng.normal(size=100)])
    task = Task("t", "q", "clinical", np.arange(100), y)
    p = run_transfer_task(task, {"x": X}, np.arange(60), np.arange(60, 100), C_GRID)
    assert p["y"].shape == (40,)
    auroc = probability_metrics(p["y"], p["prob"]["x"], 0.5)["auroc"]
    assert 0.25 < auroc < 0.75


def test_auroc_selection_collapses_probabilities_and_log_loss_selection_does_not():
    """Regression: a near-perfect predictor scored 0.50 balanced accuracy under AUROC selection."""
    rng = np.random.default_rng(0)
    y = np.array([0] * 60 + [1] * 37)
    X = (y * 4.0 + rng.normal(0, 0.5, 97))[:, None]
    grid = [1e-4, 1e-2, 1.0, 100.0]
    scored = {}
    for selection in ("roc_auc", "neg_log_loss"):
        model, _ = fit_linear_probe(X, y, grid, 3, seed=0, selection=selection)
        scored[selection] = probability_metrics(y, model.predict_proba(X)[:, 1], y.mean())
    assert scored["roc_auc"]["auroc"] == scored["neg_log_loss"]["auroc"] == 1.0
    assert scored["roc_auc"]["bal_acc"] == pytest.approx(0.5)
    assert scored["neg_log_loss"]["bal_acc"] > 0.95
    assert scored["neg_log_loss"]["brier_skill"] > 0.9


def test_bootstrap_effect_matches_point_estimate_and_covers_it():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 30)
    x = y * 1.0 + rng.normal(size=60)
    e = bootstrap_effect(x, y, n_boot=500)
    assert e["d"] == pytest.approx(cohens_d_map(x[:, None], y)[0])
    assert e["ci_low"] < e["d"] < e["ci_high"]

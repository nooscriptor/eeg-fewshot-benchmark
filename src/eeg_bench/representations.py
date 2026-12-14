"""Baseline representations of increasing strength, derived from the cached feature bank."""

from __future__ import annotations

import numpy as np


def global_bandpower(
    X_log_rel: np.ndarray, feature_names: np.ndarray, bands: list[str]
) -> np.ndarray:
    """Scalp-average relative bandpower (one value per band): the simplest EEG baseline."""
    suffixes = np.array([str(n).rsplit("_", 1)[1] for n in feature_names])
    linear = 10.0 ** np.asarray(X_log_rel, dtype=np.float64)
    columns = [linear[:, suffixes == band].mean(axis=1) for band in bands]
    return np.log10(np.column_stack(columns))


def split_half_means(epochs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean feature vector of the first and of the second half of a subject's windows."""
    mid = len(epochs) // 2
    return epochs[:mid].mean(axis=0), epochs[mid:].mean(axis=0)

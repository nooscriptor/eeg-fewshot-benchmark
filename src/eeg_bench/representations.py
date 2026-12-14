"""Simple baseline features derived from the cached feature bank."""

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

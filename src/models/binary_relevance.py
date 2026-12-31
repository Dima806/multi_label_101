"""Binary relevance: one independent binary classifier per label.

The simplest correct setup. It fixes the architecture problem (it can express several
labels at once, because each label gets its own sigmoid and threshold) but ignores the
correlations between labels, since the per-label classifiers never see each other.
"""

import numpy as np

from src.models._base import ProbaColumn, fit_binary_predictor


class BinaryRelevance:
    """Fit and threshold one independent binary classifier per label."""

    def __init__(self, threshold: float = 0.5, max_iter: int = 1000) -> None:
        self.threshold = threshold
        self.max_iter = max_iter
        self._predictors: list[ProbaColumn] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> "BinaryRelevance":
        self._predictors = [
            fit_binary_predictor(x, y[:, label], self.max_iter) for label in range(y.shape[1])
        ]
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Per-label P(label = 1); columns are independent and need not sum to one."""
        if not self._predictors:
            raise RuntimeError("BinaryRelevance must be fitted before use")
        return np.column_stack([predict(x) for predict in self._predictors])

    def predict(self, x: np.ndarray, threshold: float | None = None) -> np.ndarray:
        cut = self.threshold if threshold is None else threshold
        return (self.predict_proba(x) >= cut).astype(int)

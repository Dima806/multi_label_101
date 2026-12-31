"""Shared base-estimator helper for the from-scratch multi-label models.

The multi-label orchestration (one classifier per label, the chain, the powerset
mapping) is written from scratch; the per-label base estimator is a scikit-learn
logistic regression, which the project explicitly allows.
"""

from collections.abc import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression

# A fitted per-label predictor: given a feature matrix, return P(label = 1) per row.
ProbaColumn = Callable[[np.ndarray], np.ndarray]


def fit_binary_predictor(x: np.ndarray, y: np.ndarray, max_iter: int = 1000) -> ProbaColumn:
    """Fit a logistic-regression base estimator and return its positive-class column.

    Falls back to a constant predictor when the training column has a single class,
    so a degenerate (all-zero or all-one) label never crashes the pipeline.
    """
    classes = np.unique(y)
    if classes.size < 2:
        constant = float(classes[0]) if classes.size else 0.0
        return lambda features: np.full(features.shape[0], constant, dtype=float)
    model = LogisticRegression(max_iter=max_iter).fit(x, y)
    return lambda features: np.asarray(model.predict_proba(features))[:, 1]

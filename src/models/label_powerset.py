"""Label powerset: treat each observed label-set as a single class.

Captures label correlation fully, because a class is an entire co-occurring set, but
the number of classes is the number of distinct label-sets seen in training, so it
explodes combinatorially as the label space grows and cannot predict a set it never
saw. ``n_label_sets`` exposes that explosion directly.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression


class LabelPowerset:
    """Map label-sets to classes, fit a multiclass classifier, then map back."""

    def __init__(self, max_iter: int = 1000) -> None:
        self.max_iter = max_iter
        self.n_label_sets = 0
        self._classifier: LogisticRegression | None = None
        self._class_to_set: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LabelPowerset":
        unique_sets, inverse = np.unique(y, axis=0, return_inverse=True)
        self._class_to_set = unique_sets
        self.n_label_sets = int(unique_sets.shape[0])
        self._classifier = LogisticRegression(max_iter=self.max_iter).fit(
            x, np.asarray(inverse).ravel()
        )
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if self._classifier is None or self._class_to_set is None:
            raise RuntimeError("LabelPowerset must be fitted before use")
        class_ids = self._classifier.predict(x)
        return self._class_to_set[class_ids].astype(int)

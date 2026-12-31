"""The multi-class reflex: a softmax classifier forced onto a multi-label target.

This is the mistake made concrete. Each training row is reduced to a single class
(its first present label; rows with no label are dropped), a multinomial logistic
regression is fitted from scratch by gradient descent, and prediction takes the
argmax of the softmax. Because the softmax competes the classes and sums to one and
argmax keeps a single winner, the model emits exactly one label per example no matter
how many are truly present. That structural cap is the whole point.
"""

import numpy as np


class SoftmaxReflex:
    """Multinomial logistic regression (softmax) applied to a multi-label target."""

    def __init__(self, n_iters: int = 400, learning_rate: float = 0.5, l2: float = 1e-3) -> None:
        self.n_iters = n_iters
        self.learning_rate = learning_rate
        self.l2 = l2
        self.n_labels = 0
        self._weights: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None

    @staticmethod
    def _reduce_to_single(y: np.ndarray) -> np.ndarray:
        """Collapse each label set to one class: the first present label, else -1."""
        has_label = y.any(axis=1)
        first_label = y.argmax(axis=1)
        return np.where(has_label, first_label, -1)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def _design(self, x: np.ndarray) -> np.ndarray:
        if self._mean is None or self._std is None:
            raise RuntimeError("SoftmaxReflex must be fitted before use")
        standardized = (x - self._mean) / self._std
        bias = np.ones((standardized.shape[0], 1))
        return np.hstack([bias, standardized])

    def fit(self, x: np.ndarray, y: np.ndarray) -> "SoftmaxReflex":
        self.n_labels = y.shape[1]
        targets = self._reduce_to_single(y)
        keep = targets >= 0
        x_fit = x[keep]
        t_fit = targets[keep]

        self._mean = x_fit.mean(axis=0, keepdims=True)
        self._std = x_fit.std(axis=0, keepdims=True) + 1e-9
        design = self._design(x_fit)

        one_hot = np.eye(self.n_labels)[t_fit]
        weights = np.zeros((design.shape[1], self.n_labels))
        n_rows = design.shape[0]
        for _ in range(self.n_iters):
            probs = self._softmax(design @ weights)
            gradient = design.T @ (probs - one_hot) / n_rows + self.l2 * weights
            weights -= self.learning_rate * gradient
        self._weights = weights
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Softmax probabilities over the labels; each row sums to one."""
        if self._weights is None:
            raise RuntimeError("SoftmaxReflex must be fitted before use")
        return self._softmax(self._design(x) @ self._weights)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """One-hot argmax prediction: exactly one label per example, by construction."""
        probs = self.predict_proba(x)
        winners = probs.argmax(axis=1)
        prediction = np.zeros(probs.shape, dtype=int)
        prediction[np.arange(winners.shape[0]), winners] = 1
        return prediction

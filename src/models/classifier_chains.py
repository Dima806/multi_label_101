"""Classifier chains: condition each label on the labels earlier in the chain.

A chain fits label k's classifier on the features plus the true values of the labels
before it in a chosen order, and at prediction time feeds its own predictions forward.
This lets it model the planted correlations that binary relevance ignores. A single
chain depends on the label order, so an ensemble of chains over random orders is the
standard mitigation and is provided here too.
"""

from collections.abc import Sequence

import numpy as np

from src.models._base import ProbaColumn, fit_binary_predictor


class ClassifierChain:
    """A single classifier chain over a fixed (or default) label order."""

    def __init__(
        self,
        order: Sequence[int] | None = None,
        threshold: float = 0.5,
        max_iter: int = 1000,
    ) -> None:
        self.order = order
        self.threshold = threshold
        self.max_iter = max_iter
        self._order: list[int] = []
        self._predictors: list[ProbaColumn] = []

    @staticmethod
    def _augment(x: np.ndarray, earlier_labels: np.ndarray) -> np.ndarray:
        return np.hstack([x, earlier_labels])

    def fit(self, x: np.ndarray, y: np.ndarray) -> "ClassifierChain":
        n_labels = y.shape[1]
        self._order = list(self.order) if self.order is not None else list(range(n_labels))
        self._predictors = []
        for position, label in enumerate(self._order):
            features = self._augment(x, y[:, self._order[:position]]) if position else x
            self._predictors.append(fit_binary_predictor(features, y[:, label], self.max_iter))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not self._predictors:
            raise RuntimeError("ClassifierChain must be fitted before use")
        n_rows = x.shape[0]
        n_labels = len(self._order)
        proba = np.zeros((n_rows, n_labels))
        running = np.zeros((n_rows, n_labels), dtype=int)
        for position, label in enumerate(self._order):
            features = self._augment(x, running[:, self._order[:position]]) if position else x
            column = self._predictors[position](features)
            proba[:, label] = column
            running[:, label] = (column >= self.threshold).astype(int)
        return proba

    def predict(self, x: np.ndarray, threshold: float | None = None) -> np.ndarray:
        cut = self.threshold if threshold is None else threshold
        return (self.predict_proba(x) >= cut).astype(int)


class EnsembleClassifierChain:
    """Average several chains over random label orders to remove order sensitivity."""

    def __init__(
        self,
        n_chains: int = 10,
        threshold: float = 0.5,
        seed: int = 0,
        max_iter: int = 1000,
    ) -> None:
        self.n_chains = n_chains
        self.threshold = threshold
        self.seed = seed
        self.max_iter = max_iter
        self._chains: list[ClassifierChain] = []

    def fit(self, x: np.ndarray, y: np.ndarray) -> "EnsembleClassifierChain":
        rng = np.random.default_rng(self.seed)
        n_labels = y.shape[1]
        self._chains = [
            ClassifierChain(
                order=rng.permutation(n_labels).tolist(),
                threshold=self.threshold,
                max_iter=self.max_iter,
            ).fit(x, y)
            for _ in range(self.n_chains)
        ]
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not self._chains:
            raise RuntimeError("EnsembleClassifierChain must be fitted before use")
        return np.mean([chain.predict_proba(x) for chain in self._chains], axis=0)

    def predict(self, x: np.ndarray, threshold: float | None = None) -> np.ndarray:
        cut = self.threshold if threshold is None else threshold
        return (self.predict_proba(x) >= cut).astype(int)

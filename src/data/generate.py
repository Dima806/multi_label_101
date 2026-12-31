"""Planted multi-label generator: known per-label truth and planted correlations.

Each example's label set comes from a known process. Features drive each label
(so the labels are learnable), and a shared latent with a planted correlation
matrix makes some labels travel together and others exclude each other. Because the
process is known and seeded, every model and metric can be scored against the truth,
and the value of modelling label correlation can be measured directly.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import train_test_split

from src.config import Settings


@dataclass
class MultiLabelData:
    """A generated multi-label dataset, split into train and test."""

    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    planted_corr: np.ndarray
    label_names: list[str]


def _nearest_correlation(matrix: np.ndarray) -> np.ndarray:
    """Project a symmetric matrix to the nearest positive-definite correlation matrix."""
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.clip(eigvals, 1e-6, None)
    rebuilt = (eigvecs * eigvals) @ eigvecs.T
    scale = np.sqrt(np.diag(rebuilt))
    return rebuilt / np.outer(scale, scale)


def build_correlation_matrix(settings: Settings) -> np.ndarray:
    """Assemble the planted label correlation matrix from the configured pairs."""
    size = settings.n_labels
    matrix = np.eye(size)
    for spec in settings.correlations:
        matrix[spec.label_a, spec.label_b] = spec.rho
        matrix[spec.label_b, spec.label_a] = spec.rho
    return _nearest_correlation(matrix)


def generate(settings: Settings, rng: np.random.Generator | None = None) -> MultiLabelData:
    """Generate features and a binary label matrix from the planted process."""
    if rng is None:
        rng = np.random.default_rng(settings.seed)
    n_samples = settings.n_samples
    n_features = settings.n_features
    n_labels = settings.n_labels

    features = rng.standard_normal((n_samples, n_features))
    weights = rng.standard_normal((n_features, n_labels)) / np.sqrt(n_features)

    corr = build_correlation_matrix(settings)
    cholesky = np.linalg.cholesky(corr)
    latent = rng.standard_normal((n_samples, n_labels)) @ cholesky.T

    feature_score = features @ weights
    feature_score = feature_score / feature_score.std(axis=0, keepdims=True)
    score = settings.feature_signal * feature_score + settings.label_signal * latent

    base_rates = np.asarray(settings.base_rates)
    thresholds = np.array([np.quantile(score[:, j], 1.0 - base_rates[j]) for j in range(n_labels)])
    labels = (score > thresholds).astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=settings.test_size, random_state=settings.seed
    )
    return MultiLabelData(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        planted_corr=corr,
        label_names=list(settings.label_names),
    )


def empirical_label_correlation(labels: np.ndarray) -> np.ndarray:
    """Observed Pearson correlation between label columns (the realised co-occurrence)."""
    return np.corrcoef(labels, rowvar=False)

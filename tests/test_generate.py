"""The planted process produces the per-label truth and correlations it was given."""

import numpy as np

from src.config import Settings
from src.data.generate import (
    MultiLabelData,
    build_correlation_matrix,
    empirical_label_correlation,
    generate,
)


def test_shapes_and_binary(data: MultiLabelData, settings: Settings) -> None:
    n_total = data.x_train.shape[0] + data.x_test.shape[0]
    assert n_total == settings.n_samples
    assert data.y_train.shape[1] == settings.n_labels
    assert data.x_train.shape[1] == settings.n_features
    assert set(np.unique(data.y_train)).issubset({0, 1})


def test_base_rates_recovered(data: MultiLabelData, settings: Settings) -> None:
    observed = data.y_train.mean(axis=0)
    planted = np.asarray(settings.base_rates)
    assert np.max(np.abs(observed - planted)) < 0.03


def test_planted_correlations_recovered(data: MultiLabelData) -> None:
    corr = empirical_label_correlation(data.y_train)
    # Planted: (0,1) +0.7, (2,3) +0.6 travel together; (1,2) -0.4 exclude; (0,5) none.
    assert corr[0, 1] > 0.15
    assert corr[2, 3] > 0.15
    assert corr[1, 2] < -0.08
    assert abs(corr[0, 5]) < 0.08
    # A planted pair is more correlated than an unplanted pair.
    assert min(corr[0, 1], corr[2, 3]) > abs(corr[0, 5])


def test_correlation_matrix_is_valid(settings: Settings) -> None:
    matrix = build_correlation_matrix(settings)
    assert matrix.shape == (settings.n_labels, settings.n_labels)
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)
    assert np.all(np.linalg.eigvalsh(matrix) > -1e-9)  # positive semi-definite


def test_generation_is_reproducible(settings: Settings) -> None:
    first = generate(settings)
    second = generate(settings)
    assert np.array_equal(first.y_train, second.y_train)
    assert np.array_equal(first.x_train, second.x_train)

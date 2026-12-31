"""From-scratch metrics match scikit-learn, and subset accuracy is shown to be brutal."""

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import hamming_loss as sk_hamming_loss

from src.metrics.multilabel_metrics import (
    hamming_loss,
    macro_f1,
    micro_f1,
    sample_f1,
    subset_accuracy,
)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_metrics_match_sklearn(seed: int) -> None:
    rng = np.random.default_rng(seed)
    y_true = (rng.random((200, 6)) < 0.3).astype(int)
    y_pred = (rng.random((200, 6)) < 0.35).astype(int)
    assert np.isclose(subset_accuracy(y_true, y_pred), accuracy_score(y_true, y_pred))
    assert np.isclose(hamming_loss(y_true, y_pred), sk_hamming_loss(y_true, y_pred))
    assert np.isclose(
        micro_f1(y_true, y_pred), f1_score(y_true, y_pred, average="micro", zero_division=0)
    )
    assert np.isclose(
        macro_f1(y_true, y_pred), f1_score(y_true, y_pred, average="macro", zero_division=0)
    )
    assert np.isclose(
        sample_f1(y_true, y_pred), f1_score(y_true, y_pred, average="samples", zero_division=0)
    )


def test_perfect_prediction() -> None:
    y_true = (np.random.default_rng(0).random((50, 6)) < 0.4).astype(int)
    assert subset_accuracy(y_true, y_true) == 1.0
    assert hamming_loss(y_true, y_true) == 0.0
    assert micro_f1(y_true, y_true) == 1.0
    assert macro_f1(y_true, y_true) == 1.0


def test_subset_accuracy_is_brutal() -> None:
    y_true = np.array([[1, 1, 1, 1, 1]])
    four_of_five = np.array([[1, 1, 1, 1, 0]])
    none_of_five = np.array([[0, 0, 0, 0, 0]])
    # Subset accuracy grades four-of-five exactly as harshly as zero-of-five.
    assert subset_accuracy(y_true, four_of_five) == 0.0
    assert subset_accuracy(y_true, four_of_five) == subset_accuracy(y_true, none_of_five)
    # The label-aware metrics can tell them apart.
    assert hamming_loss(y_true, four_of_five) < hamming_loss(y_true, none_of_five)
    assert micro_f1(y_true, four_of_five) > micro_f1(y_true, none_of_five)
    assert sample_f1(y_true, four_of_five) > sample_f1(y_true, none_of_five)

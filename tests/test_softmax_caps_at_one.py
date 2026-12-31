"""The multi-class reflex structurally cannot emit more than one label."""

import numpy as np

from src.data.generate import MultiLabelData
from src.models.multiclass import SoftmaxReflex


def test_reflex_emits_at_most_one_label(data: MultiLabelData) -> None:
    reflex = SoftmaxReflex().fit(data.x_train, data.y_train)
    prediction = reflex.predict(data.x_test)
    per_row = prediction.sum(axis=1)
    assert per_row.max() == 1  # argmax over the softmax always keeps exactly one winner
    assert np.all(per_row <= 1)


def test_reflex_cannot_match_a_genuinely_multi_label_target(data: MultiLabelData) -> None:
    # The target really does carry several labels per example...
    assert np.any(data.y_test.sum(axis=1) >= 2)
    # ...but the reflex never can, no matter the input.
    reflex = SoftmaxReflex().fit(data.x_train, data.y_train)
    assert prediction_is_single(reflex.predict(data.x_test))


def test_softmax_probabilities_sum_to_one(data: MultiLabelData) -> None:
    reflex = SoftmaxReflex().fit(data.x_train, data.y_train)
    probabilities = reflex.predict_proba(data.x_test)
    assert np.allclose(probabilities.sum(axis=1), 1.0)


def prediction_is_single(prediction: np.ndarray) -> bool:
    return bool(np.all(prediction.sum(axis=1) <= 1))

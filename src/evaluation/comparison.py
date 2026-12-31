"""The arena harness: fit the reflex and the three correct methods, then score the
whole label-aware panel against the planted truth.

The project rule MULTILABEL-METRIC-NOT-ACCURACY lives here in code: the arena always
reports the full panel, and it ranks methods by ``RANKING_METRIC`` (macro-F1), never
by subset accuracy alone. ``make arena`` runs ``main``.
"""

from collections.abc import Mapping
from typing import Protocol

import numpy as np
import pandas as pd

from src.config import Settings, load_settings
from src.data.generate import MultiLabelData, generate
from src.metrics.multilabel_metrics import PANEL_METRICS, all_metrics
from src.models.binary_relevance import BinaryRelevance
from src.models.classifier_chains import ClassifierChain
from src.models.label_powerset import LabelPowerset
from src.models.multiclass import SoftmaxReflex

# The metric the arena ranks by. The project forbids ranking by subset accuracy alone.
RANKING_METRIC = "macro_f1"


class MultiLabelClassifier(Protocol):
    """Structural interface shared by every method in the arena."""

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MultiLabelClassifier": ...
    def predict(self, x: np.ndarray) -> np.ndarray: ...


def build_methods(settings: Settings) -> dict[str, MultiLabelClassifier]:
    """The four methods of the arena: the reflex and the three correct setups."""
    return {
        "softmax_reflex": SoftmaxReflex(),
        "binary_relevance": BinaryRelevance(threshold=settings.default_threshold),
        "classifier_chain": ClassifierChain(threshold=settings.default_threshold),
        "label_powerset": LabelPowerset(),
    }


def collect_predictions(
    data: MultiLabelData, methods: Mapping[str, MultiLabelClassifier]
) -> dict[str, np.ndarray]:
    """Fit each method on the train split and predict the test split."""
    predictions: dict[str, np.ndarray] = {}
    for name, model in methods.items():
        model.fit(data.x_train, data.y_train)
        predictions[name] = model.predict(data.x_test)
    return predictions


def score_predictions(y_true: np.ndarray, predictions: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Score a set of predictions on the full panel; rows are methods, columns metrics."""
    records = {name: all_metrics(y_true, pred) for name, pred in predictions.items()}
    return pd.DataFrame.from_dict(records, orient="index")[list(PANEL_METRICS)]


def run_arena(data: MultiLabelData, settings: Settings) -> pd.DataFrame:
    """Run the full arena and return the panel sorted by the ranking metric."""
    methods = build_methods(settings)
    predictions = collect_predictions(data, methods)
    frame = score_predictions(data.y_test, predictions)
    return frame.sort_values(RANKING_METRIC, ascending=False)


def main() -> None:
    """Entry point for ``make arena``: generate, fit, score, and print the panel."""
    settings = load_settings()
    data = generate(settings)
    frame = run_arena(data, settings)

    pd.set_option("display.float_format", lambda value: f"{value:0.4f}")
    print("Multi-label arena vs the planted truth")
    print(
        f"  samples={settings.n_samples}  labels={settings.n_labels}  "
        f"ranked by {RANKING_METRIC} (never subset accuracy alone)\n"
    )
    print(frame.to_string())
    reflex = frame.loc["softmax_reflex"]
    best = frame.index[0]
    print(
        f"\nThe softmax reflex lands last by {RANKING_METRIC} "
        f"({reflex[RANKING_METRIC]:.3f}); the winner is {best} "
        f"({frame.loc[best, RANKING_METRIC]:.3f})."
    )
    print("Note: subset accuracy alone would hide most of this; read the whole panel.")


if __name__ == "__main__":
    main()

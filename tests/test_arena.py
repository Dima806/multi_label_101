"""The multi-label setup beats the multi-class reflex on the label-aware panel."""

from src.config import Settings
from src.data.generate import MultiLabelData
from src.evaluation.comparison import RANKING_METRIC, run_arena
from src.metrics.multilabel_metrics import PANEL_METRICS


def test_arena_reports_the_full_panel(data: MultiLabelData, settings: Settings) -> None:
    frame = run_arena(data, settings)
    assert list(frame.columns) == list(PANEL_METRICS)
    assert set(frame.index) == {
        "softmax_reflex",
        "binary_relevance",
        "classifier_chain",
        "label_powerset",
    }
    # The project rule: the panel must carry the label-aware metrics, and the arena must
    # not rank by subset accuracy alone.
    assert {"hamming_loss", "micro_f1", "macro_f1", "sample_f1"}.issubset(frame.columns)
    assert RANKING_METRIC != "subset_accuracy"


def test_multi_label_beats_the_reflex(data: MultiLabelData, settings: Settings) -> None:
    frame = run_arena(data, settings)
    reflex = frame.loc["softmax_reflex"]
    multi_label = frame.drop(index="softmax_reflex")

    # Every correct multi-label method beats the reflex on micro-F1 and macro-F1.
    assert (multi_label["micro_f1"] > reflex["micro_f1"]).all()
    assert (multi_label["macro_f1"] > reflex["macro_f1"]).all()
    # And on subset accuracy, where being able to emit several labels is decisive.
    assert multi_label["subset_accuracy"].max() > reflex["subset_accuracy"]
    # The reflex is never the winner by the ranking metric.
    assert frame.index[0] != "softmax_reflex"

"""Multi-label metrics, implemented from scratch and checked against references.

The whole point of the project lives here: subset accuracy is brutal (it grades
four-of-five exactly as harshly as zero-of-five), while the label-aware metrics
measure partial correctness and per-label behaviour. F1 is computed as
``2*TP / (2*TP + FP + FN)`` with a zero-division convention of 0, which matches
scikit-learn's ``f1_score(..., zero_division=0)`` for the micro, macro, and samples
averages.

All functions take two binary arrays of shape ``(n_samples, n_labels)``.
"""

import numpy as np

PANEL_METRICS: tuple[str, ...] = (
    "subset_accuracy",
    "hamming_loss",
    "micro_f1",
    "macro_f1",
    "sample_f1",
)


def _counts(
    y_true: np.ndarray, y_pred: np.ndarray, axis: int | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """True positives, false positives, and false negatives along ``axis``."""
    true = y_true.astype(bool)
    pred = y_pred.astype(bool)
    tp = np.sum(true & pred, axis=axis)
    fp = np.sum(~true & pred, axis=axis)
    fn = np.sum(true & ~pred, axis=axis)
    return tp, fp, fn


def _f1_from_counts(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray) -> np.ndarray:
    """F1 = 2*TP / (2*TP + FP + FN), defined as 0 where the denominator is 0."""
    denominator = 2 * tp + fp + fn
    numerator = 2 * tp
    return np.divide(
        numerator,
        denominator,
        out=np.zeros(np.shape(denominator), dtype=float),
        where=denominator > 0,
    )


def subset_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact-match accuracy: the fraction of rows whose whole label set matches."""
    return float(np.mean(np.all(y_true == y_pred, axis=1)))


def hamming_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of individual label slots that are wrong."""
    return float(np.mean(y_true != y_pred))


def per_label_f1(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """F1 for each label column independently."""
    tp, fp, fn = _counts(y_true, y_pred, axis=0)
    return _f1_from_counts(tp, fp, fn)


def micro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 over all label decisions pooled together (dominated by frequent labels)."""
    tp, fp, fn = _counts(y_true, y_pred, axis=None)
    return float(_f1_from_counts(tp, fp, fn))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean of the per-label F1 scores (every label weighted equally)."""
    return float(np.mean(per_label_f1(y_true, y_pred)))


def sample_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean of the per-example F1 scores (each row scored over its own labels)."""
    tp, fp, fn = _counts(y_true, y_pred, axis=1)
    return float(np.mean(_f1_from_counts(tp, fp, fn)))


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute the full panel as a name-to-value mapping."""
    return {
        "subset_accuracy": subset_accuracy(y_true, y_pred),
        "hamming_loss": hamming_loss(y_true, y_pred),
        "micro_f1": micro_f1(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "sample_f1": sample_f1(y_true, y_pred),
    }

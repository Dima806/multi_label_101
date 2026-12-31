"""Plotting and artifact helpers used by the notebooks and the Streamlit app.

Every figure is saved as a PNG under ``outputs/figures`` and every numeric or textual
result as JSON under ``outputs/data``, so the Medium article and the README can cite
exact files. Charts use the Okabe-Ito colourblind-safe palette and are sized and
labelled for readability. Hamming loss is "lower is better"; the arena heatmap turns
every metric into a common "greener is better" goodness scale so the colour never
misleads, while the printed numbers stay raw.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.data.generate import empirical_label_correlation
from src.metrics.multilabel_metrics import per_label_f1

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = REPO_ROOT / "outputs" / "figures"
DATA_DIR = REPO_ROOT / "outputs" / "data"

# Okabe-Ito colourblind-safe palette.
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442"]
LOWER_IS_BETTER = frozenset({"hamming_loss"})

Predictions = Mapping[str, np.ndarray]


def set_style() -> None:
    """Apply a consistent, readable matplotlib style. Call once per notebook."""
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def save_fig(fig: Figure, name: str) -> Path:
    """Save a figure as a PNG under outputs/figures and return its path."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialise {type(value)!r} to JSON")


def save_json(data: Any, name: str) -> Path:
    """Save a result (dict, list, DataFrame) as JSON under outputs/data."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.json"
    payload = data.to_dict(orient="index") if isinstance(data, pd.DataFrame) else data
    with path.open("w") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)
    return path


def correlation_heatmap(matrix: np.ndarray, label_names: Sequence[str], title: str) -> Figure:
    """Heatmap of a label correlation matrix, annotated with values."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    ax.set_xticks(range(len(label_names)), labels=label_names, rotation=45, ha="right")
    ax.set_yticks(range(len(label_names)), labels=label_names)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if abs(value) > 0.55 else "black",
                fontsize=9,
            )
    ax.set_title(title)
    ax.grid(visible=False)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="correlation")
    return fig


def observed_correlation_heatmap(
    labels: np.ndarray, label_names: Sequence[str], title: str
) -> Figure:
    """Heatmap of the realised (observed) label co-occurrence correlation."""
    return correlation_heatmap(empirical_label_correlation(labels), label_names, title)


def cardinality_hist(labels: np.ndarray, title: str) -> Figure:
    """Distribution of the number of labels per example."""
    counts = labels.sum(axis=1)
    n_labels = labels.shape[1]
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    bins = (np.arange(n_labels + 2) - 0.5).tolist()
    ax.hist(counts, bins=bins, color=PALETTE[0], edgecolor="white")
    ax.set_xticks(range(n_labels + 1))
    ax.set_xlabel("labels per example")
    ax.set_ylabel("number of examples")
    ax.set_title(f"{title}\n(mean = {counts.mean():.2f} labels per example)")
    return fig


def label_frequency_bars(labels: np.ndarray, label_names: Sequence[str]) -> Figure:
    """Per-label prevalence, showing the planted imbalance."""
    rates = labels.mean(axis=0)
    order = np.argsort(rates)[::-1]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.bar(range(len(label_names)), rates[order], color=PALETTE[2], edgecolor="white")
    ax.set_xticks(
        range(len(label_names)), labels=[label_names[i] for i in order], rotation=45, ha="right"
    )
    ax.set_ylabel("prevalence (base rate)")
    ax.set_title("Label imbalance: some labels are common, some are rare")
    for rank, idx in enumerate(order):
        ax.text(rank, rates[idx] + 0.01, f"{rates[idx]:.2f}", ha="center", fontsize=9)
    return fig


def cardinality_comparison_bars(
    y_true: np.ndarray, predictions: Predictions, title: str
) -> Figure:
    """Mean labels per example for the truth and each method (exposes the one-winner cap)."""
    names = ["true"] + list(predictions)
    means = [float(y_true.sum(axis=1).mean())] + [
        float(pred.sum(axis=1).mean()) for pred in predictions.values()
    ]
    colors = [PALETTE[6]] + [PALETTE[i % len(PALETTE)] for i in range(len(predictions))]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(names, means, color=colors, edgecolor="white")
    ax.axhline(1.0, color="black", ls="--", lw=1.0, label="one-label ceiling")
    ax.set_ylabel("mean labels per example")
    ax.set_title(title)
    ax.set_xticks(range(len(names)), labels=names, rotation=30, ha="right")
    for i, value in enumerate(means):
        ax.text(i, value + 0.03, f"{value:.2f}", ha="center", fontsize=9)
    ax.legend()
    return fig


def metric_panel_bars(frame: pd.DataFrame) -> Figure:
    """Grouped bars for the higher-is-better metrics across methods."""
    metrics = [m for m in ("subset_accuracy", "micro_f1", "macro_f1", "sample_f1") if m in frame]
    methods = list(frame.index)
    width = 0.8 / len(metrics)
    positions = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for i, metric in enumerate(metrics):
        ax.bar(
            positions + i * width,
            frame[metric].to_numpy(),
            width,
            label=metric,
            color=PALETTE[i % len(PALETTE)],
            edgecolor="white",
        )
    ax.set_xticks(
        positions + width * (len(metrics) - 1) / 2, labels=methods, rotation=20, ha="right"
    )
    ax.set_ylabel("score (higher is better)")
    ax.set_title("The panel: every method on every higher-is-better metric")
    ax.legend(ncol=len(metrics), fontsize=9)
    return fig


def arena_heatmap(frame: pd.DataFrame) -> Figure:
    """Annotated heatmap of the full panel, coloured so greener is always better."""
    metrics = list(frame.columns)
    methods = list(frame.index)
    goodness = np.zeros((len(methods), len(metrics)))
    for j, metric in enumerate(metrics):
        column = frame[metric].to_numpy(dtype=float)
        span = column.max() - column.min()
        scaled = np.full_like(column, 0.5) if span == 0 else (column - column.min()) / span
        goodness[:, j] = 1.0 - scaled if metric in LOWER_IS_BETTER else scaled
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.imshow(goodness, cmap="Greens", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(metrics)), labels=metrics, rotation=20, ha="right")
    ax.set_yticks(range(len(methods)), labels=methods)
    for i in range(len(methods)):
        for j in range(len(metrics)):
            raw = frame.iloc[i, j]
            ax.text(
                j,
                i,
                f"{raw:.3f}",
                ha="center",
                va="center",
                color="black" if goodness[i, j] < 0.6 else "white",
                fontsize=9,
            )
    ax.set_title("The arena: greener is better (hamming loss inverted)")
    ax.grid(visible=False)
    return fig


def per_label_f1_bars(
    y_true: np.ndarray, predictions: Predictions, label_names: Sequence[str]
) -> Figure:
    """Per-label F1 for each method, revealing which labels each method handles."""
    methods = list(predictions)
    width = 0.8 / len(methods)
    positions = np.arange(len(label_names))
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    for i, method in enumerate(methods):
        scores = per_label_f1(y_true, predictions[method])
        ax.bar(
            positions + i * width,
            scores,
            width,
            label=method,
            color=PALETTE[i % len(PALETTE)],
            edgecolor="white",
        )
    ax.set_xticks(
        positions + width * (len(methods) - 1) / 2, labels=label_names, rotation=45, ha="right"
    )
    ax.set_ylabel("per-label F1")
    ax.set_title("Per-label F1 for each method")
    ax.legend(fontsize=9)
    return fig


def micro_macro_bars(frame: pd.DataFrame) -> Figure:
    """Micro-F1 versus macro-F1 per method: the gap is the imbalance penalty."""
    methods = list(frame.index)
    positions = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.bar(
        positions - 0.2,
        frame["micro_f1"].to_numpy(),
        0.4,
        label="micro-F1",
        color=PALETTE[0],
        edgecolor="white",
    )
    ax.bar(
        positions + 0.2,
        frame["macro_f1"].to_numpy(),
        0.4,
        label="macro-F1",
        color=PALETTE[3],
        edgecolor="white",
    )
    ax.set_xticks(positions, labels=methods, rotation=20, ha="right")
    ax.set_ylabel("F1")
    ax.set_title("Micro-F1 flatters frequent labels; macro-F1 exposes rare ones")
    ax.legend()
    return fig


def correlation_effect_line(
    x_values: Sequence[float],
    series: Mapping[str, Sequence[float]],
    xlabel: str,
    ylabel: str,
    title: str,
) -> Figure:
    """Line plot of a metric against a swept quantity (for example correlation strength)."""
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    for i, (name, values) in enumerate(series.items()):
        ax.plot(x_values, values, marker="o", label=name, color=PALETTE[i % len(PALETTE)], lw=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    return fig

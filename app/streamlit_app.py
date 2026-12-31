"""Streamlit app for multi_label_101.

Four tabs mirror the notebooks: a label lab, the one-winner demo, the metric board,
and the correlation effect. Run it with ``make run``. Nothing here is executed in CI;
it is a hands-on companion to the measured story.
"""

import numpy as np
import streamlit as st

from src import visualisation as viz
from src.config import load_settings
from src.data.generate import generate
from src.evaluation.comparison import build_methods, collect_predictions, score_predictions
from src.metrics.multilabel_metrics import macro_f1
from src.models.binary_relevance import BinaryRelevance
from src.models.classifier_chains import EnsembleClassifierChain
from src.models.multiclass import SoftmaxReflex

st.set_page_config(page_title="Multi-Label 101", layout="wide")
viz.set_style()
SETTINGS = load_settings()


@st.cache_data
def arena_panel(label_signal: float, seed: int):
    """Fit the four arena methods and score the panel (cached per slider value)."""
    settings = SETTINGS.model_copy(update={"label_signal": label_signal, "seed": seed})
    data = generate(settings)
    methods = build_methods(settings)
    predictions = collect_predictions(data, methods)
    return score_predictions(data.y_test, predictions).sort_values("macro_f1", ascending=False)


@st.cache_data
def correlation_sweep(levels: tuple[float, ...], seed: int):
    """Macro-F1 of binary relevance vs an ensemble of chains across correlation levels."""
    binary, chains = [], []
    for level in levels:
        settings = SETTINGS.model_copy(update={"label_signal": level, "seed": seed})
        data = generate(settings)
        relevance = BinaryRelevance().fit(data.x_train, data.y_train)
        ensemble = EnsembleClassifierChain(n_chains=5, seed=seed).fit(data.x_train, data.y_train)
        binary.append(macro_f1(data.y_test, relevance.predict(data.x_test)))
        chains.append(macro_f1(data.y_test, ensemble.predict(data.x_test)))
    return binary, chains


st.title("Multi-Label 101")
st.caption("Your labels aren't mutually exclusive, and your softmax assumes they are.")

lab, winner, board, effect = st.tabs(
    ["Label lab", "One-winner demo", "Metric board", "Correlation effect"]
)

with lab:
    st.subheader("Plant a multi-label target and look at the label sets")
    strength = st.slider("label correlation strength", 0.0, 4.0, float(SETTINGS.label_signal), 0.1)
    data = generate(SETTINGS.model_copy(update={"label_signal": strength}))
    planted, observed, shape = st.columns(3)
    with planted:
        st.pyplot(
            viz.correlation_heatmap(data.planted_corr, data.label_names, "Planted correlation")
        )
    with observed:
        st.pyplot(
            viz.observed_correlation_heatmap(
                data.y_train, data.label_names, "Observed correlation"
            )
        )
    with shape:
        st.pyplot(viz.cardinality_hist(data.y_train, "Labels per example"))
    st.write("A few examples and their true label sets:")
    for row in data.y_train[:8]:
        tags = [data.label_names[i] for i in np.flatnonzero(row)]
        st.write("- " + (", ".join(tags) if tags else "(no labels)"))

with winner:
    st.subheader("The softmax reflex can only pick one")
    data = generate(SETTINGS)
    reflex = SoftmaxReflex().fit(data.x_train, data.y_train)
    probabilities = reflex.predict_proba(data.x_test)
    multi = np.flatnonzero(data.y_test.sum(axis=1) >= 2)
    index = int(
        st.number_input(
            "example index (defaults to one with several labels)",
            0,
            len(data.x_test) - 1,
            int(multi[0]) if multi.size else 0,
        )
    )
    truth = [data.label_names[i] for i in np.flatnonzero(data.y_test[index])]
    chosen = data.label_names[int(probabilities[index].argmax())]
    st.write(f"**True labels:** {', '.join(truth) if truth else '(none)'}")
    st.write(f"**Reflex predicts exactly one:** {chosen}")
    figure, axis = viz.plt.subplots(figsize=(7.5, 4.0))
    axis.bar(data.label_names, probabilities[index], color=viz.PALETTE[0], edgecolor="white")
    axis.set_ylabel("softmax probability")
    axis.set_title("Softmax competes the labels and sums to one")
    axis.set_xticks(range(len(data.label_names)), labels=data.label_names, rotation=45, ha="right")
    st.pyplot(figure)

with board:
    st.subheader("Read the whole panel, never subset accuracy alone")
    frame = arena_panel(float(SETTINGS.label_signal), SETTINGS.seed)
    st.dataframe(frame.round(4))
    st.pyplot(viz.metric_panel_bars(frame))
    st.pyplot(viz.arena_heatmap(frame))

with effect:
    st.subheader("Chains pull ahead as the planted correlation grows")
    sweep_levels = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
    binary_scores, chain_scores = correlation_sweep(sweep_levels, SETTINGS.seed)
    st.pyplot(
        viz.correlation_effect_line(
            sweep_levels,
            {"binary_relevance": binary_scores, "ensemble_chain": chain_scores},
            "label correlation strength",
            "macro-F1",
            "Modelling correlation pays exactly when labels correlate",
        )
    )

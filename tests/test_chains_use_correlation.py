"""Classifier chains beat binary relevance when the labels carry planted correlation."""

from src.data.generate import MultiLabelData
from src.metrics.multilabel_metrics import macro_f1
from src.models.binary_relevance import BinaryRelevance
from src.models.classifier_chains import ClassifierChain


def test_chain_beats_binary_relevance_on_macro_f1(data: MultiLabelData) -> None:
    relevance = BinaryRelevance().fit(data.x_train, data.y_train)
    chain = ClassifierChain().fit(data.x_train, data.y_train)

    relevance_macro = macro_f1(data.y_test, relevance.predict(data.x_test))
    chain_macro = macro_f1(data.y_test, chain.predict(data.x_test))

    # The chain conditions each label on earlier ones, so it recovers co-occurrence the
    # independent per-label classifiers cannot. The margin is comfortably above noise.
    assert chain_macro > relevance_macro + 0.01

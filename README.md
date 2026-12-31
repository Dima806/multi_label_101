# Multi-Label 101

> Your labels aren't mutually exclusive, and your softmax assumes they are.

A hands-on arena, built on a target you generate from a known label process with known label
correlations, that shows a mistake hiding in a huge share of real classification problems. A
support ticket is *billing* and *cancellation*. An article is *politics* and *economics*. A chest
X-ray shows several findings. These are **multi-label** problems: one example can carry several
labels at once. Yet they get run through the **multi-class** toolkit, a softmax that is forced to
pick one winner and an accuracy that only counts a prediction correct if the whole label set is
exactly right. This project proves, measured against planted truth, what that costs and how to fix
it, on two CPU cores with free open-source tools.

Runs on a 2-CPU / 8 GB GitHub Codespace, CPU only, no GPU, no API keys, no scraping.

## The one-sentence version

Use **sigmoids per label**, not a softmax; pick **binary relevance** when labels are independent and
**classifier chains** when they correlate; and report the **label-aware panel** (Hamming loss, and
micro, macro, and per-sample F1), never subset accuracy alone.

## What this shows (measured, not asserted)

1. **A softmax can only pick one.** The reflex emits exactly one label per example by construction,
   so it structurally cannot express a multi-label target. (See `test_softmax_caps_at_one.py`.)
2. **Accuracy becomes subset accuracy, which is brutal.** Exact-match accuracy grades a four-of-five
   prediction exactly as harshly as zero-of-five.
3. **Binary relevance fixes the architecture.** One sigmoid per label lifts every label-aware
   metric, though it still ignores correlation.
4. **Chains model the correlation.** A classifier chain's macro-F1 advantage over binary relevance
   grows as the planted correlation grows.
5. **The metrics disagree.** Micro-F1 is flattered by frequent labels, macro-F1 exposes rare ones,
   and Hamming loss can even reward a model that under-predicts. The metric you report decides the
   conclusion.

## Results: the arena against the planted truth

Four methods, the full panel, ranked by macro-F1 (never subset accuracy alone):

| method | subset acc | hamming loss | micro-F1 | macro-F1 | sample-F1 |
|---|---|---|---|---|---|
| **classifier_chain** | 0.184 | 0.286 | 0.473 | **0.258** | 0.376 |
| label_powerset | 0.181 | 0.287 | 0.463 | 0.222 | 0.358 |
| binary_relevance | 0.121 | 0.272 | 0.425 | 0.205 | 0.348 |
| softmax_reflex | 0.065 | 0.280 | 0.393 | 0.119 | 0.340 |

The reflex is last on subset accuracy, micro-F1, and macro-F1 by wide margins. Note the trap in the
Hamming column: the sparse one-label reflex (0.280) is not the worst, because predicting one label
keeps most of the zero slots right. That is exactly why you read the whole panel.

![The arena](outputs/figures/05_arena_heatmap.png)

![Chains pull ahead as correlation grows](outputs/figures/03_correlation_effect.png)

All 16 figures live in [outputs/figures/](outputs/figures/); the numbers behind them are saved as
JSON in [outputs/data/](outputs/data/).

## Quickstart

```bash
make setup       # install uv if needed, sync deps, register the Jupyter kernel
make arena       # fit all methods and print the full-metric comparison
make test        # run the test suite
make notebooks   # execute notebooks 01-06 in place
make run         # launch the Streamlit app
make ci          # sync + lint + guardrails + test (what CI runs)
```

Everything goes through `uv`; `make help` lists every target.

## The notebooks

1. **01 One Winner Is Not Enough** - plant the target, run the reflex, watch it collapse to one
   label while accuracy turns into subset accuracy.
2. **02 Binary Relevance** - one sigmoid per label lifts the architecture ceiling; measure the jump.
3. **03 Label Correlations and Chains** - chains and powerset model dependence; the chain advantage
   grows with correlation; a single chain is a gamble on label order; the powerset explodes.
4. **04 The Metrics That Disagree** - micro vs macro, per-label F1 vs prevalence, and how Hamming
   loss can flatter the reflex.
5. **05 The Arena** - the whole story in one place, and how the ranking changes with the metric.
6. **06 What To Actually Do** - the checklist: recognise multi-label, use sigmoids, pick by
   correlation, report the panel.

## The metric panel

- **subset accuracy** (exact match): the whole set must match; four-of-five scores as zero-of-five.
- **hamming loss**: fraction of individual label slots that are wrong (lower is better).
- **micro-F1**: pools every label decision; dominated by the frequent labels.
- **macro-F1**: averages per-label F1 equally; exposes rare-label failure.
- **sample-F1**: F1 per example, averaged over examples.

All five are implemented from scratch in [src/metrics/multilabel_metrics.py](src/metrics/multilabel_metrics.py)
and checked against scikit-learn in the tests.

## How the target is planted

The generator in [src/data/generate.py](src/data/generate.py) draws features, gives each label a
feature-driven score, and adds a shared latent with a planted correlation matrix so some labels
travel together and some exclude each other. Per-label base rates, cardinality, imbalance,
correlations, and the seed all live in [config/settings.yaml](config/settings.yaml). Because the
process is known, every model and metric is scored against the truth. The latent is weighted
heavily on purpose, so the correlations carry real information beyond the features, which is what
lets classifier chains beat binary relevance.

## Related projects

Part of a series of hands-on, CPU-only data science arenas by [Dima806](https://github.com/Dima806).
The most relevant here:

- [ordinal_regression_101](https://github.com/Dima806/ordinal_regression_101) - the sibling project:
  the other common "wrong target type," ordered categories modelled as plain classes or plain
  regression.
- [metrics_101](https://github.com/Dima806/metrics_101) - the numbers everyone reports and few can
  defend, from the confusion matrix through F1, ROC AUC, and log loss.
- [naive_bayes_101](https://github.com/Dima806/naive_bayes_101) - a from-scratch multi-class
  classifier, the baseline this project contrasts against.
- [feature_engineering_arena](https://github.com/Dima806/feature_engineering_arena) - the shared
  arena methodology on planted tabular signal.
- [class_weights_arena](https://github.com/Dima806/class_weights_arena) - how reweighting the loss
  reshapes a boundary under imbalance, the force behind the micro/macro gap here.
- [sampling_arena](https://github.com/Dima806/sampling_arena) - eight strategies for class
  imbalance, the per-label problem each binary classifier faces.
- [threshold_lab](https://github.com/Dima806/threshold_lab) - turning a probability into an action,
  the per-label threshold tuning this project leaves as a next step.

## Development

```bash
make lint        # ruff format, ruff check, ty
make guardrails  # vulture (dead-code inventory) + convention checks
make test-cov    # tests with coverage
```

Conventions are enforced mechanically by [tools/check_conventions.py](tools/check_conventions.py):
no em dashes, uv only (no pip/conda/poetry), notebooks named 01 to 06, and the project rule that the
arena must report the label-aware panel and never rank by subset accuracy alone.

## License

[Apache-2.0](LICENSE).

# CLAUDE.md: multi_label_101

Guidance for AI agents and human contributors working in this repository. Read it
before writing code, notebooks, or prose. It encodes what this project is, the claim
it proves, how the repo is laid out, how to run things, and the rules that are
mechanically enforced. When in doubt, the PRD at `.llm/PRD_multi_label_101.md` is the
source of truth; this file is its working summary.

---

## 1. What this project is

An educational "101" portfolio project for a data science audience, shipped as a
GitHub repository plus a short Medium article. It is a hands-on **arena** built on a
**synthetic target generated from a known label process with known label
correlations**, so every model and every metric can be scored against planted truth.

It is the sibling of `ordinal_regression_101`: both are "the target type is
mismodeled" stories. This one owns the **multi-label** target type, its methods, and
its metric panel. Everything runs on a **2-CPU / 8 GB GitHub Codespace, CPU only, no
GPU, no API keys, no scraping**, using free open-source tools.

### The thesis

A large fraction of real classification is **multi-label**: one example can carry
several labels at once (a ticket is "billing" and "cancellation", an article is
"politics" and "economics", an X-ray shows several findings). The reflex is to reach
for the **multi-class** toolkit: a **softmax** output that competes the classes and
sums to one, and an **accuracy** that checks the single predicted class. Applied to a
multi-label target this breaks twice:

- **Softmax structurally emits at most one label.** It normalizes outputs to compete
  and sum to one, so it caps the model at one label per example no matter how many are
  true. The correct output is independent **sigmoids**, one yes/no per label, with
  per-label thresholds.
- **Accuracy silently becomes subset (exact-match) accuracy.** It then demands the
  predicted label set equal the true set exactly, so four-of-five correct scores the
  same as zero-of-five. It cannot tell a nearly-right model from a useless one.

The fix is the multi-label setup (sigmoids per label) scored on the **label-aware
panel**: subset accuracy, Hamming loss, and micro, macro, and per-sample F1, never
subset accuracy alone. Label **correlation** is the extra lever: binary relevance
ignores it; classifier chains and label powerset model it.

### The three misunderstandings this corrects

1. **Softmax for multi-label.** Keeping the softmax caps the model at one label. Use
   independent sigmoids with per-label thresholds.
2. **Reporting subset accuracy.** Exact-match accuracy grades a near-right prediction
   as entirely wrong. The label-aware metrics measure partial correctness and per-label
   behavior.
3. **Ignoring label correlations.** Whether you model co-occurrence (chains, powerset)
   or ignore it (binary relevance) changes accuracy; and micro-F1 vs macro-F1 can
   disagree sharply on imbalanced labels, so reporting one F1 variant draws the wrong
   conclusion.

---

## 2. Core concepts (keep these straight)

- **Multi-class vs multi-label.** Multi-class: exactly one of K mutually exclusive
  classes. Multi-label: any subset of K labels, independently.
- **Softmax vs sigmoid.** Softmax competes labels and sums to one, giving at most one
  winner. Multi-label output is K independent sigmoids plus per-label thresholds.
- **The metric panel.**
  - **Subset (exact-match) accuracy:** whole set must match; 4-of-5 graded as 0-of-5.
    Brutal and misleading on multi-label.
  - **Hamming loss:** fraction of wrong label slots; per-label error.
  - **micro-F1:** pools all label decisions; dominated by the frequent labels.
  - **macro-F1:** averages per-label F1 equally; exposes rare-label failure.
  - **sample (per-example) F1:** F1 computed per example, then averaged.
- **Label correlation and the three correct methods.**
  - **Binary relevance:** one independent classifier per label. Fixes the architecture,
    ignores correlation.
  - **Classifier chains:** condition each label's classifier on earlier labels'
    predictions. Cheap, captures correlation, is sensitive to label order.
  - **Label powerset:** treat each observed label-set as one class. Captures correlation
    fully, explodes combinatorially as distinct label-sets grow.
- **Metric choice is itself a decision.** Match it to the cost: Hamming for per-label
  error, macro-F1 when rare labels matter, subset accuracy only when the whole set must
  be exactly right.

---

## 3. Stack and environment

- **Python:** 3.11+ (`requires-python = ">=3.11"`).
- **Package manager:** `uv` only. Never `pip install`, `conda`, or `poetry`. Every
  command runs through `uv run ...`; dependencies live in `pyproject.toml` and are
  locked in `uv.lock` (committed).
- **Runtime:** 2 CPU cores, 8 GB RAM, CPU only, no GPU. Each notebook must run in
  under 3 minutes.
- **Data:** primarily synthetic with a planted label process. An optional notebook may
  use a small **keyless, open** multi-label dataset. No scraping, no registration, no
  API keys.
- **Runtime dependencies:** `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`,
  `plotly`, `streamlit`, `pydantic`, `pydantic-settings`, `pyyaml`.
- **Optional (`extra`):** `scikit-multilearn` (cross-check only; never required for the
  core results or tests).
- **Dev dependencies:** `pytest`, `pytest-cov`, `ruff`, `ty`, `vulture`, `jupyter`,
  `ipykernel`, `nbconvert`, `nbclient`.

Version pins are defined in `pyproject.toml`; treat that file as the single source of
truth for versions and do not duplicate pins elsewhere.

---

## 4. Repository layout

```
multi_label_101/
├── .devcontainer/devcontainer.json
├── .github/workflows/ci.yml
├── .claude/
│   ├── CLAUDE.md                     (this file)
│   └── skills/caveman.md             (terse, code-first working mode)
├── config/settings.yaml              (#labels, correlations, cardinality, imbalance, seeds)
├── notebooks/
│   ├── 01_one_winner_is_not_enough.ipynb
│   ├── 02_binary_relevance.ipynb
│   ├── 03_label_correlations_and_chains.ipynb
│   ├── 04_the_metrics_that_disagree.ipynb
│   ├── 05_the_arena.ipynb
│   └── 06_what_to_actually_do.ipynb
├── src/
│   ├── config.py                     (pydantic-settings, loads config/settings.yaml)
│   ├── data/generate.py              (KNOWN per-label truth + PLANTED label correlations)
│   ├── models/
│   │   ├── _base.py                  (shared logistic-regression base estimator helper)
│   │   ├── multiclass.py             (the softmax reflex: one winner)
│   │   ├── binary_relevance.py       (one classifier per label, ignores correlation)
│   │   ├── classifier_chains.py      (ClassifierChain + EnsembleClassifierChain: model correlation)
│   │   └── label_powerset.py         (label-sets as classes; captures correlation, explodes)
│   ├── metrics/multilabel_metrics.py (subset acc, Hamming, micro/macro/sample F1, FROM SCRATCH)
│   ├── evaluation/comparison.py      (arena harness vs the planted truth)
│   └── visualisation.py
├── app/streamlit_app.py
├── tools/
│   ├── check_conventions.py          (house + project convention checks)
│   └── vulture_whitelist.py
├── tests/
│   ├── test_generate.py
│   ├── test_softmax_caps_at_one.py
│   ├── test_metrics.py
│   ├── test_chains_use_correlation.py
│   └── test_arena.py
├── outputs/
│   ├── figures/                      (PNG figures from the notebooks, 16 of them)
│   └── data/                         (JSON results behind each figure)
├── pyproject.toml
├── uv.lock
├── Makefile
├── README.md
└── LICENSE                           (Apache-2.0)
```

Note on imports: `src/` is a regular package imported as `src.*` (for example
`from src.metrics.multilabel_metrics import hamming_loss`). The project is a **virtual
(non-installed) uv project**; the repo root is put on the path by pytest
(`pythonpath = ["."]`) and by `python -m` for the arena. Notebooks run with their own
directory as the working directory, so a notebook that imports `src.*` must add the
repo root to `sys.path` itself.

---

## 5. The components (all built from scratch)

Build these as readable, teaching-grade implementations. "From scratch" means the core
logic is written out (sigmoids and thresholds, the chain, the powerset mapping, each
metric formula), not delegated to a library call that hides the point. scikit-learn is
fine for the underlying per-label base estimator (shared in `src/models/_base.py`);
`scikit-multilearn` is for optional cross-checks only.

- **Planted generator (`src/data/generate.py`).** Each example's label set comes from a
  known process: per-label base rates, per-label dependence on features, and a planted
  correlation structure between labels (some travel together, some exclude each other).
  Knobs for label count, cardinality (labels per example), imbalance, correlation, and
  seed. Because the truth and the dependence are known, everything can be scored against
  them. The shared latent that carries the correlations is weighted heavily on purpose
  (`feature_signal: 0.6`, `label_signal: 2.8` in config) so the correlations hold real
  information beyond the features, which is what lets chains beat binary relevance.
- **The multi-class reflex (`models/multiclass.py`).** Softmax-and-argmax applied to the
  multi-label target, built so the reader sees it structurally emit at most one label and
  sees "accuracy" become subset accuracy.
- **Binary relevance (`models/binary_relevance.py`).** One independent binary classifier
  per label. The simplest correct setup; ignores correlation.
- **Classifier chains (`models/classifier_chains.py`).** Each label's classifier
  conditions on earlier labels' predictions. A single chain depends on label order, so
  `EnsembleClassifierChain` averages several random orders. The default order is
  adjacency-aware, which is a good single order for the planted (nearby-label) correlations.
- **Label powerset (`models/label_powerset.py`).** Each observed label-set is a class.
  Tie its behavior explicitly to the number of distinct label-sets (great when small,
  explosive when large).
- **The metric panel (`metrics/multilabel_metrics.py`).** Subset accuracy, Hamming loss,
  micro/macro/sample F1, each from scratch and checked against references.
- **The arena (`evaluation/comparison.py`).** Fits all methods and scores them on the
  full panel against the planted truth. Entry point for `make arena`
  (`python -m src.evaluation.comparison`).

---

## 6. Notebooks (01 to 06, each under 3 minutes)

1. **01 One Winner Is Not Enough.** Plant a multi-label target, run the softmax
   pipeline, show it emitting one label where several are true, and show subset accuracy
   grading near-right as entirely wrong. Both architecture and metric are the wrong shape.
2. **02 Binary Relevance.** One classifier per label; the model now expresses several
   labels; measure the jump on the label-aware panel; note it still ignores correlation.
3. **03 Label Correlations and Chains.** Chains and powerset capture the planted
   co-occurrence that binary relevance misses; measure the gain where labels correlate and
   the powerset cost where label-sets proliferate.
4. **04 The Metrics That Disagree.** Compute the whole panel on the same predictions and
   show them telling different stories: subset accuracy harsh, micro-F1 flattered by
   frequent labels, macro-F1 exposing the rare ones.
5. **05 The Arena (showpiece).** Score the reflex, binary relevance, chains, and powerset
   on the full panel against planted truth: the reflex loses on every label-aware metric;
   correlation-aware methods win where labels correlate.
6. **06 What to Actually Do.** The honest framework: recognize multi-label; use sigmoids
   and per-label thresholds, not softmax; pick binary relevance when labels are roughly
   independent and chains when they correlate; avoid powerset unless the label-set space
   is small; report the metric that matches the cost, never subset accuracy alone. Say
   when a problem really is multi-class.

Every notebook saves its figures as PNG via `viz.save_fig` to `outputs/figures/` and its
numeric and textual results as JSON via `viz.save_json` to `outputs/data/`. There are 16
figures in total, with a hard cap of 19, so a new figure replaces an existing one rather
than pushing the count past the cap. `make notebooks` executes all six in place.

---

## 7. How to work (commands)

All work goes through the Makefile; run `make help` for the list. Core targets:

- `make setup` : first-time setup (install `uv` if missing, `uv sync --all-extras`,
  register the Jupyter kernel).
- `make sync` : sync dependencies (`uv sync --all-extras`).
- `make lint` : `format` + `check` + `typecheck` (ruff format, ruff check --fix, ty).
- `make format` / `make check` / `make typecheck` : the individual steps.
- `make test` : `uv run pytest`.
- `make test-cov` : pytest with coverage.
- `make arena` : fit all methods and run the full-metric comparison.
- `make notebooks` : execute every `notebooks/0*.ipynb` (180 s timeout each).
- `make guardrails` : `deadcode` + `conventions` (see below).
- `make run` : launch the Streamlit app.
- `make lab` : launch JupyterLab.
- `make ci` : `sync` + `lint` + `guardrails` + `test` (what CI runs).
- `make dev` : fast loop (`lint` + `test`).
- `make clean` / `make reset` : clean caches / also remove `.venv`.

---

## 8. Guardrails (mechanical, not prose)

These are enforced by tooling, not by reviewer judgement. CI (`make ci`) must be green.

- **Lint and types:** `make lint` runs `ruff format`, `ruff check --fix`, and `ty check`.
  Zero errors.
- **Dead code:** `make deadcode` runs `vulture` as an **inventory to review**, not an
  auto-delete. The whitelist `tools/vulture_whitelist.py` is hand-checked; do not add
  entries to silence real dead code.
- **Conventions:** `make conventions` runs `tools/check_conventions.py`, which enforces
  the house and project rules, including:
  - **No em dashes** anywhere in the repo (use `-`, `,`, `:`, or reword). This file and
    all generated files obey it.
  - **uv-only:** no `pip` / `conda` / `poetry` invocations in code, Makefile, or docs.
  - **Notebooks named 01 to 06** with the expected slugs.
  - **MULTILABEL-METRIC-NOT-ACCURACY:** the arena and any multi-label evaluation must
    report the label-aware panel (Hamming plus micro/macro/sample F1). Ranking methods by
    subset accuracy alone is **rejected** with zero findings tolerated.

---

## 9. Testing and acceptance

Tests verify **required behaviour against planted truth**, not that a function was called
a certain way. The suite must assert:

- **Planted truth is correct** (`test_generate.py`): per-label base rates and the planted
  correlation structure come out as configured.
- **One-winner cap** (`test_softmax_caps_at_one.py`): the softmax reflex cannot emit more
  than one label, by construction.
- **From-scratch metrics match references** (`test_metrics.py`): Hamming and
  micro/macro/sample F1 agree with trusted references; subset accuracy is shown to be
  harsh (4-of-5 equals 0-of-5).
- **Chains use correlation** (`test_chains_use_correlation.py`): classifier chains beat
  binary relevance when the planted labels correlate.
- **Multi-label beats the reflex** (`test_arena.py`): every multi-label method beats the
  multi-class reflex on micro-F1 and macro-F1, and the best beats it on subset accuracy.
  These are the robust, mechanistically guaranteed comparisons.

**The Hamming nuance (taught, not hidden).** The reflex predicts exactly one label, so on a
sparse target it keeps most zero slots right and can beat a multi-label method on Hamming
loss (binary relevance has the lowest Hamming in the default arena). That is why
`test_arena.py` asserts the reflex loses on the F1 family and subset accuracy, not on
Hamming, and why notebooks 04 and 05 show Hamming can flatter an under-predicting model. It
reinforces the rule rather than breaking it: read the whole panel.

**WITHHOLD rule.** A multi-label result reported only on subset accuracy **fails**. The
label-aware panel must be present. An accuracy-only evaluation of a multi-label target is
not acceptable, in code, tests, notebooks, or the app.

### Success criteria (from the PRD)

| Criterion | Threshold |
|---|---|
| Planted labels | Per-label truth and planted correlations correct (asserted) |
| One-winner cap | Softmax reflex cannot emit more than one label (asserted) |
| Subset-accuracy harshness | 4-of-5 graded equal to 0-of-5 (demonstrated) |
| From-scratch metrics | Hamming and micro/macro/sample F1 match references (asserted) |
| Chains use correlation | Chains beat binary relevance under correlation (asserted) |
| Powerset tradeoff | Powerset captures correlation but explodes with label-set count (demonstrated) |
| Multi-label beats reflex | Multi-label beats the reflex on label-aware metrics (asserted) |
| Metric disagreement | micro-F1 and macro-F1 diverge on imbalanced labels (demonstrated) |
| Conventions | `make conventions` passes with zero findings |
| Lint and test | `make lint` and `make test` pass, zero errors |
| Notebooks | Each runs under 3 minutes on a 2-CPU Codespace |

---

## 10. Conventions and house style

- **No em dashes.** Enforced; see guardrails.
- **uv-only** for every command and dependency.
- **From scratch** for the models and metrics that carry the teaching load; libraries
  only for the base estimator and optional cross-checks.
- **Reproducible:** everything that samples takes a seed; the label process is seeded via
  `config/settings.yaml`. The asserted results (one-winner cap, metric agreement,
  chains-beat-binary-relevance, multi-label-beats-reflex) are deterministic given the
  seed.
- **Config:** read knobs from `config/settings.yaml` through `src/config.py`
  (pydantic / pydantic-settings). Do not hardcode label counts, correlations, or seeds in
  notebooks or models; pass them through config.
- **Style:** ruff-formatted, line length 99, import order enforced by ruff (`I`). Type
  hints on public functions; `ty` must pass on `src/`.
- **Naming:** keep the vocabulary precise. "label" (one of K, multi-label) is not
  "class" (one of K, mutually exclusive). "subset accuracy" is not "accuracy". Use
  "sigmoid"/"per-label threshold" for the correct output, "softmax"/"argmax" for the
  reflex.
- **Honesty:** present method weaknesses (chain order sensitivity, powerset explosion)
  as measured facts, not as free wins. The planted process is the basis of every claim;
  the optional real-data notebook is a confirmation, not the evidence.

---

## 11. Anti-patterns (do not do)

- Do not use a softmax or argmax for a multi-label target except inside the deliberate
  "reflex" demonstration in `models/multiclass.py`.
- Do not report, rank by, or optimize for subset accuracy alone. Always show the panel.
- Do not call a multi-label target "multi-class" or its labels "classes".
- Do not reach for a library to compute a metric or fit a method whose point is to be
  seen from scratch; implement it, then optionally cross-check.
- Do not add `pip`/`conda`/`poetry` steps, network calls, API keys, scraping, or GPU
  assumptions.
- Do not let any notebook exceed 3 minutes or depend on a non-keyless dataset for a core
  result.
- Do not introduce em dashes.

---

## 12. Token rules

- **Caveman mode: ON.** During coding sessions, respond tersely and code-first; see
  `.claude/skills/caveman.md`. This brevity applies to chat responses, not to committed
  docs like this file.
- **Compact at notebook boundaries.** Run `/compact` when moving between notebooks to
  keep context lean.

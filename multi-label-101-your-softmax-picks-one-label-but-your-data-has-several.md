# Multi-label 101: Your Softmax Picks One Label, But Your Data Has Several

Multi-label data: the single-label habit scores worst on the metrics that reward partial credit; fix the output and the metric, and the ranking flips.

You have shipped this model. A support ticket comes in and you tag it billing, cancellation, or technical; a news story, politics, sports, or finance. You train a classifier (a model that labels each example) on the text, read off a healthy accuracy, and move on. The final step of the model is a softmax, a function that turns the model's raw scores (one plain number per label) into probabilities that compete and add to one across the tags, and the prediction is an argmax, which keeps the single highest. That is what every tutorial shows; call it the reflex. Many tickets are billing and cancellation at once, and many stories are both politics and finance.

This is a multi-label problem: one example can carry several labels at the same time. A softmax cannot report that: its probabilities compete and add to one, so they can never show two labels as independently likely, and the argmax keeps just the top one. Accuracy misses it too: point it at a multi-label target (the true labels each example should carry) and the number you read is no longer ordinary accuracy but a far stricter score. Both are the wrong shape, and neither raises an error.

## I planted the answer first

I did not use a messy real dataset. I built that target with a known process, so I know the truth I am scoring against.

Six labels for a support ticket (billing, cancellation, technical, outage, sales, feedback), with base rates (the share of examples carrying each label) from 55 percent down to 6 percent, so some are common and some rare. Each label depends on features (the input signals the model reads) and on a shared latent factor: a hidden influence, absent from the data, that nudges several labels at once. That factor sets the correlation between labels. Correlations run from -1 (never together) through 0 to +1 (always together); I planted +0.7, +0.6 and -0.4, then added random noise that blurs those links, so the correlations the model actually sees measure about +0.40, +0.36 and -0.26. That dilution is deliberate: the labels still help each other without making the task easy.

![01_planted_correlation.png](outputs/figures/01_planted_correlation.png)

The planted correlation structure: billing with cancellation, technical with outage, and cancellation pulling against technical.

![01_cardinality.png](outputs/figures/01_cardinality.png)

Labels per example: the mean is 1.79, and 60 percent carry two or more.

## A softmax can only pick one

The reflex is two steps. A softmax takes those raw scores and squeezes them so they compete and add to one. An argmax then keeps the largest.

```python
# the reflex: softmax makes the labels compete, argmax keeps one winner
probs = softmax(scores)                 # each row adds to 1 across the 6 labels
pred = np.zeros_like(probs)
pred[np.arange(len(probs)), probs.argmax(axis=1)] = 1   # one label, every time
```

![01_one_winner_collapse.png](outputs/figures/01_one_winner_collapse.png)

The reflex assigns exactly one label every time, so on the 60 percent with two or more true labels it is already wrong. Exact-match score (the whole label set must match, or the example scores zero): 0.065.

**Softmax and argmax together mark at most one label per example, however many are really true.** Forcing the scores to compete and sum to one is wrong for labels that can each be true on their own, and the argmax locks in exactly one.

The metric breaks the same way. Point plain accuracy at a multi-label target and it becomes subset (exact-match) accuracy: the whole predicted set must match, or the example scores zero. Four labels right out of five scores the same as zero out of five.

**Subset accuracy scores a nearly-right prediction the same as a blank one.** It cannot tell a near-miss from a complete miss.

## Binary relevance lifts the ceiling

The first fix drops the softmax. Give each label its own sigmoid, which squashes one score into its own 0-to-1 yes or no probability, and its own threshold: the cut-off, say 0.5, above which you call that label present. Train one binary classifier (a yes/no model) per label. This is binary relevance, the simplest correct setup.

```python
# the fix: one sigmoid per label, each compared to its own threshold
pred = (sigmoid(scores) >= thresholds).astype(int)   # none, one, or several labels
```

Binary relevance now puts two or more labels on 21 percent of examples, against the true 60 percent: still under-reaching, but no longer capped at one.

I score each label with the F1 score: one number from 0 (useless) to 1 (perfect), high only when the model both finds most of a label's true cases and raises few false alarms.

![02_per_label_f1_reflex_br.png](outputs/figures/02_per_label_f1_reflex_br.png)

Per-label F1. The reflex spends its one prediction on the common labels, so the rare ones get almost nothing. Binary relevance lifts macro-F1 (the plain average across labels) by about three-quarters, from 0.119 to 0.205.

**Binary relevance scores every label on its own, so it never uses the fact that some labels travel together.** Here they do, by design.

## Chains put the correlation back

A classifier chain keeps the co-occurrence (which labels tend to show up together) that binary relevance throws away. Predict the first label, feed it in as an extra input for the second, and so on down the chain.

![03_correlation_effect.png](outputs/figures/03_correlation_effect.png)

As the labels lean harder on the shared hidden factor, a single chain pulls ahead of binary relevance. With no dependence the two match; at the planted strength the gap is about 0.05 macro-F1, the correlation binary relevance ignores.

The catch: a single chain depends on the order you pick for the labels.

![03_chain_order_sensitivity.png](outputs/figures/03_chain_order_sensitivity.png)

A well-ordered chain (the default here puts correlated labels next to each other) reaches 0.258 macro-F1; a poorly ordered one drops to 0.170, below binary relevance at 0.205. If you cannot justify one order, average several chains built on different orders, which is called an ensemble.

The other correlation-aware method is the label powerset: treat each label combination that occurs as a single class, then run an ordinary multi-class model (the usual kind, which picks exactly one class from a list) on those combinations. It captures correlation among the combinations it has seen, but can never predict a set that never appears in training.

![03_powerset_explosion.png](outputs/figures/03_powerset_explosion.png)

Observed label-sets jump from 59 at 6 labels to 931 at 12, each with fewer examples. Even 59 is near the 64 possible at six labels (each of six labels on or off gives 64 combinations), so powerset is already near its limit; it pays off only when the distinct sets are genuinely few.

## The metrics that disagree

Once a model predicts whole sets, no single number captures how it did. Read the label-aware metrics as a group, the panel: subset accuracy, Hamming loss, micro and macro F1, and sample F1 (one example scored at a time, then averaged). Each scores labels separately instead of demanding the whole set match, and they rank the methods differently.

![04_micro_vs_macro.png](outputs/figures/04_micro_vs_macro.png)

Two F1 variants on the same predictions. Micro-F1 adds up every single yes or no label decision, so the common labels dominate it. Macro-F1 averages the six labels equally, so the rare ones pull it down. For the chain, micro-F1 is 0.473 against macro-F1 0.258.

**Which F1 you report is a choice about which mistakes you count.** Rewarding common-label accuracy and exposing rare-label failure are different goals.

The last panel metric, Hamming loss (the fraction of individual yes or no label slots the model gets wrong), is the one that can make an under-predicting model look better than it is.

![04_hamming_flatters_reflex.png](outputs/figures/04_hamming_flatters_reflex.png)

On a sparse target, where most label slots should read no, a one-label model keeps most of them right for free, so the reflex comes second on Hamming while finishing last on macro-F1.

## The arena

Score all four methods on the full panel against the planted truth.

![05_arena_heatmap.png](outputs/figures/05_arena_heatmap.png)

Four methods, full panel. The classifier chain wins micro-F1, macro-F1, sample-F1 and subset accuracy (0.184); the reflex is last on all four. Binary relevance holds the lowest Hamming loss.

So the best model depends on which column you read. Report the whole panel, then match the metric to what mistakes cost: Hamming when a missed and a wrongly added label cost about the same; macro-F1 when the rare labels matter most; subset accuracy only when a later step needs the whole set exactly right.

## When one winner is the right answer

Softmax is the right tool for a one-of-K target, where exactly one class is ever true: a handwritten digit (one of ten) or a playing card (one of four suits). The mistake is using it where an example can carry several labels at once, as in most text tagging, content moderation, and medical imaging. If exactly one label is ever true, keep softmax; otherwise check the target first.

## What to take away

- If one example can carry more than one label, it is multi-label: use one sigmoid per label with its own threshold, not softmax plus argmax, whatever the accuracy says.
- Binary relevance is the simplest correct setup: one sigmoid per label, no longer stuck at a single label.
- When labels co-occur, a single classifier chain adds real accuracy for little extra training cost if you handle label order (an ensemble of chains is safer but multiplies the cost). Save label powerset for when the distinct label-sets stay few.
- Report the whole panel, never subset accuracy alone: on the same test data, the F1 family ranks the chain first while Hamming ranks binary relevance first, so the metric you pick changes which model wins.

These numbers come from one planted setup: six labels and a fixed seed, so the run repeats exactly. On your own data the exact numbers change, but the failure does not: a softmax-and-argmax model emits one label, subset accuracy gives a near-miss zero credit, and the code flags neither. Only the panel does.

Code, the six notebooks, the from-scratch methods and a small Streamlit app:

https://github.com/Dima806/multi_label_101

The sibling project, on a 1-to-5 rating treated as unordered classes:

https://github.com/Dima806/ordinal_regression_101

A tour of classification metrics and what each one measures:

https://github.com/Dima806/metrics_101

What to do when the labels you care about are the rare ones:

https://github.com/Dima806/class_weights_arena

Suggested Medium tags, in order: Multi-Label Classification, Machine Learning, Data Science, Model Evaluation, Python

## References

1. Tsoumakas and Katakis, Multi-Label Classification: An Overview (2007), International Journal of Data Warehousing and Mining.
2. Read, Pfahringer, Holmes and Frank, Classifier Chains for Multi-label Classification (2011), Machine Learning.
3. Zhang and Zhou, A Review on Multi-Label Learning Algorithms (2014), IEEE Transactions on Knowledge and Data Engineering.
4. Madjarov, Kocev, Gjorgjevikj and Dzeroski, An Extensive Experimental Comparison of Methods for Multi-label Learning (2012), Pattern Recognition.

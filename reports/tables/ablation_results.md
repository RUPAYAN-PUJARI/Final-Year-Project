# Ablation study

Each family row refits the tabular branch, the fusion and the calibrator on the reference corpus with that family removed. Classification metrics are on the reviewer-disjoint test split of the instrument's reference corpus (`inst-20260927-b06f7b4f`).

| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 36 | 0.9841 | 0.9410 | 0.9019 | 0.0033 | +0.0672 | 0.0038 |
| − linguistic | 24 | 0.9876 | 0.9477 | 0.9103 | 0.0035 | +0.0682 | 0.0044 |
| − behavioural | 27 | 0.9795 | 0.9259 | 0.8886 | 0.0032 | +0.0664 | 0.0046 |
| − temporal | 30 | 0.9824 | 0.9297 | 0.8898 | 0.0034 | +0.0661 | 0.0039 |
| − relational | 27 | 0.9661 | 0.8721 | 0.8226 | 0.0028 | +0.0627 | 0.0109 |
| Text only | 0 | 0.8134 | 0.6319 | 0.6658 | 0.0066 | +0.0671 | 0.0099 |
| Hard filter instead of soft weighting | 36 | 0.9841 | 0.9410 | 0.9019 | 0.0033 | +0.0674 | 0.0033 |

## What it says

- Removing **relational** costs the most PR-AUC (0.0689 lost): it is the load-bearing family.
- Removing **linguistic** costs the least (-0.0067).
- **Text only** reaches PR-AUC 0.6319 against the full model's 0.9410. That gap is what the account-level and graph-level evidence buys, and it is the argument for this project over a plain text classifier.

## Soft weighting versus hard filtering (§1.4)

Recovery MAE: soft 0.0038 against hard 0.0033; Δ span +0.0672 against +0.0674. On this corpus **hard filtering** recovers the injection rate more accurately. The classification columns are identical in that row by construction: the same model, a different aggregation rule.

## Caption

> Δ span and recovery MAE come from a reduced contamination sweep: 6 host products, seeds [1, 2], positive injection only, against the headline run's larger sweep. Directions are comparable across rows; absolute values are not comparable with `contamination_results.md`.

> Recovery MAE is the mean absolute error between the true injection rate and the model's exposure E above its 0% baseline. Δ is in sentiment units and cannot be differenced against a rate.

> Positives are campaigns injected into the reference corpus, so they are known by construction. Negatives are the corpus's own reviews, only *presumed* genuine: a weak label, since the corpus may hold manipulation nobody has found. These metrics measure recovery of injected manipulation, not detection of real fraud, and the system reports a statistical likelihood, never an accusation (§12.6).

Figure: `reports/figures/ablation.png`.

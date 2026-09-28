# Ablation study

Each family row refits the tabular branch, the fusion and the calibrator on the reference corpus with that family removed. Classification metrics are on the reviewer-disjoint test split of the instrument's reference corpus (`inst-20260928-be29890a`).

| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 36 | 0.9822 | 0.9489 | 0.9200 | 0.0012 | +0.0688 | 0.0029 |
| − linguistic | 24 | 0.9876 | 0.9477 | 0.9103 | 0.0035 | +0.0682 | 0.0044 |
| − behavioural | 27 | 0.9813 | 0.9377 | 0.9036 | 0.0028 | +0.0674 | 0.0035 |
| − temporal | 30 | 0.9807 | 0.9372 | 0.9034 | 0.0028 | +0.0683 | 0.0026 |
| − relational | 27 | 0.9704 | 0.8969 | 0.8561 | 0.0034 | +0.0647 | 0.0078 |
| Text only | 0 | 0.8134 | 0.6319 | 0.6658 | 0.0066 | +0.0671 | 0.0099 |
| Hard filter instead of soft weighting | 36 | 0.9822 | 0.9489 | 0.9200 | 0.0012 | +0.0677 | 0.0024 |

## What it says

- Removing **relational** costs the most PR-AUC (0.0521 lost): it is the load-bearing family.
- Removing **linguistic** costs the least (0.0012).
- **Text only** reaches PR-AUC 0.6319 against the full model's 0.9489. That gap is what the account-level and graph-level evidence buys, and it is the argument for this project over a plain text classifier.

## Soft weighting versus hard filtering (§1.4)

Recovery MAE: soft 0.0029 against hard 0.0024; Δ span +0.0688 against +0.0677. On this corpus **hard filtering** recovers the injection rate more accurately. The classification columns are identical in that row by construction: the same model, a different aggregation rule.

## Caption

> Δ span and recovery MAE come from a reduced contamination sweep: 6 host products, seeds [1, 2], positive injection only, against the headline run's larger sweep. Directions are comparable across rows; absolute values are not comparable with `contamination_results.md`.

> Recovery MAE is the mean absolute error between the true injection rate and the model's exposure E above its 0% baseline. Δ is in sentiment units and cannot be differenced against a rate.

> Positives are campaigns injected into the reference corpus, so they are known by construction. Negatives are the corpus's own reviews, only *presumed* genuine: a weak label, since the corpus may hold manipulation nobody has found. These metrics measure recovery of injected manipulation, not detection of real fraud, and the system reports a statistical likelihood, never an accusation (§12.6).

Figure: `reports/figures/ablation.png`.

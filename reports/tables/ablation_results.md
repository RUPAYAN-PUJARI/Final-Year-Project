# Ablation study

Each family row refits the tabular branch, the fusion and the calibrator on the reference corpus with that family removed. Classification metrics are on the reviewer-disjoint test split of the instrument's reference corpus (`inst-20260920-3f9407e3`).

| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 34 | 0.9844 | 0.9286 | 0.8820 | 0.0037 | +0.0474 | 0.0064 |
| − linguistic | 22 | 0.9859 | 0.9316 | 0.8956 | 0.0031 | +0.0473 | 0.0075 |
| − behavioural | 25 | 0.9814 | 0.9134 | 0.8690 | 0.0037 | +0.0474 | 0.0074 |
| − temporal | 28 | 0.9808 | 0.9081 | 0.8603 | 0.0023 | +0.0475 | 0.0075 |
| − relational | 27 | 0.9687 | 0.8630 | 0.8214 | 0.0045 | +0.0440 | 0.0149 |
| Text only | 0 | 0.7721 | 0.5183 | 0.5452 | 0.0061 | +0.0455 | 0.0182 |
| Hard filter instead of soft weighting | 34 | 0.9844 | 0.9286 | 0.8820 | 0.0037 | +0.0485 | 0.0052 |

## What it says

- Removing **relational** costs the most PR-AUC (0.0657 lost): it is the load-bearing family.
- Removing **linguistic** costs the least (-0.0029).
- **Text only** reaches PR-AUC 0.5183 against the full model's 0.9286. That gap is what the account-level and graph-level evidence buys, and it is the argument for this project over a plain text classifier.

## Soft weighting versus hard filtering (§1.4)

Recovery MAE: soft 0.0064 against hard 0.0052; Δ span +0.0474 against +0.0485. On this corpus **hard filtering** recovers the injection rate more accurately. The classification columns are identical in that row by construction: the same model, a different aggregation rule.

## Caption

> Δ span and recovery MAE come from a reduced contamination sweep: 6 host products, seeds [1, 2], positive injection only, against the headline run's larger sweep. Directions are comparable across rows; absolute values are not comparable with `contamination_results.md`.

> Recovery MAE is the mean absolute error between the true injection rate and the model's exposure E above its 0% baseline. Δ is in sentiment units and cannot be differenced against a rate.

> Positives are campaigns injected into the reference corpus, so they are known by construction. Negatives are the corpus's own reviews, only *presumed* genuine: a weak label, since the corpus may hold manipulation nobody has found. These metrics measure recovery of injected manipulation, not detection of real fraud, and the system reports a statistical likelihood, never an accusation (§12.6).

Figure: `reports/figures/ablation.png`.

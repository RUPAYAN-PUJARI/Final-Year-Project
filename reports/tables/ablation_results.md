# Ablation study

Each family row refits the tabular branch, the fusion and the calibrator on the reference corpus with that family removed. Classification metrics are on the reviewer-disjoint test split of the instrument's reference corpus (`inst-20260922-484ca370`).

| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 34 | 0.9841 | 0.9352 | 0.8972 | 0.0026 | +0.0696 | 0.0032 |
| − linguistic | 22 | 0.9865 | 0.9484 | 0.9148 | 0.0020 | +0.0666 | 0.0058 |
| − behavioural | 25 | 0.9787 | 0.9192 | 0.8880 | 0.0035 | +0.0691 | 0.0036 |
| − temporal | 28 | 0.9844 | 0.9284 | 0.8810 | 0.0034 | +0.0689 | 0.0018 |
| − relational | 27 | 0.9655 | 0.8635 | 0.8221 | 0.0025 | +0.0653 | 0.0090 |
| Text only | 0 | 0.8057 | 0.5987 | 0.6388 | 0.0083 | +0.0673 | 0.0090 |
| Hard filter instead of soft weighting | 34 | 0.9841 | 0.9352 | 0.8972 | 0.0026 | +0.0698 | 0.0017 |

## What it says

- Removing **relational** costs the most PR-AUC (0.0716 lost): it is the load-bearing family.
- Removing **linguistic** costs the least (-0.0132).
- **Text only** reaches PR-AUC 0.5987 against the full model's 0.9352. That gap is what the account-level and graph-level evidence buys, and it is the argument for this project over a plain text classifier.

## Soft weighting versus hard filtering (§1.4)

Recovery MAE: soft 0.0032 against hard 0.0017; Δ span +0.0696 against +0.0698. On this corpus **hard filtering** recovers the injection rate more accurately. The classification columns are identical in that row by construction: the same model, a different aggregation rule.

## Caption

> Δ span and recovery MAE come from a reduced contamination sweep: 6 host products, seeds [1, 2], positive injection only, against the headline run's larger sweep. Directions are comparable across rows; absolute values are not comparable with `contamination_results.md`.

> Recovery MAE is the mean absolute error between the true injection rate and the model's exposure E above its 0% baseline. Δ is in sentiment units and cannot be differenced against a rate.

> Positives are campaigns injected into the reference corpus, so they are known by construction. Negatives are the corpus's own reviews, only *presumed* genuine: a weak label, since the corpus may hold manipulation nobody has found. These metrics measure recovery of injected manipulation, not detection of real fraud, and the system reports a statistical likelihood, never an accusation (§12.6).

Figure: `reports/figures/ablation.png`.

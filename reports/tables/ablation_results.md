# Ablation study

Each feature-family row retrains the full stack — feature matrix, both credibility branches, the fusion and the calibrator — with that family removed. Metrics are on the reviewer-disjoint test split.

| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 37 | 0.9815 | 0.9443 | 0.9259 | 0.0034 | +0.0757 | 0.0040 |
| − linguistic | 25 | 0.9779 | 0.9338 | 0.9195 | 0.0038 | +0.0781 | 0.0054 |
| − behavioural | 26 | 0.9639 | 0.8562 | 0.8395 | 0.0019 | +0.0746 | 0.0042 |
| − temporal | 30 | 0.9754 | 0.9227 | 0.8927 | 0.0031 | +0.0751 | 0.0053 |
| − relational | 30 | 0.9805 | 0.9361 | 0.9128 | 0.0023 | +0.0750 | 0.0026 |
| Text only | 0 | 0.7749 | 0.5868 | 0.7136 | 0.0026 | +0.0756 | 0.0024 |
| Hard filter instead of soft weighting | 37 | 0.9815 | 0.9443 | 0.9259 | 0.0034 | +0.0750 | 0.0047 |

## What the ablation says

- Removing **behavioural** costs the most PR-AUC (0.0881 lost); it is the load-bearing family.
- Removing **relational** costs the least (0.0083 lost).
- **Text only** reaches PR-AUC 0.5868 against the full model's 0.9443. That gap is what the account-level and graph-level evidence buys, and it is the argument for this project over a plain text classifier.

## Soft weighting versus hard filtering (§1.4)

Recovery MAE: soft 0.0040 against hard 0.0047; Δ span +0.0757 against +0.0750. On this corpus **soft weighting** recovers the injection rate more accurately.

The classification columns are identical in that row by construction: it is the same credibility model, and only the aggregation rule changes.

## Caption

> Δ span and recovery MAE come from a reduced contamination sweep — 6 host products and seeds [1, 2], against the headline run's larger sweep — because the sweep is repeated once per configuration. Directions are comparable across rows; absolute values are not directly comparable with `contamination_results.md`.

> Recovery MAE is the baseline-corrected mean absolute error between the true injection rate and the model's manipulation exposure E. Δ itself is in sentiment units and cannot be differenced against a rate.

> Labels are ground truth by construction on the synthetic corpus (§8.1), not platform filter proxies.

Figure: `reports/figures/ablation.png`.

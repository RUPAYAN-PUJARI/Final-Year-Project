# Credibility model

Configuration **full** — 37 tabular features, tabular backend `lightgbm`, text backend `linear`.

## Test-split performance

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tabular branch only | 0.9931 | 0.9707 | 0.9235 | 0.9301 | 0.9170 | 0.0048 | 0.0067 |
| Text branch only | 0.7698 | 0.6116 | 0.4564 | 0.3772 | 0.5777 | 0.1674 | 0.0763 |
| Fused, uncalibrated | 0.9818 | 0.9519 | 0.9259 | 0.9481 | 0.9046 | 0.0040 | 0.0068 |
| **Fused + isotonic** | **0.9815** | **0.9443** | **0.9259** | 0.9602 | 0.8940 | **0.0034** | 0.0067 |

Positive class rate on the test split: 5.54%. PR-AUC is the metric to read under that imbalance; ROC-AUC is reported alongside it because it is conventional, not because it is more informative here.

## Fusion

Score-level only — two inputs, never a concatenated embedding (§7.3.3).

| Input | Coefficient |
| --- | ---: |
| `p_tabular` | +7.8540 |
| `p_text` | +1.8302 |
| intercept | -5.4505 |

Fusion weights are fitted on **reviewer-grouped out-of-fold** predictions from the training split, so neither branch is scored on data it was fitted on.

## Calibration

Isotonic regression fitted on the calibration split. ECE (10 bins) moved from 0.0040 to **0.0034**, and MCE — the worst single bin — from 0.396 to **0.500**.

Read MCE rather than ECE here. ECE is count-weighted and roughly 95% of reviews land in the lowest-probability bin, where both curves are already accurate, so ECE barely moves even when the middle of the range is visibly repaired. The reliability diagram shows what actually changed: `reports/figures/calibration.png`.

Resulting weights span [0.000, 1.000] with mean 0.946. A collapsed range here would drive Δ to zero at every contamination rate (§13).

## Top tabular features

| Feature | Importance share |
| --- | ---: |
| `tmp_arrival_zscore` | 6.91% |
| `rel_product_degree` | 6.21% |
| `tmp_reviewer_min_iat` | 5.91% |
| `beh_days_after_first_review` | 5.13% |
| `ling_readability` | 5.01% |
| `beh_reviewer_avg_length` | 4.62% |
| `ling_rating_text_mismatch` | 4.57% |
| `beh_reviewer_review_count` | 4.55% |
| `tmp_rating_entropy` | 4.16% |
| `rel_max_cosine` | 3.97% |
| `ling_burstiness` | 3.81% |
| `ling_perplexity` | 3.67% |

---

*Labels are ground truth by construction on the synthetic corpus, and platform-filter proxies on Yelp releases. Neither is a verified fraud finding; the system reports a statistical likelihood, not an accusation (§12.6).*

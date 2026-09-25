# Credibility model

Feature plan **reference (every supported feature)**: 34 tabular features, tabular backend `lightgbm`, text backend `linear`. Train / calibration / test: 32,429 / 10,858 / 11,061 reviews, reviewer-disjoint.

## Test-split performance

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tabular branch only | 0.9872 | 0.9402 | 0.8535 | 0.8201 | 0.8898 | 0.0179 | 0.0204 |
| Text branch only | 0.8060 | 0.6285 | 0.6316 | 0.7457 | 0.5477 | 0.0430 | 0.0526 |
| Fused, uncalibrated | 0.9848 | 0.9441 | 0.8778 | 0.8631 | 0.8930 | 0.0082 | 0.0160 |
| **Fused + isotonic** | **0.9841** | **0.9352** | **0.8972** | 0.9539 | 0.8468 | **0.0026** | 0.0141 |

Positive (injected) rate on the test split: 8.62%. Under that imbalance PR-AUC is the number to read; ROC-AUC is conventional, not more informative.

> **On the high ROC-AUC (§13).** The first explanation to rule out is reviewer leakage across splits, and it is ruled out: the reviewer sets of the three splits are disjoint, asserted in `tests/test_splits.py` and verified on this corpus. What remains is the honest explanation — every positive here is an injected campaign, and machine-written text posted in a burst by new accounts is easier to separate than real fraud that nobody has labelled. Read this as recovery of a known injection, not as a fraud detection rate.

## Fusion

Score-level only: two inputs, never a concatenated embedding (§7.3.3). Fitted on reviewer-grouped out-of-fold tabular predictions; the text branch trained on a different corpus, so its scores here are out-of-sample already.

| Input | Coefficient |
| --- | ---: |
| `p_tabular` | +7.7532 |
| `p_text` | +4.8807 |
| intercept | -5.6422 |

## Calibration

Isotonic regression on the calibration split. ECE (10 bins) 0.0082 → **0.0026**; MCE, the worst single bin, 0.456 → **0.142**. Weights span [0.002, 0.999], mean 0.914; a collapsed range would pin Δ at zero (§13).

## Top tabular features

| Feature | Importance share |
| --- | ---: |
| `rel_max_cosine` | 8.60% |
| `beh_days_after_first_review` | 6.47% |
| `ling_perplexity` | 6.35% |
| `ling_rating_text_mismatch` | 6.17% |
| `rel_product_degree` | 5.57% |
| `tmp_bimodality` | 5.18% |
| `tmp_arrival_zscore` | 5.10% |
| `ling_readability` | 5.06% |
| `ling_specificity` | 4.67% |
| `tmp_rating_entropy` | 4.66% |
| `ling_type_token_ratio` | 4.53% |
| `ling_burstiness` | 4.52% |

---

*Positives are campaigns injected into the reference corpus, so they are known by construction. Negatives are the corpus's own reviews, only *presumed* genuine: a weak label, since the corpus may hold manipulation nobody has found. These metrics measure recovery of injected manipulation, not detection of real fraud, and the system reports a statistical likelihood, never an accusation (§12.6).*

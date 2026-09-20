# Credibility model

Feature plan **reference (every supported feature)**: 34 tabular features, tabular backend `lightgbm`, text backend `linear`. Train / calibration / test: 32,471 / 10,862 / 11,015 reviews, reviewer-disjoint.

## Test-split performance

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tabular branch only | 0.9883 | 0.9353 | 0.8382 | 0.7958 | 0.8853 | 0.0181 | 0.0211 |
| Text branch only | 0.7740 | 0.5392 | 0.5407 | 0.6931 | 0.4432 | 0.0455 | 0.0574 |
| Fused, uncalibrated | 0.9846 | 0.9363 | 0.8715 | 0.8540 | 0.8897 | 0.0084 | 0.0169 |
| **Fused + isotonic** | **0.9844** | **0.9286** | **0.8820** | 0.9229 | 0.8445 | **0.0037** | 0.0149 |

Positive (injected) rate on the test split: 8.23%. Under that imbalance PR-AUC is the number to read; ROC-AUC is conventional, not more informative.

> **On the high ROC-AUC (§13).** The first explanation to rule out is reviewer leakage across splits, and it is ruled out: the reviewer sets of the three splits are disjoint, asserted in `tests/test_splits.py` and verified on this corpus. What remains is the honest explanation — every positive here is an injected campaign, and machine-written text posted in a burst by new accounts is easier to separate than real fraud that nobody has labelled. Read this as recovery of a known injection, not as a fraud detection rate.

## Fusion

Score-level only: two inputs, never a concatenated embedding (§7.3.3). Fitted on reviewer-grouped out-of-fold tabular predictions; the text branch trained on a different corpus, so its scores here are out-of-sample already.

| Input | Coefficient |
| --- | ---: |
| `p_tabular` | +7.8072 |
| `p_text` | +4.8017 |
| intercept | -5.7021 |

## Calibration

Isotonic regression on the calibration split. ECE (10 bins) 0.0084 → **0.0037**; MCE, the worst single bin, 0.510 → **0.222**. Weights span [0.000, 1.000], mean 0.916; a collapsed range would pin Δ at zero (§13).

## Top tabular features

| Feature | Importance share |
| --- | ---: |
| `rel_max_cosine` | 8.73% |
| `ling_rating_text_mismatch` | 6.46% |
| `beh_days_after_first_review` | 6.24% |
| `ling_perplexity` | 5.89% |
| `ling_length_tokens` | 5.76% |
| `rel_product_degree` | 5.57% |
| `tmp_arrival_zscore` | 5.17% |
| `tmp_bimodality` | 4.83% |
| `ling_readability` | 4.76% |
| `ling_specificity` | 4.55% |
| `tmp_rating_entropy` | 4.37% |
| `ling_type_token_ratio` | 4.33% |

---

*Positives are campaigns injected into the reference corpus, so they are known by construction. Negatives are the corpus's own reviews, only *presumed* genuine: a weak label, since the corpus may hold manipulation nobody has found. These metrics measure recovery of injected manipulation, not detection of real fraud, and the system reports a statistical likelihood, never an accusation (§12.6).*

# Credibility model

Feature plan **reference (every supported feature)**: 36 tabular features, tabular backend `lightgbm`, text backend `linear`. Train / calibration / test: 32,451 / 10,867 / 11,030 reviews, reviewer-disjoint.

## Test-split performance

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | ECE | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tabular branch only | 0.9918 | 0.9592 | 0.9069 | 0.9274 | 0.8872 | 0.0072 | 0.0122 |
| Text branch only | 0.8102 | 0.6480 | 0.6462 | 0.7468 | 0.5694 | 0.0438 | 0.0500 |
| Fused, uncalibrated | 0.9836 | 0.9543 | 0.9183 | 0.9555 | 0.8839 | 0.0035 | 0.0106 |
| **Fused + isotonic** | **0.9822** | **0.9489** | **0.9200** | 0.9643 | 0.8796 | **0.0012** | 0.0104 |

Positive (injected) rate on the test split: 8.36%. Under that imbalance PR-AUC is the number to read; ROC-AUC is conventional, not more informative.

> **On the high ROC-AUC (§13).** The first explanation to rule out is reviewer leakage across splits, and it is ruled out: the reviewer sets of the three splits are disjoint, asserted in `tests/test_splits.py` and verified on this corpus. What remains is the honest explanation — every positive here is an injected campaign, and machine-written text posted in a burst by new accounts is easier to separate than real fraud that nobody has labelled. Read this as recovery of a known injection, not as a fraud detection rate.

## Detection by campaign kind

Share of each kind weighted below 0.5 on the test split. For genuine reviews that share is the false-positive rate. Aggregate PR-AUC cannot show which manipulation is caught; this can, and it would show a gain on one kind masking a loss on another.

| Kind | Reviews | Weighted below 0.5 | Mean weight |
| --- | ---: | ---: | ---: |
| ring | 413 | 99.3% | 0.017 |
| shill | 169 | 55.6% | 0.390 |
| hired | 190 | 80.0% | 0.212 |
| template | 150 | 98.7% | 0.015 |
| genuine (false positives) | 10,108 | 0.3% | 0.989 |

## Fusion

Score-level only: two inputs, never a concatenated embedding (§7.3.3). Fitted on reviewer-grouped out-of-fold tabular predictions; the text branch trained on a different corpus, so its scores here are out-of-sample already.

| Input | Coefficient |
| --- | ---: |
| `p_tabular` | +7.7790 |
| `p_text` | +4.6349 |
| intercept | -5.6252 |

## Calibration

Isotonic regression on the calibration split. ECE (10 bins) 0.0035 → **0.0012**; MCE, the worst single bin, 0.222 → **0.076**. Weights span [0.002, 0.998], mean 0.917; a collapsed range would pin Δ at zero (§13).

## Top tabular features

| Feature | Importance share |
| --- | ---: |
| `rel_max_cosine` | 8.48% |
| `ling_perplexity` | 5.93% |
| `ling_rating_text_mismatch` | 5.73% |
| `beh_days_after_first_review` | 5.49% |
| `ling_readability` | 5.15% |
| `tmp_arrival_zscore` | 5.12% |
| `rel_product_degree` | 5.08% |
| `ling_avg_sentence_len` | 4.77% |
| `tmp_bimodality` | 4.65% |
| `ling_type_token_ratio` | 4.52% |
| `tmp_rating_entropy` | 4.47% |
| `ling_length_tokens` | 4.26% |

---

*Positives are campaigns injected into the reference corpus, so they are known by construction. Negatives are the corpus's own reviews, only *presumed* genuine: a weak label, since the corpus may hold manipulation nobody has found. These metrics measure recovery of injected manipulation, not detection of real fraud, and the system reports a statistical likelihood, never an accusation (§12.6).*

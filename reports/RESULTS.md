# Results

Every number below is read from `reports/tables/`. Regenerate with `python -m src.cli reproduce`.

## The instrument

`inst-20260920-3f9407e3`, trained 2026-09-20, seed 42.

- **Reference corpus:** Amazon Fine Food Reviews (CC0-1.0), 50,000 reviews over 8,543 products, plus 4,348 injected reviews (8.0%) whose labels are known by construction.
- **Text branch:** Salminen et al. fake reviews corpus (CC-BY-4.0), held-out ROC-AUC 0.9845 on human-versus-machine.
- **Features:** 34 of 37. Skipped, because the reference corpus cannot support them: `beh_verified_purchase`, `beh_category_breadth`, `tmp_hour`.

Full provenance: `reports/tables/instrument_card.md`.

## Sentiment against the mandatory baselines

| System | Accuracy | Macro-F1 | F1 neutral |
| --- | ---: | ---: | ---: |
| **TrustLens (linear)** | 0.8640 | **0.6691** | 0.3511 |
| twitter-roberta (off-the-shelf) | 0.8742 | **0.5808** | 0.0688 |
| VADER | 0.8275 | **0.4960** | 0.0485 |
| TextBlob | 0.7887 | **0.4797** | 0.1244 |

The trained model beats every baseline by +0.0883 macro-F1.

- Scored on a seeded 4,000-review subsample of the test split: the off-the-shelf transformer takes minutes per thousand reviews on CPU. Every system saw the same rows.

## Credibility model

| Model | ROC-AUC | PR-AUC | F1 | ECE |
| --- | ---: | ---: | ---: | ---: |
| Tabular branch only | 0.9883 | 0.9353 | 0.8382 | 0.0181 |
| Text branch only | 0.7740 | 0.5392 | 0.5407 | 0.0455 |
| Fused, uncalibrated | 0.9846 | 0.9363 | 0.8715 | 0.0084 |
| **Fused + isotonic** | **0.9844** | **0.9286** | **0.8820** | **0.0037** |

Positive (injected) rate on the test split: 8.23%, so PR-AUC is the number to read. Weights span [0.000, 1.000], mean 0.916.

Reliability diagram: `reports/figures/calibration.png`. Detail: `reports/tables/credibility_report.md`.

## Controlled contamination: the central experiment

**Positive injection (promotional inflation)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0029** ± 0.0032 | +0.4859 | +0.4888 | 0.0182 |
| 5% | **+0.0105** ± 0.0138 | +0.5017 | +0.4913 | 0.0629 |
| 10% | **+0.0231** ± 0.0256 | +0.5161 | +0.4930 | 0.1075 |
| 20% | **+0.0481** ± 0.0495 | +0.5444 | +0.4962 | 0.2005 |

Monotonic: **True** · r = **+0.9999** · Δ at 0% injection -0.0029 (the hosts' own baseline) · recovery MAE 0.0084

**Negative injection (review bombing)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0029** ± 0.0032 | +0.4859 | +0.4888 | 0.0182 |
| 5% | **-0.0099** ± 0.0218 | +0.4747 | +0.4846 | 0.0645 |
| 10% | **-0.0184** ± 0.0326 | +0.4652 | +0.4835 | 0.1117 |
| 20% | **-0.0354** ± 0.0666 | +0.4450 | +0.4804 | 0.2072 |

Monotonic: **True** · r = **-0.9993** · Δ at 0% injection -0.0029 (the hosts' own baseline) · recovery MAE 0.0053

**GATE PASSED: negative: monotonic=True, r=-0.9993, Δ span -0.0324; positive: monotonic=True, r=+0.9999, Δ span +0.0510**

Figure: `reports/figures/contamination_curve.png`.

## Ablation

| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 34 | 0.9844 | 0.9286 | 0.8820 | 0.0037 | +0.0474 | 0.0064 |
| − linguistic | 22 | 0.9859 | 0.9316 | 0.8956 | 0.0031 | +0.0473 | 0.0075 |
| − behavioural | 25 | 0.9814 | 0.9134 | 0.8690 | 0.0037 | +0.0474 | 0.0074 |
| − temporal | 28 | 0.9808 | 0.9081 | 0.8603 | 0.0023 | +0.0475 | 0.0075 |
| − relational | 27 | 0.9687 | 0.8630 | 0.8214 | 0.0045 | +0.0440 | 0.0149 |
| Text only | 0 | 0.7721 | 0.5183 | 0.5452 | 0.0061 | +0.0455 | 0.0182 |
| Hard filter instead of soft weighting | 34 | 0.9844 | 0.9286 | 0.8820 | 0.0037 | +0.0485 | 0.0052 |

Detail: `reports/tables/ablation_results.md`. Figure: `reports/figures/ablation.png`.

## Cross-dataset audit: the headline

Ranked on the common plan, the evidence every corpus supports. These Δ values are comparable; the own-capability column is not comparable across rows.

| Corpus | n | Δ (common plan) | Δ (own capability) | Tier | Features |
| --- | ---: | ---: | ---: | --- | ---: |
| Datafiniti Amazon Device Reviews | 10,000 | **+0.0043** | +0.0106 | moderate | 20 |
| Flipkart Product Reviews | 10,000 | **+0.0040** | -0.0189 | low | 16 |
| Amazon Fine Food Reviews | 10,000 | **-0.0071** | -0.0031 | high | 34 |
| Women's E-Commerce Clothing Reviews | 10,000 | **-0.0125** | -0.0115 | low | 16 |

Comparability warnings on the own-capability column:

- Datafiniti Amazon Device Reviews (run-20260920-123257-254674) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: relational active → partial (14 features absent, 0 extra).
- Women's E-Commerce Clothing Reviews (run-20260920-123651-9eef98) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).
- Flipkart Product Reviews (run-20260920-124629-cdb9df) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).

Detail: `reports/tables/cross_dataset_audit.md`. Figure: `reports/figures/delta_by_dataset.png`.

## What these numbers are not

- The credibility metrics measure recovery of **injected** manipulation. The positives are known because this project created them; the negatives are real reviews only *presumed* genuine. They are not a measurement of real fraud detection.
- Δ on a sample is a claim about that sample. Every run records its dataset, slice, sample size and seed for that reason.
- A corpus's E is measured by an instrument trained on one reference corpus, so domain shift raises it as surely as manipulation does. The cross-dataset ranking is a flag for investigation, not a measured fraud rate.
- Δ is comparable only between runs from the same instrument under the same feature plan. The comparison view and the audit table refuse to rank runs that are not.
- The system reports a statistical likelihood, never a finding of fraud, and reviewer identifiers are pseudonymised throughout.

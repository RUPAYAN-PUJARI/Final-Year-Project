# Results

Every number below is read from `reports/tables/`. Regenerate with `python -m src.cli reproduce`.

## The instrument

`inst-20260927-b06f7b4f`, trained 2026-09-27, seed 42.

- **Reference corpus:** Amazon Fine Food Reviews (CC0-1.0), 50,000 reviews over 8,543 products, plus 4,348 injected reviews (8.0%) whose labels are known by construction.
- **Text branch:** Salminen et al. fake reviews corpus (CC-BY-4.0), held-out ROC-AUC 0.9845 on human-versus-machine.
- **Features:** 36 of 39. Skipped, because the reference corpus cannot support them: `beh_verified_purchase`, `beh_category_breadth`, `tmp_hour`.

Full provenance: `reports/tables/instrument_card.md`.

## Sentiment against the mandatory baselines

| System | Accuracy | Macro-F1 | F1 neutral |
| --- | ---: | ---: | ---: |
| **TrustLens (linear)** | 0.8570 | **0.6551** | 0.3344 |
| twitter-roberta (off-the-shelf) | 0.8715 | **0.5908** | 0.1156 |
| VADER | 0.8245 | **0.4774** | 0.0361 |
| TextBlob | 0.7775 | **0.4540** | 0.1254 |

The trained model beats every baseline by +0.0643 macro-F1.

- Scored on a seeded 2,000-review subsample of the test split: the off-the-shelf transformer takes minutes per thousand reviews on CPU. Every system saw the same rows.

## Credibility model

| Model | ROC-AUC | PR-AUC | F1 | ECE |
| --- | ---: | ---: | ---: | ---: |
| Tabular branch only | 0.9898 | 0.9496 | 0.8655 | 0.0159 |
| Text branch only | 0.8102 | 0.6480 | 0.6462 | 0.0438 |
| Fused, uncalibrated | 0.9848 | 0.9488 | 0.8886 | 0.0070 |
| **Fused + isotonic** | **0.9841** | **0.9410** | **0.9019** | **0.0033** |

Positive (injected) rate on the test split: 8.36%, so PR-AUC is the number to read. Weights span [0.002, 0.998], mean 0.917.

Reliability diagram: `reports/figures/calibration.png`. Detail: `reports/tables/credibility_report.md`.

## Controlled contamination: the central experiment

**Positive injection (promotional inflation)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0027** ± 0.0038 | +0.4859 | +0.4886 | 0.0136 |
| 5% | **+0.0136** ± 0.0143 | +0.5032 | +0.4896 | 0.0625 |
| 10% | **+0.0299** ± 0.0247 | +0.5202 | +0.4903 | 0.1079 |
| 20% | **+0.0590** ± 0.0440 | +0.5522 | +0.4932 | 0.2020 |

Monotonic: **True** · r = **+0.9995** · Δ at 0% injection -0.0027 (the hosts' own baseline) · recovery MAE 0.0046

**Negative injection (review bombing)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0027** ± 0.0038 | +0.4859 | +0.4886 | 0.0136 |
| 5% | **-0.0212** ± 0.0180 | +0.4663 | +0.4875 | 0.0629 |
| 10% | **-0.0389** ± 0.0285 | +0.4467 | +0.4857 | 0.1101 |
| 20% | **-0.0804** ± 0.0502 | +0.4050 | +0.4855 | 0.2080 |

Monotonic: **True** · r = **-0.9993** · Δ at 0% injection -0.0027 (the hosts' own baseline) · recovery MAE 0.0025

**GATE PASSED: negative: monotonic=True, r=-0.9993, Δ span -0.0777; positive: monotonic=True, r=+0.9995, Δ span +0.0617**

Figure: `reports/figures/contamination_curve.png`.

## Ablation

| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 36 | 0.9841 | 0.9410 | 0.9019 | 0.0033 | +0.0672 | 0.0038 |
| − linguistic | 24 | 0.9876 | 0.9477 | 0.9103 | 0.0035 | +0.0682 | 0.0044 |
| − behavioural | 27 | 0.9795 | 0.9259 | 0.8886 | 0.0032 | +0.0664 | 0.0046 |
| − temporal | 30 | 0.9824 | 0.9297 | 0.8898 | 0.0034 | +0.0661 | 0.0039 |
| − relational | 27 | 0.9661 | 0.8721 | 0.8226 | 0.0028 | +0.0627 | 0.0109 |
| Text only | 0 | 0.8134 | 0.6319 | 0.6658 | 0.0066 | +0.0671 | 0.0099 |
| Hard filter instead of soft weighting | 36 | 0.9841 | 0.9410 | 0.9019 | 0.0033 | +0.0674 | 0.0033 |

Detail: `reports/tables/ablation_results.md`. Figure: `reports/figures/ablation.png`.

## Cross-dataset audit: the headline

Ranked on the common plan, the evidence every corpus supports. These Δ values are comparable; the own-capability column is not comparable across rows.

| Corpus | n | Δ (common plan) | Δ (own capability) | Tier | Features |
| --- | ---: | ---: | ---: | --- | ---: |
| Datafiniti Amazon Device Reviews | 10,000 | **-0.0047** | -0.0069 | moderate | 22 |
| Amazon Fine Food Reviews | 10,000 | **-0.0058** | -0.0029 | high | 36 |
| Women's E-Commerce Clothing Reviews | 10,000 | **-0.0119** | -0.0150 | low | 18 |
| Flipkart Product Reviews | 10,000 | **-0.0124** | -0.0225 | low | 18 |

Comparability warnings on the own-capability column:

- Datafiniti Amazon Device Reviews (run-20260927-073007-9ba090) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: relational active → partial (14 features absent, 0 extra).
- Women's E-Commerce Clothing Reviews (run-20260927-073047-d40547) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).
- Flipkart Product Reviews (run-20260927-073202-d5f691) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).

Detail: `reports/tables/cross_dataset_audit.md`. Figure: `reports/figures/delta_by_dataset.png`.

## What these numbers are not

- The credibility metrics measure recovery of **injected** manipulation. The positives are known because this project created them; the negatives are real reviews only *presumed* genuine. They are not a measurement of real fraud detection.
- Δ on a sample is a claim about that sample. Every run records its dataset, slice, sample size and seed for that reason.
- A corpus's E is measured by an instrument trained on one reference corpus, so domain shift raises it as surely as manipulation does. The cross-dataset ranking is a flag for investigation, not a measured fraud rate.
- Δ is comparable only between runs from the same instrument under the same feature plan. The comparison view and the audit table refuse to rank runs that are not.
- The system reports a statistical likelihood, never a finding of fraud, and reviewer identifiers are pseudonymised throughout.

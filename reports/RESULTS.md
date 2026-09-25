# Results

Every number below is read from `reports/tables/`. Regenerate with `python -m src.cli reproduce`.

## The instrument

`inst-20260922-484ca370`, trained 2026-09-22, seed 42.

- **Reference corpus:** Amazon Fine Food Reviews (CC0-1.0), 50,000 reviews over 8,543 products, plus 4,348 injected reviews (8.0%) whose labels are known by construction.
- **Text branch:** Salminen et al. fake reviews corpus (CC-BY-4.0), held-out ROC-AUC 0.9845 on human-versus-machine.
- **Features:** 34 of 37. Skipped, because the reference corpus cannot support them: `beh_verified_purchase`, `beh_category_breadth`, `tmp_hour`.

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
| Tabular branch only | 0.9872 | 0.9402 | 0.8535 | 0.0179 |
| Text branch only | 0.8060 | 0.6285 | 0.6316 | 0.0430 |
| Fused, uncalibrated | 0.9848 | 0.9441 | 0.8778 | 0.0082 |
| **Fused + isotonic** | **0.9841** | **0.9352** | **0.8972** | **0.0026** |

Positive (injected) rate on the test split: 8.62%, so PR-AUC is the number to read. Weights span [0.002, 0.999], mean 0.914.

Reliability diagram: `reports/figures/calibration.png`. Detail: `reports/tables/credibility_report.md`.

## Controlled contamination: the central experiment

**Positive injection (promotional inflation)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0052** ± 0.0064 | +0.4859 | +0.4911 | 0.0209 |
| 5% | **+0.0111** ± 0.0164 | +0.5028 | +0.4917 | 0.0680 |
| 10% | **+0.0245** ± 0.0267 | +0.5173 | +0.4928 | 0.1130 |
| 20% | **+0.0546** ± 0.0482 | +0.5482 | +0.4936 | 0.2083 |

Monotonic: **True** · r = **+0.9996** · Δ at 0% injection -0.0052 (the hosts' own baseline) · recovery MAE 0.0059

**Negative injection (review bombing)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0052** ± 0.0064 | +0.4859 | +0.4911 | 0.0209 |
| 5% | **-0.0224** ± 0.0184 | +0.4661 | +0.4885 | 0.0681 |
| 10% | **-0.0397** ± 0.0305 | +0.4470 | +0.4867 | 0.1151 |
| 20% | **-0.0811** ± 0.0564 | +0.4041 | +0.4852 | 0.2121 |

Monotonic: **True** · r = **-0.9987** · Δ at 0% injection -0.0052 (the hosts' own baseline) · recovery MAE 0.0044

**GATE PASSED: negative: monotonic=True, r=-0.9987, Δ span -0.0759; positive: monotonic=True, r=+0.9996, Δ span +0.0598**

Figure: `reports/figures/contamination_curve.png`.

## Ablation

| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 34 | 0.9841 | 0.9352 | 0.8972 | 0.0026 | +0.0696 | 0.0032 |
| − linguistic | 22 | 0.9865 | 0.9484 | 0.9148 | 0.0020 | +0.0666 | 0.0058 |
| − behavioural | 25 | 0.9787 | 0.9192 | 0.8880 | 0.0035 | +0.0691 | 0.0036 |
| − temporal | 28 | 0.9844 | 0.9284 | 0.8810 | 0.0034 | +0.0689 | 0.0018 |
| − relational | 27 | 0.9655 | 0.8635 | 0.8221 | 0.0025 | +0.0653 | 0.0090 |
| Text only | 0 | 0.8057 | 0.5987 | 0.6388 | 0.0083 | +0.0673 | 0.0090 |
| Hard filter instead of soft weighting | 34 | 0.9841 | 0.9352 | 0.8972 | 0.0026 | +0.0698 | 0.0017 |

Detail: `reports/tables/ablation_results.md`. Figure: `reports/figures/ablation.png`.

## Cross-dataset audit: the headline

Ranked on the common plan, the evidence every corpus supports. These Δ values are comparable; the own-capability column is not comparable across rows.

| Corpus | n | Δ (common plan) | Δ (own capability) | Tier | Features |
| --- | ---: | ---: | ---: | --- | ---: |
| Datafiniti Amazon Device Reviews | 10,000 | **-0.0046** | +0.0092 | moderate | 20 |
| Amazon Fine Food Reviews | 10,000 | **-0.0072** | -0.0032 | high | 34 |
| Flipkart Product Reviews | 10,000 | **-0.0103** | -0.0135 | low | 16 |
| Women's E-Commerce Clothing Reviews | 10,000 | **-0.0150** | -0.0183 | low | 16 |

Comparability warnings on the own-capability column:

- Datafiniti Amazon Device Reviews (run-20260922-160028-83623a) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: relational active → partial (14 features absent, 0 extra).
- Women's E-Commerce Clothing Reviews (run-20260922-160115-5e09e6) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).
- Flipkart Product Reviews (run-20260922-160231-697374) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).

Detail: `reports/tables/cross_dataset_audit.md`. Figure: `reports/figures/delta_by_dataset.png`.

## What these numbers are not

- The credibility metrics measure recovery of **injected** manipulation. The positives are known because this project created them; the negatives are real reviews only *presumed* genuine. They are not a measurement of real fraud detection.
- Δ on a sample is a claim about that sample. Every run records its dataset, slice, sample size and seed for that reason.
- A corpus's E is measured by an instrument trained on one reference corpus, so domain shift raises it as surely as manipulation does. The cross-dataset ranking is a flag for investigation, not a measured fraud rate.
- Δ is comparable only between runs from the same instrument under the same feature plan. The comparison view and the audit table refuse to rank runs that are not.
- The system reports a statistical likelihood, never a finding of fraud, and reviewer identifiers are pseudonymised throughout.

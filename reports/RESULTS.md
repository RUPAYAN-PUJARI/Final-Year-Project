# Results

### Corpus

`synthetic` — **49,406 reviews** across 600 products and 12,973 reviewers, 2023-01-03 to 2026-06-30. 5.3% of labelled rows are manipulated.

### Sentiment against the mandatory baselines

| System | Accuracy | Macro-F1 | F1 neutral |
| --- | ---: | ---: | ---: |
| **TrustLens fine-tuned (linear)** | 0.9148 | **0.7997** | 0.5434 |
| twitter-roberta (off-the-shelf) | 0.9030 | 0.6162 | 0.0501 |
| VADER | 0.8422 | 0.5607 | 0.0793 |
| TextBlob | 0.6925 | 0.5173 | 0.1285 |

Fine-tuned model beats every baseline by +0.1836 macro-F1.

The neutral class is where the lexicon methods collapse: three stars is a withheld judgement rather than a negative one, and a polarity lexicon has nothing to key on.

### Credibility model

| Model | ROC-AUC | PR-AUC | F1 | ECE |
| --- | ---: | ---: | ---: | ---: |
| Tabular branch only | 0.9931 | 0.9707 | 0.9235 | 0.0048 |
| Text branch only | 0.7698 | 0.6116 | 0.4564 | 0.1674 |
| Fused, uncalibrated | 0.9818 | 0.9519 | 0.9259 | 0.0040 |
| **Fused + isotonic** | **0.9815** | **0.9443** | **0.9259** | **0.0034** |

Positive rate on the test split is 5.54%, so PR-AUC is the number to read. Isotonic calibration moved ECE from 0.0040 to 0.0034; weights span [0.000, 1.000] with mean 0.946. A collapsed weight range would drive Δ to zero at every contamination rate.

Reliability diagram: `reports/figures/calibration.png`.

**Worth stating plainly:** the tabular branch alone reaches PR-AUC 0.9707, above the fused model's 0.9443. The text branch is weak here (0.6116) and the fusion still gives it non-trivial weight, so combining costs a little rather than paying. That is a property of this corpus — a large share of its bought reviews are written in an ordinary register precisely so that text evidence will not catch them — and it is the kind of result the ablation exists to surface rather than hide.

### Controlled contamination — the central experiment

**Positive injection (promotional inflation)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **+0.0082** ± 0.0053 | +0.5351 | +0.5269 | 0.0308 |
| 5% | **+0.0302** ± 0.0075 | +0.5568 | +0.5266 | 0.0779 |
| 10% | **+0.0535** ± 0.0123 | +0.5803 | +0.5268 | 0.1281 |
| 20% | **+0.0982** ± 0.0228 | +0.6249 | +0.5267 | 0.2243 |

Monotonic: **True** · correlation r = **+1.0000** · Δ at 0% injection +0.0082 (the false-alarm floor)

**Negative injection (review bombing)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **+0.0082** ± 0.0053 | +0.5351 | +0.5269 | 0.0308 |
| 5% | **-0.0652** ± 0.0093 | +0.4612 | +0.5265 | 0.0813 |
| 10% | **-0.1441** ± 0.0122 | +0.3822 | +0.5263 | 0.1320 |
| 20% | **-0.2948** ± 0.0204 | +0.2318 | +0.5266 | 0.2266 |

Monotonic: **True** · correlation r = **-0.9999** · Δ at 0% injection +0.0082 (the false-alarm floor)

GATE PASSED — negative: monotonic=True, r=-0.9999, Δ span -0.3030; positive: monotonic=True, r=+1.0000, Δ span +0.0900

Figure: `reports/figures/contamination_curve.png`. Δ is in sentiment units and cannot be differenced against a rate, so recovery error is measured on E, which shares the rate's scale by construction.

### Ablation

| Configuration | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 0.9815 | 0.9443 | 0.9259 | 0.0034 | +0.0757 | 0.0040 |
| − linguistic | 0.9779 | 0.9338 | 0.9195 | 0.0038 | +0.0781 | 0.0054 |
| − behavioural | 0.9639 | 0.8562 | 0.8395 | 0.0019 | +0.0746 | 0.0042 |
| − temporal | 0.9754 | 0.9227 | 0.8927 | 0.0031 | +0.0751 | 0.0053 |
| − relational | 0.9805 | 0.9361 | 0.9128 | 0.0023 | +0.0750 | 0.0026 |
| Text only | 0.7749 | 0.5868 | 0.7136 | 0.0026 | +0.0756 | 0.0024 |
| Hard filter instead of soft weighting | 0.9815 | 0.9443 | 0.9259 | 0.0034 | +0.0750 | 0.0047 |

Removing **behavioural** costs the most PR-AUC (0.0881 lost) — it is the load-bearing family.
**Text only** reaches PR-AUC 0.5868 against the full model's 0.9443. That gap is what the account-level and graph-level evidence buys, and it is the argument for this project over a plain text classifier.
Soft weighting recovers the injection rate more accurately (soft 0.0040 against hard 0.0047), which answers the §1.4 design question with evidence rather than assertion.

Figure: `reports/figures/ablation.png`.

### Cost

Feature extraction over 49,406 reviews: **103s** total (linguistic 94s, behavioural 1s, temporal 1s, relational 7s). Perplexity is excluded — it is cached by a hash of the review text and only ever scores text it has not seen.

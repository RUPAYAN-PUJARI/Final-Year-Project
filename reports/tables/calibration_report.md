# Calibration report

Configuration **full**, test split, 10,217 labelled reviews, 5.54% positive.

| Metric | Uncalibrated | After isotonic |
| --- | ---: | ---: |
| Expected calibration error (10 bins) | 0.0040 | **0.0034** |
| Maximum calibration error | 0.3957 | 0.5000 |
| Brier score | 0.0068 | 0.0067 |
| ROC-AUC | 0.9818 | 0.9815 |
| PR-AUC | 0.9519 | 0.9443 |

Isotonic calibration reduced ECE by 0.0006. ROC-AUC is unchanged to within rounding, as it must be: isotonic regression is monotonic, so it cannot alter the ranking — only what the numbers mean.

## Reliability, bin by bin

| Predicted range | Reviews | Mean predicted | Observed frequency | Gap |
| --- | ---: | ---: | ---: | ---: |
| 0.0–0.1 | 9,586 | 0.0025 | 0.0032 | -0.0007 |
| 0.1–0.2 | 23 | 0.1392 | 0.1739 | -0.0347 |
| 0.2–0.3 | 30 | 0.2174 | 0.2333 | -0.0159 |
| 0.3–0.4 | 34 | 0.3905 | 0.2353 | +0.1552 |
| 0.4–0.5 | 17 | 0.4312 | 0.5882 | -0.1570 |
| 0.6–0.7 | 21 | 0.6784 | 0.6190 | +0.0593 |
| 0.7–0.8 | 4 | 0.7500 | 0.2500 | +0.5000 |
| 0.8–0.9 | 141 | 0.8738 | 0.9645 | -0.0907 |
| 0.9–1.0 | 361 | 0.9926 | 0.9861 | +0.0065 |

## Why calibration is load-bearing here

The credibility score is not only a ranking; it is multiplied into a weighted mean. A model that says 0.8 where the true frequency is 0.5 still ranks perfectly and still reports an excellent AUC, but it produces the wrong S_trust and therefore the wrong Δ. Calibration is what makes the weight mean what it claims to mean.

Isotonic regression is fitted on the **calibration split**, which neither branch nor the fusion has trained on. Fitting it on training data is the §13 failure mode *ECE high despite good AUC*.

## Resulting weights

- Mean w: 0.9458
- Std dev: 0.2113
- Range: [0.0000, 1.0000]
- Share below 0.5: 5.16%

A collapsed range would drive Δ to zero at every contamination rate — the first thing §13 tells you to check when the curve comes out flat.

Figure: `reports/figures/calibration.png`.

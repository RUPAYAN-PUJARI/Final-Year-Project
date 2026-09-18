# Controlled contamination results

12 host products, 5 seeds per rate, both polarities. Values are means over seeds and host products; ± is the standard deviation across runs.

Nothing is refitted on the contaminated corpus — the credibility model, the sentiment model and the feature imputation parameters all come from the original training split, as they would at deployment.

## Negative injection (review bombing)

| True rate | Δ | S_naive | S_trust | E (exposure) | w̄ injected | w̄ genuine |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **+0.0082** ± 0.0053 | +0.5351 | +0.5269 | 0.0308 ± 0.0184 | — | 0.969 |
| 5% | **-0.0652** ± 0.0093 | +0.4612 | +0.5265 | 0.0813 ± 0.0197 | 0.000 | 0.966 |
| 10% | **-0.1441** ± 0.0122 | +0.3822 | +0.5263 | 0.1320 ± 0.0176 | 0.000 | 0.966 |
| 20% | **-0.2948** ± 0.0204 | +0.2318 | +0.5266 | 0.2266 ± 0.0143 | 0.000 | 0.968 |

- Monotonic in the expected direction: **True**
- Correlation between rate and Δ: **r = -0.9999**
- Δ at 0% injection: +0.0082 — the false-alarm floor
- Exposure MAE against the true rate: 0.0302 (baseline-corrected 0.0015)

## Positive injection (promotional inflation)

| True rate | Δ | S_naive | S_trust | E (exposure) | w̄ injected | w̄ genuine |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **+0.0082** ± 0.0053 | +0.5351 | +0.5269 | 0.0308 ± 0.0184 | — | 0.969 |
| 5% | **+0.0302** ± 0.0075 | +0.5568 | +0.5266 | 0.0779 ± 0.0170 | 0.000 | 0.969 |
| 10% | **+0.0535** ± 0.0123 | +0.5803 | +0.5268 | 0.1281 ± 0.0154 | 0.000 | 0.970 |
| 20% | **+0.0982** ± 0.0228 | +0.6249 | +0.5267 | 0.2243 ± 0.0132 | 0.000 | 0.971 |

- Monotonic in the expected direction: **True**
- Correlation between rate and Δ: **r = +1.0000**
- Δ at 0% injection: +0.0082 — the false-alarm floor
- Exposure MAE against the true rate: 0.0278 (baseline-corrected 0.0030)

## Verdict

**GATE PASSED — negative: monotonic=True, r=-0.9999, Δ span -0.3030; positive: monotonic=True, r=+1.0000, Δ span +0.0900**

## How to read Δ and E

Δ is in sentiment units — the gap between what the visible average says and what the credible reviews say. It cannot be differenced against an injection rate, which is a fraction, so the recovery error above uses **E**, the share of the corpus the model declines to trust, which shares the rate's scale by construction.

The non-zero Δ at 0% injection is the method's false-alarm floor: the credibility model distrusts some genuine reviews. Reporting it is the point; subtracting it away would not be.

One property of this injection worth stating: each injected review comes from its own throwaway account, which models a campaign bought in bulk rather than a ring of long-lived accounts. It therefore exercises the linguistic and text evidence and the singleton/verification signals, but not co-review structure — the base corpus's own rings are what exercise that.

Figures: `reports/figures/contamination_curve.png`, `reports/figures/contamination_weights.png`.

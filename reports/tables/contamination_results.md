# Controlled contamination results

12 host products from **Amazon Fine Food Reviews** that the instrument (`inst-20260928-be29890a`) never trained on, 1,789 real reviews between them; 5 seeds per rate; both polarities. Injected text is machine-generated (Salminen et al., CC BY 4.0) from a pool the text branch never saw. Values are means over seeds and hosts; ± is the standard deviation. Nothing is refitted on a contaminated corpus.

## Positive injection (promotional inflation)

| True rate | Δ | S_naive | S_trust | E | w̄ injected | w̄ real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0001** ± 0.0027 | +0.4859 | +0.4860 | 0.0118 ± 0.0039 | — | 0.988 |
| 5% | **+0.0168** ± 0.0125 | +0.5032 | +0.4864 | 0.0609 ± 0.0052 | 0.035 | 0.988 |
| 10% | **+0.0332** ± 0.0225 | +0.5202 | +0.4870 | 0.1073 ± 0.0049 | 0.039 | 0.988 |
| 20% | **+0.0635** ± 0.0426 | +0.5522 | +0.4886 | 0.2026 ± 0.0089 | 0.039 | 0.987 |

- Monotonic in the expected direction: **True**
- Correlation between rate and Δ: **r = +0.9996**
- Δ at 0%: -0.0001: the hosts' own baseline, false alarms plus any real manipulation they already carried
- Recovery error, MAE(E − E₀, rate): 0.0037

## Negative injection (review bombing)

| True rate | Δ | S_naive | S_trust | E | w̄ injected | w̄ real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0001** ± 0.0027 | +0.4859 | +0.4860 | 0.0118 ± 0.0039 | — | 0.988 |
| 5% | **-0.0191** ± 0.0172 | +0.4663 | +0.4854 | 0.0614 ± 0.0051 | 0.027 | 0.988 |
| 10% | **-0.0369** ± 0.0284 | +0.4467 | +0.4837 | 0.1077 ± 0.0046 | 0.033 | 0.988 |
| 20% | **-0.0787** ± 0.0484 | +0.4050 | +0.4838 | 0.2063 ± 0.0065 | 0.019 | 0.987 |

- Monotonic in the expected direction: **True**
- Correlation between rate and Δ: **r = -0.9994**
- Δ at 0%: -0.0001: the hosts' own baseline, false alarms plus any real manipulation they already carried
- Recovery error, MAE(E − E₀, rate): 0.0025

## Verdict

**GATE PASSED: negative: monotonic=True, r=-0.9994, Δ span -0.0787; positive: monotonic=True, r=+0.9996, Δ span +0.0636**

## Reading it

Δ is in sentiment units: the gap between the visible average and what the credible reviews say. A rate is a fraction, so recovery is measured on E, the share of the corpus the model declines to trust, above its 0% baseline.

Injected campaigns follow `config/config.yaml` → `injection`: rings of new accounts posting rewordings in a burst, lone shills, and established host reviewers paid to post. Their text is drawn to match the host corpus's own length distribution, so the curve cannot be recovering a length signature left by the generator: a length-only detector scores PR-AUC 0.104 against a 0.080 base rate. What the curve shows is recovery of *this* injection. It supports, but does not by itself prove, sensitivity to real manipulation of the same kinds.

Figures: `reports/figures/contamination_curve.png`, `reports/figures/contamination_weights.png`.

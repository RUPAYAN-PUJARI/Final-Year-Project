# Controlled contamination results

12 host products from **Amazon Fine Food Reviews** that the instrument (`inst-20260927-b06f7b4f`) never trained on, 1,789 real reviews between them; 5 seeds per rate; both polarities. Injected text is machine-generated (Salminen et al., CC BY 4.0) from a pool the text branch never saw. Values are means over seeds and hosts; ± is the standard deviation. Nothing is refitted on a contaminated corpus.

## Positive injection (promotional inflation)

| True rate | Δ | S_naive | S_trust | E | w̄ injected | w̄ real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0027** ± 0.0038 | +0.4859 | +0.4886 | 0.0136 ± 0.0045 | — | 0.986 |
| 5% | **+0.0136** ± 0.0143 | +0.5032 | +0.4896 | 0.0625 ± 0.0054 | 0.039 | 0.986 |
| 10% | **+0.0299** ± 0.0247 | +0.5202 | +0.4903 | 0.1079 ± 0.0062 | 0.049 | 0.986 |
| 20% | **+0.0590** ± 0.0440 | +0.5522 | +0.4932 | 0.2020 ± 0.0103 | 0.050 | 0.985 |

- Monotonic in the expected direction: **True**
- Correlation between rate and Δ: **r = +0.9995**
- Δ at 0%: -0.0027: the hosts' own baseline, false alarms plus any real manipulation they already carried
- Recovery error, MAE(E − E₀, rate): 0.0046

## Negative injection (review bombing)

| True rate | Δ | S_naive | S_trust | E | w̄ injected | w̄ real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0027** ± 0.0038 | +0.4859 | +0.4886 | 0.0136 ± 0.0045 | — | 0.986 |
| 5% | **-0.0212** ± 0.0180 | +0.4663 | +0.4875 | 0.0629 ± 0.0056 | 0.024 | 0.986 |
| 10% | **-0.0389** ± 0.0285 | +0.4467 | +0.4857 | 0.1101 ± 0.0052 | 0.024 | 0.986 |
| 20% | **-0.0804** ± 0.0502 | +0.4050 | +0.4855 | 0.2080 ± 0.0061 | 0.016 | 0.986 |

- Monotonic in the expected direction: **True**
- Correlation between rate and Δ: **r = -0.9993**
- Δ at 0%: -0.0027: the hosts' own baseline, false alarms plus any real manipulation they already carried
- Recovery error, MAE(E − E₀, rate): 0.0025

## Verdict

**GATE PASSED: negative: monotonic=True, r=-0.9993, Δ span -0.0777; positive: monotonic=True, r=+0.9995, Δ span +0.0617**

## Reading it

Δ is in sentiment units: the gap between the visible average and what the credible reviews say. A rate is a fraction, so recovery is measured on E, the share of the corpus the model declines to trust, above its 0% baseline.

Injected campaigns follow `config/config.yaml` → `injection`: rings of new accounts posting rewordings in a burst, lone shills, and established host reviewers paid to post. Their text is drawn to match the host corpus's own length distribution, so the curve cannot be recovering a length signature left by the generator: a length-only detector scores PR-AUC 0.104 against a 0.080 base rate. What the curve shows is recovery of *this* injection. It supports, but does not by itself prove, sensitivity to real manipulation of the same kinds.

Figures: `reports/figures/contamination_curve.png`, `reports/figures/contamination_weights.png`.

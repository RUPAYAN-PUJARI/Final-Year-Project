# Controlled contamination results

12 host products from **Amazon Fine Food Reviews** that the instrument (`inst-20260922-484ca370`) never trained on, 1,789 real reviews between them; 5 seeds per rate; both polarities. Injected text is machine-generated (Salminen et al., CC BY 4.0) from a pool the text branch never saw. Values are means over seeds and hosts; ± is the standard deviation. Nothing is refitted on a contaminated corpus.

## Positive injection (promotional inflation)

| True rate | Δ | S_naive | S_trust | E | w̄ injected | w̄ real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0052** ± 0.0064 | +0.4859 | +0.4911 | 0.0209 ± 0.0114 | — | 0.979 |
| 5% | **+0.0111** ± 0.0164 | +0.5028 | +0.4917 | 0.0680 ± 0.0108 | 0.045 | 0.980 |
| 10% | **+0.0245** ± 0.0267 | +0.5173 | +0.4928 | 0.1130 ± 0.0103 | 0.054 | 0.980 |
| 20% | **+0.0546** ± 0.0482 | +0.5482 | +0.4936 | 0.2083 ± 0.0107 | 0.043 | 0.979 |

- Monotonic in the expected direction: **True**
- Correlation between rate and Δ: **r = +0.9996**
- Δ at 0%: -0.0052: the hosts' own baseline, false alarms plus any real manipulation they already carried
- Recovery error, MAE(E − E₀, rate): 0.0059

## Negative injection (review bombing)

| True rate | Δ | S_naive | S_trust | E | w̄ injected | w̄ real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0052** ± 0.0064 | +0.4859 | +0.4911 | 0.0209 ± 0.0114 | — | 0.979 |
| 5% | **-0.0224** ± 0.0184 | +0.4661 | +0.4885 | 0.0681 ± 0.0110 | 0.032 | 0.980 |
| 10% | **-0.0397** ± 0.0305 | +0.4470 | +0.4867 | 0.1151 ± 0.0104 | 0.028 | 0.980 |
| 20% | **-0.0811** ± 0.0564 | +0.4041 | +0.4852 | 0.2121 ± 0.0109 | 0.023 | 0.979 |

- Monotonic in the expected direction: **True**
- Correlation between rate and Δ: **r = -0.9987**
- Δ at 0%: -0.0052: the hosts' own baseline, false alarms plus any real manipulation they already carried
- Recovery error, MAE(E − E₀, rate): 0.0044

## Verdict

**GATE PASSED: negative: monotonic=True, r=-0.9987, Δ span -0.0759; positive: monotonic=True, r=+0.9996, Δ span +0.0598**

## Reading it

Δ is in sentiment units: the gap between the visible average and what the credible reviews say. A rate is a fraction, so recovery is measured on E, the share of the corpus the model declines to trust, above its 0% baseline.

Injected campaigns follow `config/config.yaml` → `injection`: rings of new accounts posting rewordings in a burst, lone shills, and established host reviewers paid to post. Their text is drawn to match the host corpus's own length distribution, so the curve cannot be recovering a length signature left by the generator: a length-only detector scores PR-AUC 0.104 against a 0.080 base rate. What the curve shows is recovery of *this* injection. It supports, but does not by itself prove, sensitivity to real manipulation of the same kinds.

Figures: `reports/figures/contamination_curve.png`, `reports/figures/contamination_weights.png`.

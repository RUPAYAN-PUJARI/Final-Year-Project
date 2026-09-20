# Controlled contamination results

12 host products from **Amazon Fine Food Reviews** that the instrument (`inst-20260920-3f9407e3`) never trained on, 1,789 real reviews between them; 5 seeds per rate; both polarities. Injected text is machine-generated (Salminen et al., CC BY 4.0) from a pool the text branch never saw. Values are means over seeds and hosts; ± is the standard deviation. Nothing is refitted on a contaminated corpus.

## Positive injection (promotional inflation)

| True rate | Δ | S_naive | S_trust | E | w̄ injected | w̄ real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0029** ± 0.0032 | +0.4859 | +0.4888 | 0.0182 ± 0.0075 | — | 0.982 |
| 5% | **+0.0105** ± 0.0138 | +0.5017 | +0.4913 | 0.0629 ± 0.0111 | 0.120 | 0.981 |
| 10% | **+0.0231** ± 0.0256 | +0.5161 | +0.4930 | 0.1075 ± 0.0099 | 0.099 | 0.981 |
| 20% | **+0.0481** ± 0.0495 | +0.5444 | +0.4962 | 0.2005 ± 0.0122 | 0.078 | 0.980 |

- Monotonic in the expected direction: **True**
- Correlation between rate and Δ: **r = +0.9999**
- Δ at 0%: -0.0029: the hosts' own baseline, false alarms plus any real manipulation they already carried
- Recovery error, MAE(E − E₀, rate): 0.0084

## Negative injection (review bombing)

| True rate | Δ | S_naive | S_trust | E | w̄ injected | w̄ real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0029** ± 0.0032 | +0.4859 | +0.4888 | 0.0182 ± 0.0075 | — | 0.982 |
| 5% | **-0.0099** ± 0.0218 | +0.4747 | +0.4846 | 0.0645 ± 0.0102 | 0.065 | 0.982 |
| 10% | **-0.0184** ± 0.0326 | +0.4652 | +0.4835 | 0.1117 ± 0.0095 | 0.040 | 0.983 |
| 20% | **-0.0354** ± 0.0666 | +0.4450 | +0.4804 | 0.2072 ± 0.0117 | 0.033 | 0.983 |

- Monotonic in the expected direction: **True**
- Correlation between rate and Δ: **r = -0.9993**
- Δ at 0%: -0.0029: the hosts' own baseline, false alarms plus any real manipulation they already carried
- Recovery error, MAE(E − E₀, rate): 0.0053

## Verdict

**GATE PASSED: negative: monotonic=True, r=-0.9993, Δ span -0.0324; positive: monotonic=True, r=+0.9999, Δ span +0.0510**

## Reading it

Δ is in sentiment units: the gap between the visible average and what the credible reviews say. A rate is a fraction, so recovery is measured on E, the share of the corpus the model declines to trust, above its 0% baseline.

Injected campaigns follow `config/config.yaml` → `injection`: rings of new accounts posting rewordings in a burst, lone shills, and established host reviewers paid to post. What the curve shows is recovery of *this* injection. It supports, but does not by itself prove, sensitivity to real manipulation of the same kinds.

Figures: `reports/figures/contamination_curve.png`, `reports/figures/contamination_weights.png`.

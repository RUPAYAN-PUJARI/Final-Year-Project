# Feature extraction time budget

Configuration: **full** — 49,406 reviews.

| Family | Features | Wall time (s) | Reviews/s | Share |
| --- | ---: | ---: | ---: | ---: |
| linguistic | 12 | 93.7 | 527 | 91% |
| behavioural | 11 | 1.4 | 35,946 | 1% |
| temporal | 7 | 1.0 | 50,321 | 1% |
| relational | 7 | 7.0 | 7,024 | 7% |
| **total** | **37** | **103.1** | | |

Relational cost is dominated by the top-k similarity search; the reviewer-projected graph is built only over reviewers whose product-degree could reach the co-review threshold, which keeps it sparse (BUILD_SPEC §7.2.4).

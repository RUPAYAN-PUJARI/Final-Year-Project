# Feature extraction time budget

Configuration: **linguistic+behavioural+relational** — 49,406 reviews.

| Family | Features | Wall time (s) | Reviews/s | Share |
| --- | ---: | ---: | ---: | ---: |
| linguistic | 12 | 92.6 | 534 | 92% |
| behavioural | 11 | 1.4 | 36,644 | 1% |
| relational | 7 | 6.9 | 7,135 | 7% |
| **total** | **30** | **100.9** | | |

Relational cost is dominated by the top-k similarity search; the reviewer-projected graph is built only over reviewers whose product-degree could reach the co-review threshold, which keeps it sparse (BUILD_SPEC §7.2.4).

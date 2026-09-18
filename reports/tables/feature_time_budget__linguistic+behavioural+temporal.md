# Feature extraction time budget

Configuration: **linguistic+behavioural+temporal** — 49,406 reviews.

| Family | Features | Wall time (s) | Reviews/s | Share |
| --- | ---: | ---: | ---: | ---: |
| linguistic | 12 | 94.0 | 526 | 97% |
| behavioural | 11 | 1.5 | 32,524 | 2% |
| temporal | 7 | 1.0 | 50,539 | 1% |
| **total** | **30** | **96.5** | | |

Relational cost is dominated by the top-k similarity search; the reviewer-projected graph is built only over reviewers whose product-degree could reach the co-review threshold, which keeps it sparse (BUILD_SPEC §7.2.4).

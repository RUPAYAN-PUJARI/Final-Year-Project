# Feature extraction time budget

Configuration: **linguistic+temporal+relational** — 49,406 reviews.

| Family | Features | Wall time (s) | Reviews/s | Share |
| --- | ---: | ---: | ---: | ---: |
| linguistic | 12 | 98.8 | 500 | 92% |
| temporal | 7 | 1.0 | 49,621 | 1% |
| relational | 7 | 7.8 | 6,301 | 7% |
| **total** | **26** | **107.6** | | |

Relational cost is dominated by the top-k similarity search; the reviewer-projected graph is built only over reviewers whose product-degree could reach the co-review threshold, which keeps it sparse (BUILD_SPEC §7.2.4).

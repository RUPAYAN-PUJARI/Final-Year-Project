# Feature extraction time budget

Configuration: **behavioural+temporal+relational** — 49,406 reviews.

| Family | Features | Wall time (s) | Reviews/s | Share |
| --- | ---: | ---: | ---: | ---: |
| behavioural | 11 | 1.4 | 35,966 | 14% |
| temporal | 7 | 1.0 | 51,570 | 10% |
| relational | 7 | 7.2 | 6,891 | 75% |
| **total** | **25** | **9.5** | | |

Relational cost is dominated by the top-k similarity search; the reviewer-projected graph is built only over reviewers whose product-degree could reach the co-review threshold, which keeps it sparse (BUILD_SPEC §7.2.4).

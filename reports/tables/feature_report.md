# Features on the reference corpus

34 of 37 features over 54,348 reviews. What the corpus cannot support is skipped, never zero-filled (SPEC_v3 §2.1).

## Time budget

| Family | Features | Wall time (s) | Reviews/s |
| --- | ---: | ---: | ---: |
| linguistic | 12 | 204.2 | 266 |
| behavioural | 9 | 0.8 | 70,624 |
| temporal | 6 | 12.4 | 4,374 |
| relational | 7 | 7.4 | 7,321 |
| **total** | **34** | **224.8** | |

Perplexity and embeddings are computed before the families run and are cached by text, so they are not in these timings.

## Skipped

| Feature | Why |
| --- | --- |
| `beh_verified_purchase` | the corpus has no verified-purchase flag |
| `beh_category_breadth` | the corpus has no product categories |
| `tmp_hour` | timestamps are day-resolution, so there is no time of day to read |

## Imputation

A value missing on *some* rows is filled with the training-split median of that feature and counted here. A field missing on the whole corpus is skipped above instead.

| Family | Feature | Fill value | Rows imputed |
| --- | --- | ---: | ---: |
| temporal | `tmp_bimodality` | 0.7303 | 10,681 |

Two fills are semantic rather than statistical: `beh_reviewer_rating_std` is 0 for a one-review account (it genuinely has no variance), and `tmp_reviewer_min_iat` is one year for a one-review account (no evidence of rapid posting).

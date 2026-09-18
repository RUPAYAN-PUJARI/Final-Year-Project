# Feature imputation

Strategy: any non-finite value is replaced with the **median of that feature over the training split**. Nothing is filled silently (BUILD_SPEC §12.7); every fill is counted here.

| Family | Feature | Fill value | Rows imputed |
| --- | --- | ---: | ---: |
| — | *no imputation was required* | — | 0 |

Two fills are semantic rather than statistical and bypass the median:

- `beh_reviewer_rating_std` is 0 for a single-review reviewer — they genuinely have no rating variance, and 0 coincides with the suspicious case of a reviewer who never varies.
- `tmp_reviewer_min_iat` is 365 days for a single-review reviewer, meaning *no evidence of rapid posting*. The training median would instead make singletons look like average posters.

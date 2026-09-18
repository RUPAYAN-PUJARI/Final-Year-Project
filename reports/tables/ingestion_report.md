# Ingestion report

- **Source:** `synthetic`
- **Generated:** 2026-08-28T18:03:33+00:00
- **Rows in → out:** 49,418 → 49,406 (99.98% retained)
- **Date range:** 2023-01-03T17:19:54+00:00 → 2026-06-30T00:19:15+00:00
- **Distinct products / reviewers / categories:** 600 / 12,973 / 2

## Rows dropped, by reason

| Reason | Rows |
| --- | ---: |
| missing required field | 0 |
| body shorter than min_body_tokens | 0 |
| exact duplicate (reviewer, product, body) | 12 |
| rating outside 1-5 | 0 |
| unparseable timestamp | 0 |

## Null rate by column

| Column | dtype | Nulls | Null rate |
| --- | --- | ---: | ---: |
| `review_id` | string | 0 | 0.00% |
| `product_id` | string | 0 | 0.00% |
| `reviewer_id` | string | 0 | 0.00% |
| `rating` | float64 | 0 | 0.00% |
| `title` | string | 0 | 0.00% |
| `body` | string | 0 | 0.00% |
| `timestamp` | datetime64[ns, UTC] | 0 | 0.00% |
| `verified_purchase` | boolean | 0 | 0.00% |
| `helpful_votes` | int64 | 0 | 0.00% |
| `product_category` | string | 0 | 0.00% |
| `source` | string | 0 | 0.00% |
| `is_synthetic` | bool | 0 | 0.00% |
| `label_weak` | Int64 | 0 | 0.00% |

## Rating distribution

| Rating | Count |
| ---: | ---: |
| 1 | 4,622 |
| 2 | 2,734 |
| 3 | 3,838 |
| 4 | 10,300 |
| 5 | 27,912 |

## Labels

- Rows carrying a label: 49,406 (100.00%)
- Positive (manipulated) rate among labelled rows: 5.32%

## Corpus composition

| Statistic | Value |
| --- | ---: |
| reviews | 49418 |
| products | 600 |
| reviewers | 12973 |
| manipulated | 2641 |
| rings | 18 |
| manipulation_rate | 0.0534 |

## Label provenance and notes

> Labels on the synthetic corpus are ground truth by construction: a row is positive if and only if this generator emitted it as ring, camouflage or shill traffic. They are not platform-filter proxies and not human judgements.

- 12 exact (reviewer, product, body) duplicates removed. Repeat submission is itself a manipulation signal and the count is retained here rather than discarded.

---

*`product_category` nulls are replaced with the literal `unknown` in the partitioned store because a parquet partition key cannot be null. The pre-fill null rate is the one reported above.*

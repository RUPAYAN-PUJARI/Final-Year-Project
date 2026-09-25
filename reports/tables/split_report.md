# Split report

Reviewer-disjoint three-way split (BUILD_SPEC §7.3.4). Assignment is a stable `blake2b(seed:reviewer_id)` hash, so the split reproduces exactly across runs and machines.

| Split | Reviews | Share | Reviewers | Share | Products | Positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 32,429 | 59.7% | 27,076 | 59.9% | 6,737 | 7.60% |
| calibration | 10,858 | 20.0% | 8,981 | 19.9% | 3,831 | 8.57% |
| test | 11,061 | 20.4% | 9,145 | 20.2% | 3,935 | 8.62% |

## Leakage check

**No reviewer appears in more than one split.**

| Pair | Shared reviewers |
| --- | ---: |
| train∩calibration | 0 |
| train∩test | 0 |
| calibration∩test | 0 |

*Review shares deviate slightly from the configured 60/20/20 because the split unit is the reviewer and reviewers differ in how much they post. That is the intended behaviour: balancing review counts exactly would require moving a reviewer across the boundary.*

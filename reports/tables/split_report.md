# Split report

Reviewer-disjoint three-way split (BUILD_SPEC §7.3.4). Assignment is a stable `blake2b(seed:reviewer_id)` hash, so the split reproduces exactly across runs and machines.

| Split | Reviews | Share | Reviewers | Share | Products | Positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 32,471 | 59.7% | 27,094 | 59.9% | 6,737 | 7.72% |
| calibration | 10,862 | 20.0% | 8,988 | 19.9% | 3,830 | 8.60% |
| test | 11,015 | 20.3% | 9,127 | 20.2% | 3,930 | 8.23% |

## Leakage check

**No reviewer appears in more than one split.**

| Pair | Shared reviewers |
| --- | ---: |
| train∩calibration | 0 |
| train∩test | 0 |
| calibration∩test | 0 |

*Review shares deviate slightly from the configured 60/20/20 because the split unit is the reviewer and reviewers differ in how much they post. That is the intended behaviour: balancing review counts exactly would require moving a reviewer across the boundary.*

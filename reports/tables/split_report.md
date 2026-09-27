# Split report

Reviewer-disjoint three-way split (BUILD_SPEC §7.3.4). Assignment is a stable `blake2b(seed:reviewer_id)` hash, so the split reproduces exactly across runs and machines.

| Split | Reviews | Share | Reviewers | Share | Products | Positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 32,451 | 59.7% | 27,322 | 60.0% | 6,737 | 7.66% |
| calibration | 10,867 | 20.0% | 9,042 | 19.8% | 3,840 | 8.64% |
| test | 11,030 | 20.3% | 9,188 | 20.2% | 3,925 | 8.36% |

## Leakage check

**No reviewer appears in more than one split.**

| Pair | Shared reviewers |
| --- | ---: |
| train∩calibration | 0 |
| train∩test | 0 |
| calibration∩test | 0 |

*Review shares deviate slightly from the configured 60/20/20 because the split unit is the reviewer and reviewers differ in how much they post. That is the intended behaviour: balancing review counts exactly would require moving a reviewer across the boundary.*

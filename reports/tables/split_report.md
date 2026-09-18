# Split report

Reviewer-disjoint three-way split (BUILD_SPEC §7.3.4). Assignment is a stable `blake2b(seed:reviewer_id)` hash, so the split reproduces exactly across runs and machines.

| Split | Reviews | Share | Reviewers | Share | Products | Positive rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 27,831 | 56.3% | 7,699 | 59.3% | 600 | 5.49% |
| calibration | 11,358 | 23.0% | 2,635 | 20.3% | 600 | 4.71% |
| test | 10,217 | 20.7% | 2,639 | 20.3% | 600 | 5.54% |

## Leakage check

**No reviewer appears in more than one split.**

| Pair | Shared reviewers |
| --- | ---: |
| train∩calibration | 0 |
| train∩test | 0 |
| calibration∩test | 0 |

*Review shares deviate slightly from the configured 60/20/20 because the split unit is the reviewer and reviewers differ in how much they post. That is the intended behaviour: balancing review counts exactly would require moving a reviewer across the boundary.*

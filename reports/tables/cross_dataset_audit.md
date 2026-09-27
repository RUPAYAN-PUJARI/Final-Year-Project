# Cross-dataset audit

Every corpus in the picker, audited by instrument `inst-20260927-b06f7b4f` on a 10,000-review sample of its first slice, seed 42. Reviews the instrument trained on are excluded from its own reference corpus, so nothing is scored by a model that saw it.

## Ranked on the common plan (comparable)

Text evidence only, which is all every corpus here supports. Same instrument, same feature plan, same sample size: these Δ values measure the same thing and can be ranked.

| Corpus | n | Δ (common) | 95% CI | E | Licence |
| --- | ---: | ---: | :---: | ---: | --- |
| Datafiniti Amazon Device Reviews | 10,000 | **-0.0047** | [-0.0062, -0.0033] | 0.0990 | CC-BY-NC-SA-4.0 |
| Amazon Fine Food Reviews | 10,000 | **-0.0058** | [-0.0067, -0.0050] | 0.0377 | CC0-1.0 |
| Women's E-Commerce Clothing Reviews | 10,000 | **-0.0119** | [-0.0131, -0.0107] | 0.0607 | CC0-1.0 |
| Flipkart Product Reviews | 10,000 | **-0.0124** | [-0.0156, -0.0092] | 0.1498 | ODbL-1.0 (database), DbCL-1.0 (contents) |

## At each corpus's own capability (NOT comparable with each other)

Each row uses everything that corpus supports, so each is the best estimate available for that corpus and none of them can be ranked against another. The evidence column says why.

| Corpus | Tier | Features | Evidence | Δ (own) | 95% CI | E |
| --- | --- | ---: | --- | ---: | :---: | ---: |
| Datafiniti Amazon Device Reviews | moderate | 22 | `lin:acti beh:part tem:part rel:part` | -0.0069 | [-0.0089, -0.0050] | 0.0866 |
| Amazon Fine Food Reviews | high | 36 | `lin:acti beh:part tem:part rel:acti` | -0.0029 | [-0.0039, -0.0021] | 0.0136 |
| Women's E-Commerce Clothing Reviews | low | 18 | `lin:acti beh:unav tem:part rel:part` | -0.0150 | [-0.0167, -0.0135] | 0.0444 |
| Flipkart Product Reviews | low | 18 | `lin:acti beh:unav tem:part rel:part` | -0.0225 | [-0.0288, -0.0167] | 0.2200 |

**Comparability warning.**

- Datafiniti Amazon Device Reviews (run-20260927-073007-9ba090) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: relational active → partial (14 features absent, 0 extra).
- Women's E-Commerce Clothing Reviews (run-20260927-073047-d40547) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).
- Flipkart Product Reviews (run-20260927-073202-d5f691) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).

*Common-plan runs: All selected runs share one instrument and one feature plan; their Δ values measure the same thing and can be ranked.*

## Reading it

The two tables answer different questions. The first ranks corpora on evidence they all share. The second says what each corpus is actually worth auditing for, given what it records.

The largest gap between the two is **Amazon Fine Food Reviews** (+0.0029): Δ -0.0058 on text alone against -0.0029 with everything that corpus supports. Where a corpus has reviewer ids and timestamps, the extra evidence moves the estimate; where it has neither, the two columns are the same number, and that equality is not reassurance. It means the corpus cannot show coordinated behaviour at all.

## The competing explanation

One instrument scores every corpus here, and it learned what a low-credibility review looks like from one reference corpus. A corpus that differs from that reference in domain, register or review length can therefore draw systematically lower weights without being more manipulated. Domain shift and contamination both raise E, and this design cannot separate them from the audit alone.

So read a high E as *this corpus looks unlike the reference corpus in the ways the credibility model associates with manipulation* — a flag for investigation, not a measured fraud rate. What licenses the method at all is the injection experiment (`contamination_results.md`), where the positives are known by construction and Δ tracks them monotonically. The defensible cross-corpus claim is the ranking under one shared plan, with the caveat that the ranking is partly a ranking of distance from the reference corpus.

That is the finding for the field: most public review benchmarks cannot be audited for coordination, because they were published without the identifiers that make coordination visible. A model trained on them inherits whatever they carry, and nobody can measure it.

> Positives are campaigns injected into the reference corpus, so they are known by construction. Negatives are the corpus's own reviews, only *presumed* genuine: a weak label, since the corpus may hold manipulation nobody has found. These metrics measure recovery of injected manipulation, not detection of real fraud, and the system reports a statistical likelihood, never an accusation (§12.6).

Figure: `reports/figures/delta_by_dataset.png`.

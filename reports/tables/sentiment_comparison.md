# Sentiment: trained model vs lexicon baselines

Held-out **test** split of the instrument's reference corpus, 4,000 reviews, reviewer-disjoint (BUILD_SPEC §7.3.4). Injected reviews are excluded: this measures sentiment on real review text.

| System | Accuracy | Macro-F1 | Weighted-F1 | F1 neg | F1 neu | F1 pos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TrustLens (linear) | 0.8640 | **0.6691** | 0.8652 | 0.7186 | 0.3511 | 0.9375 |
| twitter-roberta (off-the-shelf) | 0.8742 | **0.5808** | 0.8532 | 0.7271 | 0.0688 | 0.9466 |
| VADER | 0.8275 | **0.4960** | 0.7934 | 0.5332 | 0.0485 | 0.9065 |
| TextBlob | 0.7887 | **0.4797** | 0.7743 | 0.4195 | 0.1244 | 0.8953 |

**The trained model beats every baseline by +0.0883 macro-F1.**

## Caption

> Sentiment labels are derived from the star rating (1-2 negative, 3 neutral, 4-5 positive), not from human annotation. All three systems are scored against the same weak labels on the same reviewer-disjoint test split, so the comparison is fair, but the absolute numbers measure agreement with the rating rather than with ground-truth sentiment.

## Notes

- Scored on a seeded 4,000-review subsample of the test split: the off-the-shelf transformer takes minutes per thousand reviews on CPU. Every system saw the same rows.

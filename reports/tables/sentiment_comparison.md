# Sentiment: trained model vs lexicon baselines

Held-out **test** split of the instrument's reference corpus, 2,000 reviews, reviewer-disjoint (BUILD_SPEC §7.3.4). Injected reviews are excluded: this measures sentiment on real review text.

| System | Accuracy | Macro-F1 | Weighted-F1 | F1 neg | F1 neu | F1 pos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TrustLens (linear) | 0.8570 | **0.6551** | 0.8586 | 0.6981 | 0.3344 | 0.9328 |
| twitter-roberta (off-the-shelf) | 0.8715 | **0.5908** | 0.8536 | 0.7127 | 0.1156 | 0.9442 |
| VADER | 0.8245 | **0.4774** | 0.7880 | 0.4907 | 0.0361 | 0.9053 |
| TextBlob | 0.7775 | **0.4540** | 0.7620 | 0.3488 | 0.1254 | 0.8877 |

**The trained model beats every baseline by +0.0643 macro-F1.**

## Caption

> Sentiment labels are derived from the star rating (1-2 negative, 3 neutral, 4-5 positive), not from human annotation. All three systems are scored against the same weak labels on the same reviewer-disjoint test split, so the comparison is fair, but the absolute numbers measure agreement with the rating rather than with ground-truth sentiment.

## Notes

- Scored on a seeded 2,000-review subsample of the test split: the off-the-shelf transformer takes minutes per thousand reviews on CPU. Every system saw the same rows.

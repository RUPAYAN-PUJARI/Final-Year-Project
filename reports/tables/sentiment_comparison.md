# Sentiment: fine-tuned model vs lexicon baselines

Held-out **test** split, 10,217 reviews, reviewer-disjoint (BUILD_SPEC §7.3.4).

| System | Accuracy | Macro-F1 | Weighted-F1 | F1 neg | F1 neu | F1 pos |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TrustLens fine-tuned (linear) | 0.9148 | **0.7997** | 0.9195 | 0.8930 | 0.5434 | 0.9629 |
| twitter-roberta (off-the-shelf) | 0.9030 | **0.6162** | 0.8715 | 0.8367 | 0.0501 | 0.9617 |
| VADER | 0.8422 | **0.5607** | 0.8183 | 0.6830 | 0.0793 | 0.9198 |
| TextBlob | 0.6925 | **0.5173** | 0.7335 | 0.6029 | 0.1285 | 0.8205 |

**Fine-tuned model beats every baseline by +0.1836 macro-F1.**

## Caption

> Sentiment labels are derived from the star rating (1-2 negative, 3 neutral, 4-5 positive), not from human annotation. All three systems are scored against the same weak labels on the same reviewer-disjoint test split, so the comparison is fair, but the absolute numbers measure agreement with the rating rather than with ground-truth sentiment.

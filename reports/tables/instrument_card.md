# Instrument card

Instrument **`inst-20260928-be29890a`**, trained 2026-09-28T16:09:33+00:00, seed 42. Every audit records this id; Δ from two different instruments is not comparable.

## Reference corpus

- **Amazon Fine Food Reviews** (`amazon_fine_food/all`), licence CC0-1.0.
  J. McAuley and J. Leskovec. From Amateurs to Connoisseurs: Modeling the Evolution of User Expertise through Online Reviews. WWW, 2013.
- Sample: 50,000 reviews, 8,543 products, 43,503 reviewers, drawn by product with the configured seed. These products are excluded from every audit of this dataset.
- Injected: 4,348 reviews (8.0% of the training corpus): ring 1,741, shill 869, hired 869, template 869. Texts reused with rewording once the pool ran dry: 233.
- Split reviewer-disjoint 60/20/20; shared reviewers across splits: 0.

## Text branch

- Trained on Salminen et al. fake reviews corpus (CC-BY-4.0): 16,433 texts; held out 3,956.
  Licence verified at: OSF project tyue9 licence field (https://osf.io/tyue9/), checked 2026-09-19.
  J. Salminen, C. Kandpal, A. M. Kamel, S.-G. Jung and B. J. Jansen. Creating and detecting fake reviews of online products. Journal of Retailing and Consumer Services 64, 102771, 2022.
- Held-out human-vs-machine: ROC-AUC 0.9845, PR-AUC 0.9858, F1 0.9332.

## Sentiment

- Backend `linear`, trained on 29,964 real reviews; macro-F1 0.6871 on 10,108 held-out reviews. The trained model beats every baseline by +0.0643 macro-F1.
- Its own 29,964 training reviews are scored out of fold (5 reviewer-grouped folds), so rating-text mismatch means the same in training as in an audit: stars and text disagree on 4.86% of them, against 0.35% when scored in-sample.

## Features

- 36 of 39 features. Embeddings: `sentence-transformers/all-MiniLM-L6-v2`. Perplexity: `distilgpt2`.
- Skipped because the reference corpus lacks their input, so no plan can include them:
  - `beh_verified_purchase`: the corpus has no verified-purchase flag
  - `beh_category_breadth`: the corpus has no product categories
  - `tmp_hour`: timestamps are day-resolution, so there is no time of day to read

---

*Positives are campaigns injected into the reference corpus, so they are known by construction. Negatives are the corpus's own reviews, only *presumed* genuine: a weak label, since the corpus may hold manipulation nobody has found. These metrics measure recovery of injected manipulation, not detection of real fraud, and the system reports a statistical likelihood, never an accusation (§12.6).*

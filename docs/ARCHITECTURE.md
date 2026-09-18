# Architecture

How the pieces fit together, and why each boundary is where it is. The full
specification is [BUILD_SPEC.md](BUILD_SPEC.md); this is the map.

## Data flow

```
                          config/config.yaml  ──┐  seeds, paths, hyper-parameters
                          config/features.yaml ─┤  family toggles (drives the ablation)
                                                ▼
  data/raw/            src/data/loaders/      amazon · yelp · generic_csv
   or synthetic   ───▶  src/data/synthetic.py  ground-truth manipulation labels
                                │
                                ▼
                        src/data/normalise.py   HTML, NFKC, emoji, dedup, length filter
                                │
                                ▼
                        src/data/schema.py      the §5 contract — fails loudly
                                │
                                ▼
                  data/interim/reviews.parquet  partitioned by product_category
                                │
                                ▼
                        src/data/splits.py      REVIEWER-DISJOINT 60/20/20
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
        src/models/sentiment.py     src/features/*.py
          s = P(pos) − P(neg)         37 features, four families
                    │                       │
                    │                       ▼
                    │            src/models/credibility_tabular.py   p_tabular
                    │            src/models/credibility_text.py      p_text
                    │                       │
                    │                       ▼
                    │            src/models/fusion.py    LR on TWO inputs
                    │                                    + isotonic on the cal split
                    │                       │
                    │                       ▼
                    │                  w = 1 − P(manipulated)
                    └───────────┬───────────┘
                                ▼
                      src/aggregation/scores.py     S_naive, S_trust, Δ, E
                      src/aggregation/bootstrap.py  95% interval on Δ
                                │
                    ┌───────────┴───────────┐
                    ▼                       ▼
              src/api/  FastAPI       src/experiments/
                    │                 contamination · ablation · calibration
                    ▼
              frontend/  React dashboard
```

## Where each thing is fitted

This is the part that determines whether the evaluation means anything.

| Component | Fitted on | Why |
| --- | --- | --- |
| Sentiment classifier | train | ordinary supervised fitting |
| Feature imputation values | train | a parameter, so training data only |
| TF-IDF / SVD embedding fallback | train | a fitted vocabulary is a parameter |
| Tabular credibility branch | train | — |
| Text credibility branch | train | — |
| Fusion logistic regression | **out-of-fold** predictions on train, grouped by reviewer | in-sample branch scores would teach the fusion that both branches are far more confident than they are |
| Isotonic calibrator | **calibration split** | a calibrator fitted on training data flatters an overfit score — §13's "ECE high despite good AUC" |
| Every reported metric | **test split**, once | — |

Product- and graph-level *context* — arrival baselines, product degree,
near-duplicate neighbours — is computed over the whole corpus. That is not a
leak: it is a property of the datum that is equally available at inference time,
and it is unsupervised. Nothing label-derived crosses a split boundary. A
reviewer's aggregates never cross one either, because splits are
reviewer-disjoint.

## The three guards that actually run

1. **`tests/test_splits.py::test_no_reviewer_leakage`** — the intersection of
   reviewer sets across all three splits must be empty. `split_frame` also calls
   `assert_disjoint` on every split, so the pipeline aborts rather than
   producing an impressive number.
2. **`src/models/fusion.py::_assert_two_inputs`** — the fusion takes a matrix of
   shape `(n, 2)` and raises otherwise. If a text embedding is ever concatenated
   in, this fires immediately rather than surfacing later as "text branch
   dominates fusion".
3. **`src/features/assemble.py::_assert_clean`** — no NaN and no infinity
   reaches a feature matrix. Every imputed value is counted and reported in
   `reports/tables/feature_imputation.md`.

## Module boundaries

- **`src/data/`** owns the contract. Nothing downstream re-validates, because
  nothing downstream is allowed to see an invalid frame.
- **`src/features/`** owns `fit` / `transform`. Extractors know nothing about
  models, and models know nothing about how features were computed.
- **`src/models/`** owns probabilities. It never sees a product id or a date.
- **`src/aggregation/`** owns arithmetic on `(s, w)` pairs. It is pure NumPy
  with no I/O, which is why it is the easiest part of the system to test
  exhaustively and the part most worth testing exhaustively.
- **`src/api/`** owns presentation and pseudonymisation. No real reviewer
  identifier leaves this layer.

## Performance decisions worth knowing

| Problem | Naive cost | What we do |
| --- | --- | --- |
| Review similarity | O(n²) — 2.5 × 10⁹ pairs at 50k reviews | FAISS `IndexFlatIP` top-50 on normalised vectors; 6 s at 50k. IVF above 200k rows |
| Reviewer graph projection | dense: every pair sharing a popular product | restrict to reviewers whose degree could reach the threshold, then require substantial Jaccard overlap — 9.8M raw pairs collapse to a few hundred edges |
| distilgpt2 perplexity | ~30 min per corpus pass | length-bucketed batches; fused `cross_entropy` instead of an explicit `log_softmax` + `gather`, which otherwise allocates a second (batch × seq × 50257) float tensor and doubles both memory and runtime; cached to parquet by a **hash of the body text**, so identical reviews are scored once and a regenerated corpus reuses everything whose text did not change |
| Bootstrap | 1000 × n array | chunked so peak memory is flat whether the product has 12 reviews or 200,000 |
| Report computation | bootstrap on every page load | cached in SQLite by `product_id`, invalidated on ingestion |

## Deviations from the specification

| Spec | Here | Reason |
| --- | --- | --- |
| PostgreSQL | SQLite behind SQLAlchemy | §3 sanctions this; Postgres is a connection-string change |
| Tabular branch over behavioural + temporal + relational | also includes linguistic | they are numeric columns, not text, and excluding them would make the `− linguistic` ablation row vacuous. The "text branch" §7.3.3 warns about is the separate transformer over raw text |
| `Δ recovery MAE` | `MAE(E, true_rate)` | Δ is in sentiment units and a rate is a fraction; they cannot be differenced. E is the model's estimate of the manipulated share and shares the rate's scale |
| Ablation toggles `config/features.yaml` | passes `FeatureFamilies` objects | identical effect, and it does not leave the repo's config mutated if a run is interrupted |
| Group size via connected components | Louvain communities on a Jaccard-gated graph | connected components percolate: we measured a single "group" of 3,422 of 8,678 accounts, which tells a reader nothing |
| Cache perplexity by `review_id` (§7.2.1) | cache by a hash of the body text | perplexity is a pure function of the text. Keying by identity scores duplicate bodies twice and discards the whole cache whenever ids are reassigned — regenerating the corpus went from a 50-minute rescore to 64 seconds. Embeddings are still keyed by `review_id` as the spec says |
| Sentiment/text branches fine-tune `distilroberta-base` | default to TF-IDF + logistic regression, transformer available via config | the transformer path is implemented and selectable (`models.sentiment_backend: transformer`), but the linear model trains in seconds on CPU and already beats every mandated baseline. Both were measured; the default is the one that earns its cost |

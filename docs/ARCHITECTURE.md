# Architecture

How the pieces fit together, and why each boundary is where it is. The
specifications are [SPEC_v3.md](SPEC_v3.md) (current) and
[BUILD_SPEC.md](BUILD_SPEC.md) (v1, authoritative for features, models,
aggregation, experiments and guardrails). This is the map.

## The shape of the thing

```
config/config.yaml ──┐  seeds, paths, hyper-parameters
config/features.yaml ┤  family toggles (drives the ablation)
                     ▼
  src/datasets/catalogue.yaml     licence, citation, capabilities, slices
                     │
                     ▼
  src/datasets/adapters/*.py      one per source format
                     │            HuggingFace stream · Kaggle CSV · upload
                     ▼
  src/data/normalise.py           HTML, NFKC, emoji, length, duplicates
                     │
                     ▼
  src/data/schema.py              the contract: a field a corpus lacks stays null
                     │
                     ▼
  data/cache/{dataset}/{slice}.parquet + .meta.json (the load report)
                     │
   ┌─────────────────┴───────────────────┐
   ▼                                     ▼
src/instrument.py                  src/runs/executor.py
the models, trained once           one analysis, staged and persisted
   │                                     │
   │  sentiment  s = P(pos) − P(neg)     │ loading → extracting → scoring
   │  credibility w = 1 − P(manipulated) │ → aggregating → done
   │                                     ▼
   └────────────────────────────▶ data/runs/{run_id}/
                                    scored.parquet · features.parquet · report.json
                                         │
                       ┌─────────────────┼──────────────────┐
                       ▼                 ▼                  ▼
                 src/api (FastAPI)  src/experiments/   reports/tables
                       │                                reports/figures
                       ▼
                  frontend/ (React)
```

## Boundaries, and why

### Capabilities decide what runs

`DatasetCapabilities` is declared per corpus in `catalogue.yaml` and verified
against loaded rows by `datasets check`. `src/features/plan.py` turns those
flags into a **feature plan**: the features whose inputs are all present, and
for everything else a recorded reason.

This is the boundary the whole design rests on. Most public corpora have no
reviewer id; computing behavioural or relational features anyway would produce
columns of zeros that look exactly like measurements. So:

- an adapter never emits a field its declaration disowns, and never fills one;
- `schema.validate` refuses a partially-filled governed column in either
  direction;
- `FeatureExtractor._check_inputs` refuses to compute a feature whose input is
  absent, rather than imputing a whole column.

Imputation still exists, for a value missing on *some* rows: the training-split
median, counted per feature in the report. A field missing on the whole corpus
is a different thing and gets skipped.

### One instrument, many corpora

`src/instrument.py` trains everything once:

| Piece | Trained on | Why there |
| --- | --- | --- |
| Sentiment | the reference corpus's real reviews, rating-derived labels | §7.4 |
| Text branch | Salminen human-vs-machine corpus (CC BY 4.0) | §7.3.2 |
| Tabular branch | reference corpus + injected campaigns | §7.3.1 |
| Fusion | reviewer-grouped out-of-fold tabular scores + text scores | §7.3.3 |
| Calibrator | the calibration split, which no model trained on | §7.3.5 |

A corpus that supports fewer features gets a tabular branch and fusion trained
on exactly its plan, from **column subsets of the reference feature matrix**.
That costs seconds and is cached by plan id, so a reduced-capability corpus is
never scored by a model expecting features it does not have — and the ablation
study is the same mechanism with families switched off.

Products in the instrument's training sample are excluded from audits of that
same corpus (`Instrument.exclusions`), so no review is scored by a model that
trained on it.

### Runs are the unit of analysis

A run records dataset, slice, requested and actual sample size, seed, the
instrument that scored it and the exact feature plan. Δ from a 10k sample and Δ
from a full corpus are different claims, and the run record is what keeps them
distinguishable. Runs persist in SQLite plus a directory per run; anything left
unfinished by a stopped server is re-queued at startup.

Sampling is by **product**, not by review: manipulation is a property of a
product's review stream, and thinning every stream evenly would erase the
bursts and co-review structure the temporal and relational families look for.

### Comparability is code, not a caption

`src/runs/compare.py` is the only place that decides whether two Δ values may
be set beside each other. Same instrument and same active feature set, or the
comparison is marked incomparable, the reason is spelled out, and the interface
de-emphasises the columns. The cross-dataset audit uses the same function, and
additionally runs every corpus on a common text-only plan so there is always a
ranking that *is* legitimate.

## Where the numbers come from

| Number | Module | Note |
| --- | --- | --- |
| `s` | `models/sentiment.py` | `P(pos) − P(neg)`, weak labels from ratings |
| `w` | `models/fusion.py` | `1 − P(manipulated)`, isotonic-calibrated |
| Δ, E | `aggregation/scores.py` | degenerate cases return `None` with a reason |
| interval | `aggregation/bootstrap.py` | resamples reviews, never features |
| share of Δ | `runs/analysis.py` | per review, and they sum to Δ exactly |
| explanation | `explain/` | Tree SHAP over the tabular branch, in plain sentences |

## Cost

On a 12-core CPU, two steps dominate and both are cached by text, so a review
is paid for once ever:

| Step | Rate | 10k reviews |
| --- | --- | --- |
| Token surprisal (`distilgpt2`) | ~19/s | ~9 min |
| Embeddings (MiniLM) | ~40/s | ~4 min |
| Feature families | thousands/s | seconds |
| Credibility model, per plan | — | seconds |

A 10k audit is roughly fifteen minutes cold and under a minute warm. The
instrument build is about an hour, most of it those two caches being filled for
the reference corpus.

Both models are pinned by `config/config.yaml`, and both must stay pinned: the
credibility model is calibrated against the distributions they produce, so
changing a model or its sequence length means rebuilding the instrument rather
than mixing old and new numbers.

`features.use_perplexity: false` removes those two features from every plan,
and the plan records that they were skipped rather than imputing them.

## Directory map

| Path | Holds |
| --- | --- |
| `src/datasets/` | catalogue, adapters, slice cache, seeded sampling |
| `src/data/` | contract, normalisation, reviewer-disjoint splits, injection |
| `src/features/` | the four families, the plan, assembly, caches |
| `src/models/` | sentiment, both credibility branches, fusion, metrics |
| `src/runs/` | orchestration, persistence, analysis, comparison, export |
| `src/experiments/` | contamination, ablation, cross-dataset audit, annotation |
| `src/scraping/` | sandbox HTTP/parsing toolkit for the test harness only |
| `frontend/` | picker, results, comparison |
| `data/`, `models/`, `reports/` | generated; `reports/` is the thesis deliverable |

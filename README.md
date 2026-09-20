# TrustLens

**A corpus auditing instrument for public e-commerce review datasets.**

Pick a review corpus, run the analysis, and get back three things: how
trustworthy that corpus is, how far its headline sentiment is inflated, and
which reviews drove the correction.

```
S_naive  = Σ sᵢ / n                     what a star average reports
S_trust  = Σ (wᵢ · sᵢ) / Σ wᵢ           the same average, weighted by credibility
Δ        = S_naive − S_trust            the manipulation index
E        = Σ (1 − wᵢ) / n               the share the model declines to trust
```

This is not a dashboard that visualises review datasets. The output is a
per-corpus contamination estimate, and the point is **comparing that estimate
across the benchmark corpora the sentiment-analysis field trains on**. If a
widely used corpus carries meaningful contamination, every model trained on it
inherits the bias, and nobody currently reports those numbers.

---

## What makes a number here trustworthy

**Nothing is measured on data that is not there.** Most public review corpora
have no usable reviewer id, and without one the account-level and co-review
evidence — the two strongest families — cannot be computed at all. Every corpus
declares what it carries; every feature declares what it reads; anything
unsupported is skipped and reported, never filled with a zero. A corpus audited
on text alone says so, on the card, in the result and in the export.

**Δ is only comparable where it is the same measurement.** Two corpora scored
with different evidence, or by different models, are not ranked against each
other. The comparison view and the cross-dataset table enforce that in code,
not in a caption.

**Every corpus ships with a verified licence.** An entry whose licence cannot be
verified is withheld from the picker, whatever it contains. Licence and citation
travel with every report and every export.

**The labels are honest about being weak.** No public corpus carries verified
fraud labels. The credibility model learns from campaigns injected into a real
corpus — those positives are known by construction — against real reviews that
are only *presumed* genuine. Every table built on them says so.

---

# Setup

## Prerequisites

| | Version used here | Notes |
|---|---|---|
| Python | 3.12.4 | 3.11 or newer; `requires-python = ">=3.11"` |
| Node.js | 22.12.0 | only for the dashboard; 20 or newer |
| Disk | ~630 MB | 280 MB downloads, 140 MB slice cache, 173 MB features, 38 MB models |
| RAM | 8 GB | comfortable for the instrument build; audits need far less |

No GPU is required. Everything in this README was run on CPU.

## 1. Install

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

`requirements.txt` is the full stack. If you would rather install from the
package metadata, `pip install -e ".[full,dev]"` gives the same set — a test
asserts the two lists agree, so they cannot drift apart.

Everything below the core is optional and degrades to a documented fallback
rather than crashing: without `lightgbm` the tabular branch uses scikit-learn's
`HistGradientBoostingClassifier`, without `faiss-cpu` it uses `NearestNeighbors`,
without `spacy` the POS features fall back to heuristics, and so on. Check what
is actually active with:

```bash
python -m src.cli doctor
```

```
TrustLens environment

  seed             42
  feature families linguistic, behavioural, temporal, relational
  sentiment        linear
  perplexity       on
  instrument       inst-20260920-3f9407e3 (reference amazon_fine_food)
  catalogue        4 in the picker, 1 withheld

Optional dependencies

  lightgbm               ok
  faiss-cpu              ok
  ...
```

A line reading `missing -> <fallback>` means the results will differ from the
ones in `reports/`. Install the wheel before reproducing anything.

## 2. Configuration

`config/config.yaml` is the single source of truth, loaded into a Pydantic
model by `src/config.py`. Nothing is hardcoded and no environment file is
required. The settings you are most likely to touch:

| Key | Default | What it does |
|---|---|---|
| `seed` | `42` | every random operation reads this; results reproduce exactly |
| `instrument.reference_dataset` | `amazon_fine_food` | the corpus the models train on |
| `instrument.reference_sample` | `50000` | reviews drawn for that training corpus |
| `models.sentiment_backend` | `linear` | `transformer` fine-tunes `distilroberta-base` instead (slow on CPU) |
| `models.credibility_text_backend` | `linear` | same choice for the credibility text branch |
| `features.use_perplexity` | `true` | the single most expensive feature; off makes runs ~5× faster |
| `aggregation.bootstrap_iterations` | `1000` | resamples behind every confidence interval |
| `api.db_url` | `""` | empty means SQLite inside `paths.runs`; set a Postgres URL to move it |
| `paths.*` | `data/…` | relative paths resolve against the repo root, never the cwd |

Two environment variables are read, both optional:

- `KAGGLE_USERNAME` / `KAGGLE_KEY` — or `~/.kaggle/kaggle.json`. Without them
  Kaggle corpora are fetched anonymously, which works for the public datasets in
  the catalogue. If that fails you get the exact download URL and the path to
  save the archive at, never a silent failure.
- `TRUSTLENS_DB_URL` — overrides the run store location.

## 3. Data

Nothing is committed. Corpora download on first use into `data/raw/`, and each
materialised slice is cached as parquet under `data/cache/{dataset}/{slice}.parquet`,
so a second run of the same slice never re-downloads.

```bash
python -m src.cli datasets list              # the catalogue and what each corpus supports
python -m src.cli datasets check womens_clothing
```

`datasets check` reloads a corpus and fails if the data disagrees with the
capabilities it declares:

```
womens_clothing/all: 23,486 read, 22,620 kept, 1,172 products, 0 reviewers
  dropped        14  no department recorded
  dropped       852  body shorter than min_body_tokens
  capabilities: declaration matches the data
```

## 4. The instrument

One instrument — sentiment model, credibility text branch, tabular branch,
fusion and calibrator — is trained **once** and scores every corpus. That is
what makes Δ comparable across corpora at all.

```bash
python -m src.cli instrument build      # ~85 minutes on 12 logical cores, no GPU
python -m src.cli instrument show       # the provenance card
```

**Check whether you need to do this at all.** If `doctor` already names an
instrument, one is built and you should not rebuild it: a new instrument gets a
new id, and Δ from two different instruments is not comparable, so every stored
run becomes incomparable with every new one.

Most of those 85 minutes is `distilgpt2` scoring token surprisal over 54,348
reviews. Set `features.use_perplexity: false` for a much faster, slightly weaker
instrument.

---

# Running it

## The dashboard

Two terminals:

```bash
python -m src.cli serve                    # API on http://127.0.0.1:8000
cd frontend && npm install && npm run dev  # dashboard on http://localhost:5173
```

Open <http://localhost:5173>. The dev server proxies `/api` to the backend, so
the browser makes no cross-origin request and there is no CORS setup. API docs
are at <http://127.0.0.1:8000/docs>.

`make serve` and `make frontend` are the same two commands.

## A worked example, end to end

Audit 2,000 reviews of Amazon Fine Food, read the verdict, explain the least
credible review, then compare the run against another corpus.

**1. Run the audit.** It prints a run id and the verdict:

```bash
python -m src.cli audit amazon_fine_food --sample 2000
```

```
run run-20260920-142652-bb11f8

Amazon Fine Food Reviews / All products   n = 2,000 (sample of 2,000, seed 42)
────────────────────────────────────────────────────────────────
  S_naive                +0.5683
  S_trust                +0.5735
  Δ  manipulation index  -0.0051   95% CI [-0.0084, -0.0024]
  E  exposure            0.0235
  tier                   high: Account-level, graph and timeline evidence are all available.
  linguistic   active       12 active
  behavioural  partial      9 active
  temporal     partial      6 active
  relational   active       7 active

  Skipped, not zero-filled:
    beh_verified_purchase        the corpus has no verified-purchase flag
    beh_category_breadth         the corpus has no product categories
    tmp_hour                     timestamps are day-resolution, so there is no time of day to read

  licence CC0-1.0   instrument inst-20260920-3f9407e3
```

Δ is negative here: on this sample the reviews the model distrusts are slightly
*more negative* than average, so the visible score understates rather than
inflates. The skipped list is the point of the capability system — those three
features are absent, not zero.

That run took 20 seconds with the corpus cached. A cold cache adds the
download plus roughly a minute per 1,000 reviews of token-surprisal scoring.

**2. Re-read it later** without recomputing — every run is persisted:

```bash
python -m src.cli runs list
python -m src.cli runs show run-20260920-142652-bb11f8
python -m src.cli analyze --run run-20260920-142652-bb11f8
```

**3. Ask why one review was distrusted.** Take a `review_id` from the Reviews
table in the dashboard, or from `data/runs/<run-id>/scored.parquet`:

```bash
python -m src.cli explain --run run-20260920-142652-bb11f8 --review-id ff_13622
```

```
Review ff_13622   credibility w = 0.042
──────────────────────────────────────────────────────────
  • Star rating and the sentiment of the text disagree (gap of 0.73)
  • Review has attracted no helpful votes since posting
  • Product's ratings split into two separate clusters rather than one
  • Writing rhythm varies the way human prose does

  Top contributions
    rel_max_cosine                 +4.1175  ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇
    ling_rating_text_mismatch      +3.5913  ▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇
    rel_product_degree             +1.6421  ▇▇▇▇▇▇▇▇▇▇
    ling_readability               +0.9123  ▇▇▇▇▇
```

Every down-weighting arrives with its reason attached. The wording describes
what was observed; it never accuses anyone.

**4. Compare two runs.** Comparability is enforced, not captioned:

```bash
python -m src.cli compare run-20260920-123102-093276 run-20260920-123651-9eef98
```

```
Amazon Fine Food Reviews             n= 10,000  Δ -0.0031  E 0.0203  tier high
Women's E-Commerce Clothing Reviews  n= 10,000  Δ -0.0115  E 0.0622  tier low   ≠ not comparable

These runs were measured with different evidence. Their Δ values are shown, but
must not be ranked against each other.
  - Women's E-Commerce Clothing Reviews is not comparable with the reference
    Amazon Fine Food Reviews: Different evidence: behavioural partial →
    unavailable; relational active → partial (18 features absent, 0 extra).
```

Two corpora that *do* share a feature plan compare cleanly instead:

```bash
python -m src.cli compare run-20260920-123651-9eef98 run-20260920-124629-cdb9df
# All selected runs share one instrument and one feature plan; their Δ values
# measure the same thing and can be ranked.
```

## Reproducing the experiments

```bash
python -m src.cli contamination    # §8.1 inject at known rates, check Δ recovers them (~16 min)
python -m src.cli ablation         # §8.2 retrain with each family removed (~6 min)
python -m src.cli cross-dataset    # the headline: audit every corpus twice (~18 min)
python -m src.cli annotation-sample
python -m src.cli results          # rebuild reports/RESULTS.md from whatever has been run
```

`python -m src.cli reproduce` runs all of it in order, including the instrument
build — several hours. The timings above assume an instrument already exists and
the slice caches are warm.

## Tests

```bash
make test        # 421 tests, offline, under a minute
make cov         # coverage on src/features and src/aggregation (90.3%, floor is 70%)
make lint        # pyflakes over src, tests, scripts
make test-live   # only the tests that hit the network
```

Tests run offline by default: anything touching the network sits behind
`@pytest.mark.live` and is deselected by `pyproject.toml`. Any test that writes
gets its paths through a fixture that redirects them into a temporary directory
and asserts the run store landed there, so the suite cannot write to `data/`.

Do not run the suite while an audit or experiment is in progress. They no longer
corrupt each other, but they compete for every core and roughly double each
other's runtime.

## The catalogue

| Corpus | Licence | Reviewer ids | Dates | What it can support |
| --- | --- | :---: | :---: | --- |
| Amazon Fine Food Reviews | CC0 | yes | day | everything the reference corpus supports |
| Datafiniti Amazon device reviews | CC BY-NC-SA 4.0 | no | day | text, product timelines |
| Women's E-Commerce Clothing Reviews | CC0 | no | no | text, per-product rating shape |
| Flipkart Product Reviews | ODbL / DbCL | no | no | text, per-product rating shape |
| Amazon Reviews 2023 | **unverified** | yes | second | withheld from the picker |

Amazon Reviews 2023 is the one corpus here with full capability, and it
publishes no data licence: the HuggingFace card states none, and the MIT licence
on the authors' repository covers their processing scripts. Until the authors
state terms it stays withheld. `src/datasets/catalogue.yaml` records where every
other licence was read from.

To audit your own data instead, upload a CSV through the dashboard's picker. You
supply the licence and where it came from; the capability system infers the rest
from the columns.

## How it works

```
catalogue.yaml ─▶ adapter ─▶ normalise ─▶ cache (parquet)
                     │
              capabilities ──▶ feature plan ──▶ only what the corpus supports
                                      │
run ─▶ sample (seeded, by product) ───┴─▶ instrument ─▶ s and w per review
                                                          │
                                              Δ, E, bootstrap interval,
                                              density strip, drivers,
                                              network, timeline
```

- **Sentiment** (`s`): trained on the reference corpus's real reviews, with
  rating-derived weak labels, and beaten against VADER, TextBlob and an
  off-the-shelf transformer on the same held-out rows.
- **Credibility** (`w`): a tabular branch over the features its reference corpus
  can support — 34 of the 37 defined, in four families — and a text branch
  trained on real human-versus-machine labels, meeting at the score level and
  calibrated with isotonic regression on a split no model trained on.
- Products in the instrument's training sample are excluded from audits of that
  corpus, so no review is scored by a model that saw it.

Full detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Specifications:
[docs/SPEC_v3.md](docs/SPEC_v3.md) (current) and
[docs/BUILD_SPEC.md](docs/BUILD_SPEC.md) (v1, still authoritative for features,
models, aggregation and experiments).

## Commands

| Command | What it does |
| --- | --- |
| `doctor` | config, optional wheels, instrument, catalogue |
| `datasets list` / `check <id>` | the catalogue; verify a corpus against its declaration |
| `instrument build` / `show` | train the models; print the instrument card |
| `audit <id> --sample N` | run an analysis, exactly as the Analyse button does |
| `runs list` / `runs show <id>` | stored runs and their verdicts |
| `analyze --run <id> [--product-id P]` | S_naive, S_trust, Δ, E with a bootstrap interval |
| `explain --run <id> --review-id R` | SHAP breakdown and plain-English reasons |
| `compare <run> <run> …` | Δ side by side, refusing to rank incomparable runs |
| `contamination`, `ablation`, `cross-dataset` | the three evaluation tracks |
| `annotation-sample` | the stratified sheet and guideline for manual annotation |
| `results` / `reproduce` | rebuild `reports/`; or regenerate everything in order |

Every command takes `--help`.

## Not built yet

Honest gaps against the specifications, so nobody goes looking for them:

- **YelpZip / YelpChi track (SPEC_v3 §7 V8).** Not implemented. The corpus is
  not a public download — it is distributed on request by the authors — so there
  is no adapter, no catalogue entry and no metrics table. The schema already
  carries `label_weak` and adapters already declare `has_weak_labels`, so the
  plumbing is in place. Until it lands, **every positive the credibility model
  has seen was injected by this project**; there is no external label set behind
  any number in `reports/`.
- **Four corpora in the picker, not the five or six §3 asks for.** Amazon
  Reviews 2023 is built and gated out on licence grounds, which is the guardrail
  working, but it does mean the audit covers no full-capability corpus other
  than the instrument's own reference.
- **`hf_generic.py`.** SPEC_v3 §2 lists a generic HuggingFace adapter beside the
  Amazon-specific one. Only `hf_amazon_2023.py`, `kaggle_csv.py` and
  `user_upload.py` exist; a second HuggingFace corpus would need one.
- **Transformer backends are off by default.** BUILD_SPEC §7.3.2 and §7.4
  specify a fine-tuned `distilroberta-base` for both the sentiment model and the
  credibility text branch. The code supports it (`models.sentiment_backend:
  transformer`), but the shipped instrument uses the linear TF-IDF backend,
  which trains in seconds on CPU rather than hours. That linear model still
  beats VADER, TextBlob and an off-the-shelf transformer on the same held-out
  split, and `sentiment_comparison.md` labels it `TrustLens (linear)`, so the
  claim holds for what was actually run — but the architecture section of the
  thesis should describe what was run, not what was specified.
- **Aspect extraction (BUILD_SPEC §7.4, optional).** Not implemented.
- **Manual annotation (BUILD_SPEC §8.3).** `annotation-sample` writes the
  stratified sheet and the guideline, and `agreement()` computes Cohen's kappa,
  but no reviews have been annotated, so there are no agreement numbers.
- **Postgres.** Supported as a connection-string change and covered by a test,
  but only ever run against SQLite.

## Results

<!-- RESULTS:START -->

Every number below is read from `reports/tables/`. Regenerate with `python -m src.cli reproduce`.

### The instrument

`inst-20260920-3f9407e3`, trained 2026-09-20, seed 42.

- **Reference corpus:** Amazon Fine Food Reviews (CC0-1.0), 50,000 reviews over 8,543 products, plus 4,348 injected reviews (8.0%) whose labels are known by construction.
- **Text branch:** Salminen et al. fake reviews corpus (CC-BY-4.0), held-out ROC-AUC 0.9845 on human-versus-machine.
- **Features:** 34 of 37. Skipped, because the reference corpus cannot support them: `beh_verified_purchase`, `beh_category_breadth`, `tmp_hour`.

Full provenance: `reports/tables/instrument_card.md`.

### Sentiment against the mandatory baselines

| System | Accuracy | Macro-F1 | F1 neutral |
| --- | ---: | ---: | ---: |
| **TrustLens (linear)** | 0.8640 | **0.6691** | 0.3511 |
| twitter-roberta (off-the-shelf) | 0.8742 | **0.5808** | 0.0688 |
| VADER | 0.8275 | **0.4960** | 0.0485 |
| TextBlob | 0.7887 | **0.4797** | 0.1244 |

The trained model beats every baseline by +0.0883 macro-F1.

- Scored on a seeded 4,000-review subsample of the test split: the off-the-shelf transformer takes minutes per thousand reviews on CPU. Every system saw the same rows.

### Credibility model

| Model | ROC-AUC | PR-AUC | F1 | ECE |
| --- | ---: | ---: | ---: | ---: |
| Tabular branch only | 0.9883 | 0.9353 | 0.8382 | 0.0181 |
| Text branch only | 0.7740 | 0.5392 | 0.5407 | 0.0455 |
| Fused, uncalibrated | 0.9846 | 0.9363 | 0.8715 | 0.0084 |
| **Fused + isotonic** | **0.9844** | **0.9286** | **0.8820** | **0.0037** |

Positive (injected) rate on the test split: 8.23%, so PR-AUC is the number to read. Weights span [0.000, 1.000], mean 0.916.

Reliability diagram: `reports/figures/calibration.png`. Detail: `reports/tables/credibility_report.md`.

### Controlled contamination: the central experiment

**Positive injection (promotional inflation)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0029** ± 0.0032 | +0.4859 | +0.4888 | 0.0182 |
| 5% | **+0.0105** ± 0.0138 | +0.5017 | +0.4913 | 0.0629 |
| 10% | **+0.0231** ± 0.0256 | +0.5161 | +0.4930 | 0.1075 |
| 20% | **+0.0481** ± 0.0495 | +0.5444 | +0.4962 | 0.2005 |

Monotonic: **True** · r = **+0.9999** · Δ at 0% injection -0.0029 (the hosts' own baseline) · recovery MAE 0.0084

**Negative injection (review bombing)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0029** ± 0.0032 | +0.4859 | +0.4888 | 0.0182 |
| 5% | **-0.0099** ± 0.0218 | +0.4747 | +0.4846 | 0.0645 |
| 10% | **-0.0184** ± 0.0326 | +0.4652 | +0.4835 | 0.1117 |
| 20% | **-0.0354** ± 0.0666 | +0.4450 | +0.4804 | 0.2072 |

Monotonic: **True** · r = **-0.9993** · Δ at 0% injection -0.0029 (the hosts' own baseline) · recovery MAE 0.0053

**GATE PASSED: negative: monotonic=True, r=-0.9993, Δ span -0.0324; positive: monotonic=True, r=+0.9999, Δ span +0.0510**

Figure: `reports/figures/contamination_curve.png`.

### Ablation

| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 34 | 0.9844 | 0.9286 | 0.8820 | 0.0037 | +0.0474 | 0.0064 |
| − linguistic | 22 | 0.9859 | 0.9316 | 0.8956 | 0.0031 | +0.0473 | 0.0075 |
| − behavioural | 25 | 0.9814 | 0.9134 | 0.8690 | 0.0037 | +0.0474 | 0.0074 |
| − temporal | 28 | 0.9808 | 0.9081 | 0.8603 | 0.0023 | +0.0475 | 0.0075 |
| − relational | 27 | 0.9687 | 0.8630 | 0.8214 | 0.0045 | +0.0440 | 0.0149 |
| Text only | 0 | 0.7721 | 0.5183 | 0.5452 | 0.0061 | +0.0455 | 0.0182 |
| Hard filter instead of soft weighting | 34 | 0.9844 | 0.9286 | 0.8820 | 0.0037 | +0.0485 | 0.0052 |

Detail: `reports/tables/ablation_results.md`. Figure: `reports/figures/ablation.png`.

### Cross-dataset audit: the headline

Ranked on the common plan, the evidence every corpus supports. These Δ values are comparable; the own-capability column is not comparable across rows.

| Corpus | n | Δ (common plan) | Δ (own capability) | Tier | Features |
| --- | ---: | ---: | ---: | --- | ---: |
| Datafiniti Amazon Device Reviews | 10,000 | **+0.0043** | +0.0106 | moderate | 20 |
| Flipkart Product Reviews | 10,000 | **+0.0040** | -0.0189 | low | 16 |
| Amazon Fine Food Reviews | 10,000 | **-0.0071** | -0.0031 | high | 34 |
| Women's E-Commerce Clothing Reviews | 10,000 | **-0.0125** | -0.0115 | low | 16 |

Comparability warnings on the own-capability column:

- Datafiniti Amazon Device Reviews (run-20260920-123257-254674) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: relational active → partial (14 features absent, 0 extra).
- Women's E-Commerce Clothing Reviews (run-20260920-123651-9eef98) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).
- Flipkart Product Reviews (run-20260920-124629-cdb9df) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).

Detail: `reports/tables/cross_dataset_audit.md`. Figure: `reports/figures/delta_by_dataset.png`.

### What these numbers are not

- The credibility metrics measure recovery of **injected** manipulation. The positives are known because this project created them; the negatives are real reviews only *presumed* genuine. They are not a measurement of real fraud detection.
- Δ on a sample is a claim about that sample. Every run records its dataset, slice, sample size and seed for that reason.
- A corpus's E is measured by an instrument trained on one reference corpus, so domain shift raises it as surely as manipulation does. The cross-dataset ranking is a flag for investigation, not a measured fraud rate.
- Δ is comparable only between runs from the same instrument under the same feature plan. The comparison view and the audit table refuse to rank runs that are not.
- The system reports a statistical likelihood, never a finding of fraud, and reviewer identifiers are pseudonymised throughout.
<!-- RESULTS:END -->

## Scope

Live scraping is out of scope. Public datasets and user uploads only.
`src/scraping/` is a small HTTP and parsing toolkit used solely by the
sandbox-based test harness in `tests/test_scraper_*.py`; no part of the analysis
pipeline imports it, and a test asserts that.

TrustLens reports a statistical likelihood, never a finding of fraud. Reviewer
identifiers are pseudonymised in every output.

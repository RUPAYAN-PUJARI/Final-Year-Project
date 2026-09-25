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

**The injection must not be separable by an artefact of its own making.** An
injected review is only useful as a positive if it differs from a real one the
way manipulation does, not the way the generator does. The machine-written pool
is shorter than most review corpora, and drawing from it uniformly made "very
short" almost a synonym for "injected" — 87.5% of the shortest reference
reviews — so the model learned length instead of manipulation and then flagged
genuinely terse human reviews. Injected text is now drawn to match the host
corpus's own length distribution, which leaves a length-only detector at
PR-AUC 0.104 against a 0.080 base rate: no usable signal.

**A weight never claims certainty.** Isotonic calibration reports the observed
frequency of each bucket, so a pure terminal bucket lands on exactly 1.0 and
the interface shows a review as certainly manipulated. Observing k positives
out of k supports at most k/(k+1), and that is the bound now applied.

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

Four screens, along the top: **Datasets** to pick a corpus and start a run,
**Runs** for the history, **Compare** to put completed runs side by side, and
**Scrape** to pull reviews off a live site — either by searching the
configured storefronts for a product by name, or by reading a listing page.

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

To audit your own data instead, upload a CSV through the dashboard's picker. Say
whether it is **your own** — generated, synthetic, or data you hold — or
**someone else's**. Your own needs no licence: there are no third-party terms to
verify, and the declaration itself is recorded as the provenance. Third-party
data still needs a named licence and where you read it, or it is withheld from
the picker exactly like a public corpus without one. The capability system
infers the rest from the columns.

**Only two columns are required**: the review text (`body`, `text`,
`review_text`, `content`, …) and a 1–5 rating (`rating`, `stars`, `score`, …).
Everything else is optional and buys evidence: `reviewer_id` unlocks the
account-level and co-review families, `timestamp` the temporal one,
`product_id` the network view. Names are matched case-insensitively, through
spaces and hyphens, and through a nested prefix — `reviews.text` and
`reviews.rating` resolve on their own, as exports of product rows with reviews
beneath them usually write them.

A column counts as present only if it parses on **99% of rows**; below that it
is ignored and the dataset card says so, rather than computing a family on a
mostly-empty column. If a column still is not found, the upload form takes an
explicit mapping such as `body=reviews.text, rating=reviews.rating`.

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
| `find <product>` | search the storefronts for a product and pull its reviews (optional) |
| `scrape <url> --name N` | scrape a review listing into a stored corpus (optional) |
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

`inst-20260922-484ca370`, trained 2026-09-22, seed 42.

- **Reference corpus:** Amazon Fine Food Reviews (CC0-1.0), 50,000 reviews over 8,543 products, plus 4,348 injected reviews (8.0%) whose labels are known by construction.
- **Text branch:** Salminen et al. fake reviews corpus (CC-BY-4.0), held-out ROC-AUC 0.9845 on human-versus-machine.
- **Features:** 34 of 37. Skipped, because the reference corpus cannot support them: `beh_verified_purchase`, `beh_category_breadth`, `tmp_hour`.

Full provenance: `reports/tables/instrument_card.md`.

### Sentiment against the mandatory baselines

| System | Accuracy | Macro-F1 | F1 neutral |
| --- | ---: | ---: | ---: |
| **TrustLens (linear)** | 0.8570 | **0.6551** | 0.3344 |
| twitter-roberta (off-the-shelf) | 0.8715 | **0.5908** | 0.1156 |
| VADER | 0.8245 | **0.4774** | 0.0361 |
| TextBlob | 0.7775 | **0.4540** | 0.1254 |

The trained model beats every baseline by +0.0643 macro-F1.

- Scored on a seeded 2,000-review subsample of the test split: the off-the-shelf transformer takes minutes per thousand reviews on CPU. Every system saw the same rows.

### Credibility model

| Model | ROC-AUC | PR-AUC | F1 | ECE |
| --- | ---: | ---: | ---: | ---: |
| Tabular branch only | 0.9872 | 0.9402 | 0.8535 | 0.0179 |
| Text branch only | 0.8060 | 0.6285 | 0.6316 | 0.0430 |
| Fused, uncalibrated | 0.9848 | 0.9441 | 0.8778 | 0.0082 |
| **Fused + isotonic** | **0.9841** | **0.9352** | **0.8972** | **0.0026** |

Positive (injected) rate on the test split: 8.62%, so PR-AUC is the number to read. Weights span [0.002, 0.999], mean 0.914.

Reliability diagram: `reports/figures/calibration.png`. Detail: `reports/tables/credibility_report.md`.

### Controlled contamination: the central experiment

**Positive injection (promotional inflation)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0052** ± 0.0064 | +0.4859 | +0.4911 | 0.0209 |
| 5% | **+0.0111** ± 0.0164 | +0.5028 | +0.4917 | 0.0680 |
| 10% | **+0.0245** ± 0.0267 | +0.5173 | +0.4928 | 0.1130 |
| 20% | **+0.0546** ± 0.0482 | +0.5482 | +0.4936 | 0.2083 |

Monotonic: **True** · r = **+0.9996** · Δ at 0% injection -0.0052 (the hosts' own baseline) · recovery MAE 0.0059

**Negative injection (review bombing)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **-0.0052** ± 0.0064 | +0.4859 | +0.4911 | 0.0209 |
| 5% | **-0.0224** ± 0.0184 | +0.4661 | +0.4885 | 0.0681 |
| 10% | **-0.0397** ± 0.0305 | +0.4470 | +0.4867 | 0.1151 |
| 20% | **-0.0811** ± 0.0564 | +0.4041 | +0.4852 | 0.2121 |

Monotonic: **True** · r = **-0.9987** · Δ at 0% injection -0.0052 (the hosts' own baseline) · recovery MAE 0.0044

**GATE PASSED: negative: monotonic=True, r=-0.9987, Δ span -0.0759; positive: monotonic=True, r=+0.9996, Δ span +0.0598**

Figure: `reports/figures/contamination_curve.png`.

### Ablation

| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 34 | 0.9841 | 0.9352 | 0.8972 | 0.0026 | +0.0696 | 0.0032 |
| − linguistic | 22 | 0.9865 | 0.9484 | 0.9148 | 0.0020 | +0.0666 | 0.0058 |
| − behavioural | 25 | 0.9787 | 0.9192 | 0.8880 | 0.0035 | +0.0691 | 0.0036 |
| − temporal | 28 | 0.9844 | 0.9284 | 0.8810 | 0.0034 | +0.0689 | 0.0018 |
| − relational | 27 | 0.9655 | 0.8635 | 0.8221 | 0.0025 | +0.0653 | 0.0090 |
| Text only | 0 | 0.8057 | 0.5987 | 0.6388 | 0.0083 | +0.0673 | 0.0090 |
| Hard filter instead of soft weighting | 34 | 0.9841 | 0.9352 | 0.8972 | 0.0026 | +0.0698 | 0.0017 |

Detail: `reports/tables/ablation_results.md`. Figure: `reports/figures/ablation.png`.

### Cross-dataset audit: the headline

Ranked on the common plan, the evidence every corpus supports. These Δ values are comparable; the own-capability column is not comparable across rows.

| Corpus | n | Δ (common plan) | Δ (own capability) | Tier | Features |
| --- | ---: | ---: | ---: | --- | ---: |
| Datafiniti Amazon Device Reviews | 10,000 | **-0.0046** | +0.0092 | moderate | 20 |
| Amazon Fine Food Reviews | 10,000 | **-0.0072** | -0.0032 | high | 34 |
| Flipkart Product Reviews | 10,000 | **-0.0103** | -0.0135 | low | 16 |
| Women's E-Commerce Clothing Reviews | 10,000 | **-0.0150** | -0.0183 | low | 16 |

Comparability warnings on the own-capability column:

- Datafiniti Amazon Device Reviews (run-20260922-160028-83623a) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: relational active → partial (14 features absent, 0 extra).
- Women's E-Commerce Clothing Reviews (run-20260922-160115-5e09e6) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).
- Flipkart Product Reviews (run-20260922-160231-697374) is not comparable with the reference Amazon Fine Food Reviews: Different evidence: behavioural partial → unavailable; relational active → partial (18 features absent, 0 extra).

Detail: `reports/tables/cross_dataset_audit.md`. Figure: `reports/figures/delta_by_dataset.png`.

### What these numbers are not

- The credibility metrics measure recovery of **injected** manipulation. The positives are known because this project created them; the negatives are real reviews only *presumed* genuine. They are not a measurement of real fraud detection.
- Δ on a sample is a claim about that sample. Every run records its dataset, slice, sample size and seed for that reason.
- A corpus's E is measured by an instrument trained on one reference corpus, so domain shift raises it as surely as manipulation does. The cross-dataset ranking is a flag for investigation, not a measured fraud rate.
- Δ is comparable only between runs from the same instrument under the same feature plan. The comparison view and the audit table refuse to rank runs that are not.
- The system reports a statistical likelihood, never a finding of fraud, and reviewer identifiers are pseudonymised throughout.
<!-- RESULTS:END -->

## Fetching reviews from a live site (optional)

Two ways in, both on the **Scrape** screen and both producing an ordinary
stored corpus that the picker, a run and the audit treat exactly like an
uploaded file.

### Find a product by name

Type a product name. Every storefront in `scraping.storefronts` is searched,
the matches come back with their review counts, and the ones you pick are
pulled into a single corpus ready to audit. Pick the same product on two
storefronts and you get one corpus with both — each row keeps the site it came
from in `source`, and review and reviewer ids are namespaced by site, so
combining them cannot invent a reviewer who posted in two places.

Three synthetic storefronts ship configured. Unlike most public datasets they
carry **a reviewer id and a timestamp on every row**, so all four signal
families are computable and the result earns the `high` confidence tier —
SPEC_v3 §2.1 notes those are the two fields public corpora most often lack.

```bash
python -m src.cli find "powerbank"              # list what matches
python -m src.cli find "powerbank" --take 1     # fetch the first match
python -m src.cli find "powerbank" --all        # fetch every match as one corpus
python -m src.cli audit upload_powerbank_<id> --sample all
```

A storefront catalogue is read once and cached under
`data/cache/storefronts/`, so the first search of a session pays for waking the
sites up and the rest are instant. `--refresh` re-reads them. A site that is
down is reported as unreachable against that site rather than silently
dropped — a dead host and a product nobody stocks are different facts.

### Read a listing page

For any other site: give it the listing URL, a name, and the terms you hold the
text under. It walks the pagination, reads reviews from schema.org JSON-LD,
microdata or the DOM, and stores what it finds.

The same thing from the command line:

```bash
python -m src.cli scrape https://example.com/product/reviews \
  --name "Example reviews" \
  --licence "site terms permit research use" \
  --licence-source "their /terms page, read today"
python -m src.cli audit upload_example_reviews_<id>
```

With no URL it reads `scraping.targets` in `config/config.yaml`, which ships
with a **placeholder** URL — replace it with the listing you want and the
command will run. It refuses to scrape the placeholder rather than failing
obscurely.

The scrape walks a paginated listing, reads reviews from schema.org JSON-LD,
microdata or the DOM, maps them onto the review contract, and registers the
result as a stored corpus. Everything after that reads the stored copy, so a
site changing its markup or blocking the scraper cannot break an audit that has
already run — which is what BUILD_SPEC §12.4 requires of an optional scraper.

Fields the markup does not carry stay absent: review markup rarely includes a
date, so a scraped corpus usually has no temporal family, and the result says
so. Where an author is named the account-level evidence becomes available.

robots.txt is honoured before every page and the site's own crawl delay is
respected. There is no flag to disable that — a site that says no is a site to
leave alone, and a dataset or an upload will serve instead.

## Scope

The analysis pipeline never scrapes. `src/scraping/` is optional ingestion and
a sandbox-based test harness (`tests/test_scraper_*.py`). No pipeline module
imports it, and the places that offer a fetch — the `find` and `scrape`
commands, and the `/api/v1/scrape` routes — import it from inside the command
and the handler, so neither the CLI nor the API loads the HTTP stack unless
somebody actually fetches something.
`tests/test_scraper_isolation.py` asserts that by AST and against a live
interpreter.

TrustLens reports a statistical likelihood, never a finding of fraud. Reviewer
identifiers are pseudonymised in every output.

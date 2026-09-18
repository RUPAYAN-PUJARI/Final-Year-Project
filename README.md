# TrustLens

**Trust-weighted sentiment analysis of e-commerce product reviews.**

Aggregate star ratings are treated as a proxy for product quality. A meaningful
fraction of the reviews behind them are fabricated, incentivised, or
LLM-generated. Standard sentiment analysis weights every review equally and
therefore faithfully reproduces whatever bias was injected into the corpus — the
output is fluent and confidently wrong.

TrustLens treats credibility as a **continuous weight that propagates into
sentiment aggregation**, and measures how far the reported sentiment moves as a
result.

```
S_naive = Σ sᵢ / n                     what a conventional average reports
S_trust = Σ (wᵢ · sᵢ) / Σ wᵢ           weighted by credibility
Δ       = S_naive − S_trust            the manipulation index
E       = Σ (1 − wᵢ) / n               manipulation exposure
```

`Δ` is the deliverable. It says, in sentiment units: *this is how far the
visible score sits from what the credible reviews actually say.*

Full specification: [`docs/BUILD_SPEC.md`](docs/BUILD_SPEC.md) ·
Design notes: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)

---

## Quick start

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm    # optional; there is a fallback

python -m src.cli doctor                   # what is installed, and what falls back
python -m src.cli pipeline                 # ingest → split → sentiment → features → credibility → score
python -m src.cli analyze --product-id P0007
```

Then the interface:

```bash
python -m src.cli serve                    # API on http://127.0.0.1:8000  (docs at /docs)
cd frontend && npm install && npm run dev  # dashboard on http://localhost:5173
```

The product list opens sorted by Δ, so the distorted listings are already at the
top. On the shipped corpus these three are worth looking at first:

| Product | Why |
| --- | --- |
| `P0537` | The largest Δ (+0.49). Its density strip has a textbook second mass on the left, and exposure is 0.65 |
| `P0119` | Δ +0.14, and the **Network** view shows a complete 15-account co-review ring — the clearest picture of coordination in the corpus |
| `P0007` | A clean control. Δ ≈ +0.0005: the strip is one dense block on the right, and the method correctly finds nothing |

`pipeline` takes roughly 40 minutes on a laptop from cold, most of it distilgpt2
perplexity scoring. That result is cached by a hash of the review text, so subsequent runs skip
it. To skip it outright:

```bash
python -m src.cli pipeline --no-perplexity
```

### No dataset? There is one built in

The pipeline defaults to a **generated corpus** (`data.default_source:
synthetic`), because the thing this project needs and no public dataset provides
is *ground truth about which reviews are manipulated*. The generator produces
organic reviewers with heavy-tailed activity and J-curve ratings, coordinated
rings with camouflage traffic, and lone paid accounts — and it knows exactly
which rows it made, which is what the contamination experiment (§8.1) requires
anyway.

To use real data instead, drop it in `data/raw/` and:

```bash
python -m src.cli ingest --source amazon --path data/raw/Electronics.jsonl
python -m src.cli ingest --source yelp   --path data/raw/YelpZip
python -m src.cli ingest --source csv    --path data/raw/reviews.csv
```

Loaders exist for the McAuley Amazon dumps (2018 and 2023 layouts), the
YelpChi/YelpZip releases, and generic CSV. A source that cannot supply
`reviewer_id` or `timestamp` fails loudly rather than nulling them — the
behavioural and temporal families are unrecoverable without those two fields.

---

## What it does

| Stage | What happens |
| --- | --- |
| **Ingest** | Load, normalise (HTML, NFKC, emoji → shortcodes, dedup), validate against a strict contract, write partitioned parquet |
| **Split** | Reviewer-disjoint 60/20/20 by stable hash. Never by review — see below |
| **Sentiment** | 3-class polarity, `s = P(pos) − P(neg)`, benchmarked against VADER and TextBlob |
| **Features** | 37 features across four independent families: linguistic, behavioural, temporal, relational |
| **Credibility** | Two branches (tabular + text) fused at the score level, then isotonic-calibrated |
| **Aggregate** | `S_naive`, `S_trust`, `Δ`, `E`, with a bootstrap interval on Δ |
| **Explain** | SHAP over the tabular branch, narrated into plain observations |
| **Serve** | FastAPI + a React dashboard with four views |

### The four signal families

- **Linguistic** — perplexity and burstiness under distilgpt2, specificity,
  superlative density, first-person ratio, readability, rating/text mismatch.
  Deceptive reviews are *imagined* rather than *recalled*, and imagination
  drifts toward generic affect.
- **Behavioural** — reviews per day, five-star ratio, rating variance, category
  breadth, self-duplication, verified purchase. This is what survives an
  adversary who hires a better writer.
- **Temporal** — arrival z-scores against the product's own baseline, burst
  flags, rating entropy, Sarle's bimodality, inter-arrival times. Bought reviews
  arrive in batches because they are bought in batches.
- **Relational** — near-duplicate clusters via FAISS, co-review groups, reviewer
  Jaccard, graph degrees and clustering coefficient. The hardest family to
  defeat: faking it means coordinating many accounts, not writing better prose.

---

## Results

See [`reports/`](reports/) for every table and figure. The block below is
generated from those artefacts by `python -m src.cli results`, so it always
reflects the last run rather than a number someone typed in once.

<!-- RESULTS -->

### Corpus

`synthetic` — **49,406 reviews** across 600 products and 12,973 reviewers, 2023-01-03 to 2026-06-30. 5.3% of labelled rows are manipulated.

### Sentiment against the mandatory baselines

| System | Accuracy | Macro-F1 | F1 neutral |
| --- | ---: | ---: | ---: |
| **TrustLens fine-tuned (linear)** | 0.9148 | **0.7997** | 0.5434 |
| twitter-roberta (off-the-shelf) | 0.9030 | 0.6162 | 0.0501 |
| VADER | 0.8422 | 0.5607 | 0.0793 |
| TextBlob | 0.6925 | 0.5173 | 0.1285 |

Fine-tuned model beats every baseline by +0.1836 macro-F1.

The neutral class is where the lexicon methods collapse: three stars is a withheld judgement rather than a negative one, and a polarity lexicon has nothing to key on.

### Credibility model

| Model | ROC-AUC | PR-AUC | F1 | ECE |
| --- | ---: | ---: | ---: | ---: |
| Tabular branch only | 0.9931 | 0.9707 | 0.9235 | 0.0048 |
| Text branch only | 0.7698 | 0.6116 | 0.4564 | 0.1674 |
| Fused, uncalibrated | 0.9818 | 0.9519 | 0.9259 | 0.0040 |
| **Fused + isotonic** | **0.9815** | **0.9443** | **0.9259** | **0.0034** |

Positive rate on the test split is 5.54%, so PR-AUC is the number to read. Isotonic calibration moved ECE from 0.0040 to 0.0034; weights span [0.000, 1.000] with mean 0.946. A collapsed weight range would drive Δ to zero at every contamination rate.

Reliability diagram: `reports/figures/calibration.png`.

**Worth stating plainly:** the tabular branch alone reaches PR-AUC 0.9707, above the fused model's 0.9443. The text branch is weak here (0.6116) and the fusion still gives it non-trivial weight, so combining costs a little rather than paying. That is a property of this corpus — a large share of its bought reviews are written in an ordinary register precisely so that text evidence will not catch them — and it is the kind of result the ablation exists to surface rather than hide.

### Controlled contamination — the central experiment

**Positive injection (promotional inflation)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **+0.0082** ± 0.0053 | +0.5351 | +0.5269 | 0.0308 |
| 5% | **+0.0302** ± 0.0075 | +0.5568 | +0.5266 | 0.0779 |
| 10% | **+0.0535** ± 0.0123 | +0.5803 | +0.5268 | 0.1281 |
| 20% | **+0.0982** ± 0.0228 | +0.6249 | +0.5267 | 0.2243 |

Monotonic: **True** · correlation r = **+1.0000** · Δ at 0% injection +0.0082 (the false-alarm floor)

**Negative injection (review bombing)**

| True rate | Δ | S_naive | S_trust | E |
| ---: | ---: | ---: | ---: | ---: |
| 0% | **+0.0082** ± 0.0053 | +0.5351 | +0.5269 | 0.0308 |
| 5% | **-0.0652** ± 0.0093 | +0.4612 | +0.5265 | 0.0813 |
| 10% | **-0.1441** ± 0.0122 | +0.3822 | +0.5263 | 0.1320 |
| 20% | **-0.2948** ± 0.0204 | +0.2318 | +0.5266 | 0.2266 |

Monotonic: **True** · correlation r = **-0.9999** · Δ at 0% injection +0.0082 (the false-alarm floor)

GATE PASSED — negative: monotonic=True, r=-0.9999, Δ span -0.3030; positive: monotonic=True, r=+1.0000, Δ span +0.0900

Figure: `reports/figures/contamination_curve.png`. Δ is in sentiment units and cannot be differenced against a rate, so recovery error is measured on E, which shares the rate's scale by construction.

### Ablation

| Configuration | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full model** | 0.9815 | 0.9443 | 0.9259 | 0.0034 | +0.0757 | 0.0040 |
| − linguistic | 0.9779 | 0.9338 | 0.9195 | 0.0038 | +0.0781 | 0.0054 |
| − behavioural | 0.9639 | 0.8562 | 0.8395 | 0.0019 | +0.0746 | 0.0042 |
| − temporal | 0.9754 | 0.9227 | 0.8927 | 0.0031 | +0.0751 | 0.0053 |
| − relational | 0.9805 | 0.9361 | 0.9128 | 0.0023 | +0.0750 | 0.0026 |
| Text only | 0.7749 | 0.5868 | 0.7136 | 0.0026 | +0.0756 | 0.0024 |
| Hard filter instead of soft weighting | 0.9815 | 0.9443 | 0.9259 | 0.0034 | +0.0750 | 0.0047 |

Removing **behavioural** costs the most PR-AUC (0.0881 lost) — it is the load-bearing family.
**Text only** reaches PR-AUC 0.5868 against the full model's 0.9443. That gap is what the account-level and graph-level evidence buys, and it is the argument for this project over a plain text classifier.
Soft weighting recovers the injection rate more accurately (soft 0.0040 against hard 0.0047), which answers the §1.4 design question with evidence rather than assertion.

Figure: `reports/figures/ablation.png`.

### Cost

Feature extraction over 49,406 reviews: **103s** total (linguistic 94s, behavioural 1s, temporal 1s, relational 7s). Perplexity is excluded — it is cached by a hash of the review text and only ever scores text it has not seen.

<!-- /RESULTS -->

---

## The three things most likely to make this project lie to you

The value here is in the evaluation, and the evaluation only holds if each of
these is actually true. All three are enforced in code, not just in review.

**1. Splitting by reviewer, never by review.** Behavioural features are
aggregates over a reviewer's whole history. If the same reviewer appears in
train and test, those aggregates carry test information across the boundary and
the AUC is inflated by a large, entirely illusory margin.
`tests/test_splits.py::test_no_reviewer_leakage` asserts the reviewer sets are
disjoint; `split_frame` re-asserts it on every run; and `config.py` refuses to
load a config that even names another strategy.

**2. Calibrating on data the model never trained on.** The credibility score is
multiplied into a weighted mean, so it has to *mean* what it says. A model that
ranks perfectly but is systematically overconfident produces the wrong Δ, and no
AUC would reveal it. Isotonic regression is fitted on a dedicated calibration
split; ECE is reported with a reliability diagram.

**3. Keeping the fusion to two inputs.** Concatenating a 768-dimensional text
embedding into ~37 sparse tabular signals would swamp them, and the model would
learn to ignore the behavioural evidence that generalises best. The branches meet
at the score level only, and `_assert_two_inputs` raises at runtime if that ever
stops being true.

---

## Commands

```
python -m src.cli doctor              configuration and available dependencies
python -m src.cli ingest              phase 1 — corpus + ingestion report
python -m src.cli split               phase 2 — reviewer-disjoint split
python -m src.cli train-sentiment     phase 3 — sentiment model
python -m src.cli eval-sentiment              vs VADER and TextBlob
python -m src.cli score-sentiment             cache s for every review
python -m src.cli build-features      phases 4-5 — the feature matrix
python -m src.cli train-credibility   phase 6 — branches, fusion, calibration
python -m src.cli score               phase 7 — attach s and w
python -m src.cli analyze --product-id P0007
python -m src.cli contamination       phase 8 — the central experiment
python -m src.cli ablation            phase 9 — remove each family in turn
python -m src.cli explain --review-id sr_00012345
python -m src.cli annotation-sample   phase 13 — stratified sample + guideline
python -m src.cli serve               the API
```

`make help` lists the same thing as Make targets.

---

## The dashboard

Four views behind one product selector, built to look like a measurement
instrument rather than a storefront: cool neutral ground, ink-on-paper contrast,
tabular-figure monospace for every number, and exactly **one** signal colour,
reserved for credibility loss so that seeing it anywhere means the same thing.

- **Overview** — the density strip; naive against trust-weighted; Δ with its
  interval; exposure; flagged clusters; arrival anomalies.
- **Reviews** — sortable table with a credibility badge per row and an
  expandable SHAP explanation.
- **Network** — force-directed reviewer↔product graph on canvas, with detected
  account groups ringed.
- **Timeline** — daily volume and sentiment, burst windows shaded, CUSUM change
  points marked.

The signature element is the **density strip**: every review drawn as a hairline
tick positioned by its credibility weight, 0 on the left and 1 on the right.
A clean product is one dense block on the right. A manipulated one grows a
second cluster on the left — and the reader sees the shape of the corpus's
trustworthiness before reading a single aggregate number.

---

## API

All routes under `/api/v1`. Interactive docs at `/docs`.

| Method | Path | Returns |
| --- | --- | --- |
| GET | `/health` | liveness and whether a corpus is loaded |
| GET | `/overview` | corpus-level statistics |
| POST | `/ingest` | upload a CSV → job id (scored in the background) |
| GET | `/ingest/{job_id}` | job status |
| GET | `/products` | paginated list with Δ and exposure |
| GET | `/products/{id}/report` | **the main endpoint** — full analysis |
| GET | `/products/{id}/reviews` | paginated, each with `w`, `s`, band |
| GET | `/products/{id}/network` | nodes and edges for the graph view |
| GET | `/products/{id}/timeline` | daily volume, sentiment, bursts, change points |
| GET | `/reviews/{id}/explanation` | SHAP breakdown and plain-English reasons |

Reports are cached in SQLite by `product_id` and invalidated on ingestion — a
thousand-resample bootstrap is not a page-load operation.

---

## Testing

```bash
pytest -q
pytest --cov=src/features --cov=src/aggregation --cov-report=term-missing
```

The suite runs against a 200-review fixture checked into `tests/fixtures/`, so
it takes seconds and never touches a real dataset or the project's `data/` tree.

---

## Dependencies and graceful degradation

Every optional wheel has a documented fallback, and `python -m src.cli doctor`
prints which path a given machine will take.

| Missing | Fallback | Cost |
| --- | --- | --- |
| `lightgbm` | sklearn `HistGradientBoostingClassifier` | slightly lower AUC |
| `faiss-cpu` | sklearn `NearestNeighbors` (cosine) | much slower above ~20k reviews |
| `shap` | LightGBM native `pred_contrib` | none — same Tree SHAP values |
| `sentence-transformers` | TF-IDF + TruncatedSVD, fitted on train only | weaker near-duplicate detection |
| `torch` / `transformers` | perplexity features imputed at the train median | two linguistic features lost |
| `spacy` | suffix and lexicon POS heuristics | noisier specificity and superlative counts |
| `vaderSentiment` | nltk's vader lexicon | none |

---

## Limitations

Stated plainly, because they bound what the numbers mean.

1. **The default corpus is generated.** Labels are ground truth by construction,
   which is what makes the contamination experiment possible — but detection
   performance is measured against *this generator's* notion of manipulation.
   Transfer to a live platform is an open question this design cannot settle.
2. **Platform-filter labels are a proxy.** When run on YelpChi/YelpZip, the
   labels are Yelp's own filter decisions: undisclosed criteria, its own error
   rate, not verified fraud. Every table built on them says so.
3. **Sentiment supervision is weak.** Labels come from the star rating, not
   human annotation. The comparison between systems is like-for-like; the
   absolute numbers measure agreement with the rating.
4. **Product context is transductive.** Arrival baselines and graph degrees are
   computed over the whole corpus, as they would be at inference time. Model
   parameters are fitted on the training split only.
5. **The output is a likelihood, not a finding.** A low weight means the system
   observed patterns that often accompany inauthentic reviews. It does not
   establish that any person acted dishonestly, and the interface never says
   otherwise. Reviewer identifiers are pseudonymised throughout.

---

## Repository layout

```
config/          config.yaml (seeds, paths, hyper-parameters) · features.yaml (family toggles)
data/            raw · interim · processed · external          (gitignored)
docs/            BUILD_SPEC.md · ARCHITECTURE.md
frontend/        Vite + React + TypeScript + Tailwind dashboard
models/          serialised checkpoints                        (gitignored)
notebooks/       01_eda · 02_feature_analysis · 03_results
reports/         figures/ and tables/ — the thesis deliverables
src/
  data/          schema · normalise · loaders · splits · synthetic
  features/      base · linguistic · behavioural · temporal · relational · assemble
  models/        sentiment · credibility_tabular · credibility_text · fusion · baselines
  aggregation/   scores · bootstrap
  explain/       shap_service · narrate
  experiments/   contamination · ablation · calibration_report · annotation
  api/           FastAPI application
tests/           fixtures + the suite
```

---

## References

The feature design comes directly from these.

1. Jindal & Liu, *Opinion Spam and Analysis*, WSDM 2008.
2. Ott, Choi, Cardie & Hancock, *Finding Deceptive Opinion Spam by Any Stretch
   of the Imagination*, ACL 2011.
3. Mukherjee, Venkataraman, Liu & Glance, *What Yelp Fake Review Filter Might Be
   Doing?*, ICWSM 2013.
4. Rayana & Akoglu, *Collective Opinion Spam Detection: Bridging Review Networks
   and Metadata*, KDD 2015.
5. Dou et al., *Enhancing GNN-based Fraud Detectors against Camouflaged
   Fraudsters*, CIKM 2020.
6. Salminen et al., *Creating and Detecting Fake Reviews of Online Products*,
   JRCS 2022.
7. Niculescu-Mizil & Caruana, *Predicting Good Probabilities with Supervised
   Learning*, ICML 2005.
8. Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions*,
   NeurIPS 2017.

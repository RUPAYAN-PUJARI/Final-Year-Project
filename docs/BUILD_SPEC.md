# TrustLens — Build Specification

**Trust-Weighted Sentiment Analysis of E-Commerce Product Reviews**
A multi-signal credibility framework for detecting review manipulation and recovering reliable consumer sentiment.

---

## 0. How to use this file

This document is the complete build specification. It is written to be executed by a coding agent.

**Setup (do this first, manually):**

1. Create the repo and put this file at `docs/BUILD_SPEC.md`.
2. Create a short `CLAUDE.md` at the repo root containing exactly this:

```markdown
# TrustLens

Full build specification: @docs/BUILD_SPEC.md

## Critical rules
- Never split train/test by review. Split by REVIEWER. See BUILD_SPEC §7.3.4.
- Never fit a scaler, encoder, or calibrator on data outside the training split.
- Never scrape live e-commerce sites in the core pipeline. Datasets only.
- Never fabricate deception labels. Weak labels must be marked as weak.
- Every random operation must take `seed` from `config/config.yaml`.
- Do not advance to the next phase until the current phase's gate passes.

## Working agreement
- One phase at a time. Report the gate result before continuing.
- Write the test before the implementation for anything in `src/features/` or `src/aggregation/`.
- Prefer editing existing modules over creating parallel ones.
```

Claude Code loads `CLAUDE.md` from the project root automatically at session start, and the `@docs/BUILD_SPEC.md` import pulls this file in with it. Keeping the long spec in a separate imported file means you can tell Claude Code to read specific sections rather than reloading the whole thing every turn.

**Then start with:** `Read docs/BUILD_SPEC.md and execute Phase 0.`

Work phase by phase (§10). Each phase has a verification gate. Do not skip gates — the value of this project is in the evaluation, and the evaluation only holds if each stage is actually correct.

---

## 1. What this project is

### 1.1 The problem

Aggregate star ratings are treated as a proxy for product quality. A meaningful fraction of the reviews behind them are fabricated, incentivised, or LLM-generated. Standard sentiment analysis weights every review equally and therefore faithfully reproduces whatever bias was injected into the corpus. The output is fluent and confidently wrong.

### 1.2 The contribution

Most prior work treats spam detection as a standalone binary classification task and reports precision/recall on a held-out set. This project instead treats credibility as a **continuous weight that propagates into sentiment aggregation**, and quantifies how much the reported sentiment moves as a result.

### 1.3 The headline output

For reviews indexed by `i`, with sentiment polarity `s_i ∈ [-1, 1]` and credibility weight `w_i ∈ [0, 1]`:

```
S_naive     = Σ s_i / n
S_trust     = Σ (w_i · s_i) / Σ w_i
Δ           = S_naive − S_trust          # Manipulation Index
E           = Σ (1 − w_i) / n            # Manipulation Exposure
```

`Δ` is the deliverable. It says, in sentiment units: *this is how much the visible score is inflated relative to what the credible reviews actually say.*

### 1.4 Why soft weighting instead of filtering

Hard accept/reject discards information and behaves badly at the decision boundary, where most real reviews live. Soft weighting lets a borderline review contribute partially. **Implement both and compare them in the ablation (§8.2)** — treat this as an experimental question, not an assumption.

---

## 2. Definition of done

The project is complete when all of these hold:

- [ ] `python -m src.cli analyze --product-id <id>` prints `S_naive`, `S_trust`, `Δ`, `E` with bootstrap confidence intervals.
- [ ] The contamination experiment (§8.1) produces a table showing `Δ` tracking known injection rates of 0%, 5%, 10%, 20%.
- [ ] The ablation study (§8.2) produces a table of model performance with each signal family removed in turn.
- [ ] Expected Calibration Error of the credibility model is reported, with a reliability diagram saved to `reports/figures/`.
- [ ] The sentiment classifier's macro-F1 beats VADER and TextBlob baselines on the same held-out split, in a table.
- [ ] `GET /api/v1/products/{id}/report` returns a complete analysis as JSON.
- [ ] The dashboard renders four views and loads a full product report without errors.
- [ ] `pytest` passes with ≥ 70% coverage on `src/features/` and `src/aggregation/`.
- [ ] `reports/` contains every figure and table needed for the final thesis.

---

## 3. Stack

| Layer | Choice | Notes |
|---|---|---|
| Language | Python 3.11 | 3.12 also fine; pin in `pyproject.toml` |
| DL | PyTorch 2.x + Hugging Face `transformers` | CPU-workable, GPU for fine-tuning |
| Classical ML | scikit-learn, LightGBM | LightGBM for the tabular branch |
| Embeddings | `sentence-transformers` | `all-MiniLM-L6-v2` — small, fast, sufficient |
| NLP utils | spaCy (`en_core_web_sm`) | POS tags for stylometric features |
| Graph | NetworkX | PyTorch Geometric only if Phase 8 extension is attempted |
| Explainability | SHAP | TreeExplainer on the LightGBM branch |
| Storage | SQLite + SQLAlchemy | Postgres is a connection-string change; SQLite avoids setup friction |
| Vector search | FAISS (`faiss-cpu`) | near-duplicate detection |
| API | FastAPI + Uvicorn | Pydantic v2 schemas |
| Frontend | React 18 + Vite + TypeScript + Tailwind | Recharts for charts, D3-force for the network |
| Config | Hydra or plain YAML + Pydantic Settings | Plain YAML is fine; do not hardcode paths |
| Testing | pytest, pytest-cov | |

**Deviation from the synopsis:** the synopsis names PostgreSQL. Use SQLite in development behind SQLAlchemy so the swap is a one-line config change. Note this in the thesis as an implementation decision.

### 3.1 Pinned models

| Purpose | Model ID |
|---|---|
| Sentiment fine-tuning base | `distilroberta-base` |
| Sentiment off-the-shelf comparison | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Perplexity scoring | `distilgpt2` |
| Sentence embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Credibility text branch | `distilroberta-base` (separate fine-tune, separate head) |

All are small enough to fine-tune on a free Colab or Kaggle GPU session.

---

## 4. Repository layout

```
trustlens/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── Makefile
│
├── config/
│   ├── config.yaml              # master config: paths, seeds, hyperparameters
│   └── features.yaml            # feature family toggles (drives the ablation)
│
├── data/
│   ├── raw/                     # downloaded datasets, never modified, gitignored
│   ├── interim/                 # normalised parquet
│   ├── processed/               # feature matrices, splits
│   └── external/                # generated contamination sets
│
├── models/                      # serialised checkpoints, gitignored
│
├── reports/
│   ├── figures/
│   └── tables/
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_analysis.ipynb
│   └── 03_results.ipynb
│
├── src/
│   ├── __init__.py
│   ├── cli.py                   # typer CLI entrypoint
│   ├── config.py                # loads config.yaml into a Pydantic Settings object
│   ├── logging_conf.py
│   │
│   ├── data/
│   │   ├── schema.py            # canonical Review dataclass / pandera schema
│   │   ├── loaders/
│   │   │   ├── amazon.py
│   │   │   ├── yelp.py
│   │   │   └── generic_csv.py
│   │   ├── normalise.py
│   │   └── splits.py            # REVIEWER-DISJOINT splitting — read §7.3.4
│   │
│   ├── features/
│   │   ├── base.py              # FeatureExtractor ABC
│   │   ├── linguistic.py
│   │   ├── behavioural.py
│   │   ├── temporal.py
│   │   ├── relational.py
│   │   └── assemble.py          # builds the full matrix, honours features.yaml
│   │
│   ├── models/
│   │   ├── sentiment.py
│   │   ├── credibility_tabular.py
│   │   ├── credibility_text.py
│   │   ├── fusion.py            # late fusion + isotonic calibration
│   │   └── baselines.py         # VADER, TextBlob
│   │
│   ├── aggregation/
│   │   ├── scores.py            # S_naive, S_trust, Δ, E
│   │   └── bootstrap.py
│   │
│   ├── explain/
│   │   ├── shap_service.py
│   │   └── narrate.py           # SHAP values → plain-English reason strings
│   │
│   ├── experiments/
│   │   ├── contamination.py
│   │   ├── ablation.py
│   │   └── calibration_report.py
│   │
│   └── api/
│       ├── main.py
│       ├── routes/
│       ├── schemas.py
│       └── deps.py
│
├── frontend/
│   └── (Vite React app — see §7.8)
│
└── tests/
    ├── conftest.py
    ├── fixtures/
    ├── test_schema.py
    ├── test_splits.py           # MUST include the leakage test
    ├── test_features_*.py
    ├── test_aggregation.py
    └── test_api.py
```

---

## 5. Data contract

Every loader must emit this schema. Enforce with `pandera`. A loader that cannot supply `reviewer_id` or `timestamp` must fail loudly, not silently null them — the behavioural and temporal families are unrecoverable without them.

```python
# src/data/schema.py
review_id:          str        # unique, primary key
product_id:         str        # required
reviewer_id:        str        # required — NOT NULL, no synthetic fill
rating:             float      # 1.0–5.0
title:              str | None
body:               str        # required, non-empty after strip
timestamp:          datetime   # required, UTC, timezone-aware
verified_purchase:  bool | None
helpful_votes:      int        # default 0
product_category:   str | None
source:             str        # 'amazon' | 'yelp' | 'synthetic' | 'user_upload'
is_synthetic:       bool       # default False — set True for injected reviews
label_weak:         int | None # 1 = suspected spam (weak), 0 = presumed genuine, None = unknown
```

**Normalisation rules (`src/data/normalise.py`):**
- Strip HTML, normalise Unicode to NFKC, collapse repeated whitespace.
- **Preserve casing and punctuation.** Both carry stylometric signal. Do not lowercase at this stage; lowercasing belongs inside individual feature extractors that need it.
- Convert emoji to `:shortcode:` text rather than deleting them.
- Drop reviews with `< 3` tokens in `body`.
- Deduplicate on exact `(reviewer_id, product_id, body)` — but record the count of dropped exact duplicates, since it is itself a manipulation signal.

---

## 6. Datasets

| Dataset | Role | Notes |
|---|---|---|
| Amazon Reviews (McAuley Lab, UCSD) | Primary base corpus | Retains reviewer IDs, timestamps, verified flags. Start with 2–3 categories, not the full dump. |
| YelpChi / YelpZip (Rayana & Akoglu) | Weak deception labels + native graph | Platform-filtered reviews as `label_weak=1` |
| Fake Reviews Corpus (Salminen et al.) | Machine-generated review training + contamination source | Paired human/machine text |
| Flipkart / Amazon India sets (Kaggle) | Transferability check | Often lack reviewer IDs — use for sentiment only, not credibility |

**Scale guidance:** start with 50k–200k reviews across 2–3 categories. The relational features are `O(n²)`-ish without care — see §7.2.4. Do not attempt the full Amazon dump on a laptop.

**Honesty requirement:** platform-filtered labels are a *proxy*, not verified fraud. Every table reporting performance against `label_weak` must be captioned as such. This limitation is exactly why §8.1 exists.

---

## 7. Module specifications

### 7.1 Module 1 — Ingestion

**Interface:**
```python
class BaseLoader(ABC):
    def load(self, path: Path, limit: int | None = None) -> pd.DataFrame: ...
    # returns a DataFrame validated against schema.ReviewSchema
```

**Requirements:**
- Stream/chunk large files; never `read_json` a 10 GB file into memory.
- Persist to `data/interim/reviews.parquet` partitioned by `product_category`.
- Emit an ingestion report: row counts in/out, drop reasons, null rates per column, date range. Save to `reports/tables/ingestion_report.md`.

---

### 7.2 Module 2 — Feature extraction

Four independent families. Each extractor subclasses `FeatureExtractor` and exposes:

```python
class FeatureExtractor(ABC):
    family: str                      # 'linguistic' | 'behavioural' | 'temporal' | 'relational'
    feature_names: list[str]
    def fit(self, df: pd.DataFrame) -> Self: ...       # train split only
    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...
```

`fit` may only ever see the training split. This is enforced in tests.

#### 7.2.1 Linguistic (`linguistic.py`)

| Feature | Definition |
|---|---|
| `ling_perplexity` | Mean token negative log-likelihood under `distilgpt2` |
| `ling_burstiness` | Std dev of token NLL ÷ mean NLL. **LLM text is abnormally smooth — expect low values.** |
| `ling_specificity` | (concrete nouns + numerals + measurement units) ÷ total tokens. Genuine reviews reference particulars; fakes drift to generic affect. |
| `ling_superlative_density` | Count of `JJS` + `RBS` POS tags ÷ tokens |
| `ling_first_person_ratio` | I/me/my/we/our ÷ tokens |
| `ling_type_token_ratio` | Unique tokens ÷ total tokens |
| `ling_length_tokens` | Token count |
| `ling_avg_sentence_len` | Mean tokens per sentence |
| `ling_exclamation_ratio` | `!` count ÷ sentences |
| `ling_caps_ratio` | ALL-CAPS words ÷ tokens |
| `ling_readability` | Flesch reading ease |
| `ling_rating_text_mismatch` | `abs(normalise(rating) − sentiment_polarity)` — high value catches both sarcasm and careless fake-review generation |

Batch the `distilgpt2` forward passes. Cache perplexity by `review_id` — recomputing it is the main bottleneck in this module.

#### 7.2.2 Behavioural (`behavioural.py`)

| Feature | Definition |
|---|---|
| `beh_reviewer_review_count` | Total reviews by this reviewer |
| `beh_reviewer_max_per_day` | Max reviews posted by this reviewer in any single day |
| `beh_is_singleton` | Reviewer has exactly one review |
| `beh_reviewer_five_star_ratio` | Fraction of reviewer's ratings that are 5 |
| `beh_reviewer_rating_std` | Std dev of reviewer's ratings (0 = never varies, suspicious) |
| `beh_reviewer_avg_length` | Mean body length across reviewer's reviews |
| `beh_days_after_first_review` | Days between the product's first review and this one |
| `beh_verified_purchase` | Passed through |
| `beh_category_breadth` | Distinct categories the reviewer posts in |
| `beh_self_duplicate_ratio` | Fraction of this reviewer's own reviews with cosine ≥ 0.9 to another of their own |
| `beh_helpful_votes_norm` | Helpful votes ÷ days since posted |

**Leakage warning:** reviewer-aggregate features are computed over the reviewer's full history. Because splits are reviewer-disjoint (§7.3.4), a reviewer's history never spans splits, so this is safe. If you ever change to random splitting, these features leak catastrophically.

#### 7.2.3 Temporal (`temporal.py`)

| Feature | Definition |
|---|---|
| `tmp_arrival_zscore` | Z-score of the product's daily review count in a 7-day window against its 90-day baseline |
| `tmp_in_burst` | `tmp_arrival_zscore > 3` |
| `tmp_rating_entropy` | Shannon entropy of the product's rating distribution |
| `tmp_bimodality` | Sarle's bimodality coefficient of the rating distribution. Organic accumulation gives a J-curve; manipulation gives spikes. |
| `tmp_reviewer_min_iat` | Minimum inter-arrival time between consecutive reviews by this reviewer, in minutes |
| `tmp_dow`, `tmp_hour` | Day of week, hour of day, if the timestamp carries them |

Optionally implement CUSUM change-point detection over the product's daily sentiment series and expose the detected change points to the timeline view (§7.8). This is what makes the dashboard useful to a brand rather than just to a consumer.

#### 7.2.4 Relational (`relational.py`)

This is the strongest family and the most expensive. It is also the hardest for an adversary to defeat, because faking it requires coordinating many accounts rather than writing better text.

| Feature | Definition |
|---|---|
| `rel_max_cosine` | Max cosine similarity to any other review embedding, excluding self |
| `rel_dup_cluster_size` | Size of the near-duplicate cluster this review falls into |
| `rel_coreview_group_size` | Size of the largest reviewer group co-reviewing ≥ `k` of the same products (default `k=3`) |
| `rel_reviewer_jaccard_max` | Max Jaccard similarity of product sets with any other reviewer |
| `rel_reviewer_degree` | Number of distinct products reviewed |
| `rel_product_degree` | Number of distinct reviewers |
| `rel_clustering_coef` | Clustering coefficient of the reviewer node in the reviewer-projected graph |

**Implementation notes — this is where naive code dies:**
- Do **not** compute the full `n × n` similarity matrix. Use FAISS `IndexFlatIP` with normalised embeddings and `search(k=50)`, or MinHash LSH via `datasketch`.
- Build the bipartite graph in NetworkX; project to the reviewer graph **only within a product's neighbourhood**, not globally.
- Cache the embedding matrix to `data/processed/embeddings.npy` keyed by `review_id`.
- Set a hard cap on group-detection search depth and log when it is hit.

#### 7.2.5 Assembly (`assemble.py`)

Reads `config/features.yaml`:

```yaml
families:
  linguistic:  true
  behavioural: true
  temporal:    true
  relational:  true
```

The ablation study (§8.2) works purely by toggling these flags and re-running. Build it this way from the start — retrofitting is painful.

Output: `data/processed/features_{split}.parquet` with `review_id` index. Assert no NaN and no infinities before writing; impute explicitly with a documented strategy, never silently.

---

### 7.3 Module 3 — Credibility model

#### 7.3.1 Tabular branch
LightGBM binary classifier over behavioural + temporal + relational features. Weak labels from YelpChi/YelpZip plus synthetic-injection labels. Handle class imbalance with `scale_pos_weight`, not by resampling.

#### 7.3.2 Text branch
`distilroberta-base` with a binary classification head, fine-tuned on review text (human vs machine-generated from the Salminen corpus, plus weak-labelled platform-filtered text). Max length 256 tokens, 2–3 epochs, early stopping on validation AUC.

#### 7.3.3 Late fusion (`fusion.py`)

**Do not concatenate the text embedding into the tabular feature vector.** A 768-dimensional dense representation will swamp roughly 30 sparse but highly informative tabular signals, and the model will learn to ignore the behavioural evidence that generalises best.

Combine at the score level:
```python
z = logistic_regression.fit([p_tabular, p_text], y)   # 2 inputs only
```
Then calibrate:
```python
w = IsotonicRegression(out_of_bounds='clip').fit(z_cal, y_cal).predict(z)
```

#### 7.3.4 Splitting — read this carefully

**Split by reviewer, never by review.** If the same reviewer appears in both train and test, every reviewer-aggregate behavioural feature carries test information into training, and your AUC will be inflated by a large and entirely illusory margin. This is the single most likely way for this project to produce impressive, meaningless numbers.

Use a **three-way** split, since calibration needs data the model never trained on:

```
train        60%   — model fitting
calibration  20%   — isotonic regression fitting ONLY
test         20%   — final reporting ONLY
```

Split on `reviewer_id` hash. Write `tests/test_splits.py` asserting that the intersection of reviewer ID sets across all three splits is empty. This test is non-negotiable.

#### 7.3.5 Calibration reporting
Compute Expected Calibration Error with 10 bins. Save a reliability diagram to `reports/figures/calibration.png`. An uncalibrated score cannot be used as a weight in a weighted mean — this step is required, not decorative, and almost nobody at project level does it. It is easy marks.

---

### 7.4 Module 4 — Sentiment

Fine-tune `distilroberta-base` for 3-class polarity (negative / neutral / positive), mapping ratings 1–2 → negative, 3 → neutral, 4–5 → positive for weak supervision, then refine on any human-labelled subset available.

Map class probabilities to a scalar: `s = P(pos) − P(neg) ∈ [-1, 1]`.

**Baselines are mandatory.** Implement VADER and TextBlob in `baselines.py` and report all three on the same held-out split in `reports/tables/sentiment_comparison.md`. The lexicon methods exist to be beaten, not deployed — that comparison table is what justifies the architecture in your viva.

**Optional aspect extraction:** if time allows, extract aspects with a noun-phrase chunker plus embedding clustering, and report per-aspect polarity. Discovering aspects unsupervised (rather than hardcoding "battery, screen, delivery") is what makes this generalise across product categories.

---

### 7.5 Module 5 — Aggregation

```python
# src/aggregation/scores.py
def naive_sentiment(s: np.ndarray) -> float
def trust_weighted_sentiment(s: np.ndarray, w: np.ndarray) -> float
def manipulation_index(s, w) -> float
def manipulation_exposure(w: np.ndarray) -> float
def hard_filter_sentiment(s, w, threshold: float = 0.5) -> float   # for the §8.2 comparison
```

Guard the degenerate cases explicitly: `Σw ≈ 0` (every review distrusted) must return `None` with a reason, not `NaN` or a division error. `n < 5` must return a result flagged as low-confidence.

**Bootstrap (`bootstrap.py`):** resample reviews with replacement, `B = 1000`, report the 2.5th and 97.5th percentiles of `Δ`. A product with 12 reviews must report a visibly wide interval rather than a falsely precise point estimate.

---

### 7.6 Module 6 — Explainability

`shap_service.py`: `TreeExplainer` over the LightGBM branch, cached per review.

`narrate.py`: convert the top-3 SHAP contributions into plain sentences using a template map:

```
beh_reviewer_max_per_day  → "Reviewer posted {v} reviews in a single day"
rel_max_cosine            → "Text is {v:.0%} similar to {n} other reviews"
beh_verified_purchase     → "Purchase was not verified"
tmp_in_burst              → "Posted during an unusual spike in review volume"
ling_burstiness           → "Writing pattern is unusually uniform"
```

Write in the interface's voice, describing what was observed rather than accusing anyone. "Reviewer posted 14 reviews in 2 days" is a fact; "fake reviewer" is a legal exposure. Every down-weighting the system performs must arrive with its reason attached — this is what turns the demo from an oracle into an audit.

---

### 7.7 Module 7 — API

FastAPI, all routes under `/api/v1`.

| Method | Path | Returns |
|---|---|---|
| GET | `/health` | liveness |
| POST | `/ingest` | upload CSV → job id |
| GET | `/products` | paginated list with review counts |
| GET | `/products/{id}/report` | **the main endpoint** — full analysis |
| GET | `/products/{id}/reviews` | paginated, each with `w`, `s`, explanation |
| GET | `/products/{id}/network` | nodes + edges for the graph view |
| GET | `/products/{id}/timeline` | daily volume, sentiment, burst flags, change points |
| GET | `/reviews/{id}/explanation` | SHAP breakdown |

`/products/{id}/report` response shape:

```json
{
  "product_id": "B00XYZ",
  "review_count": 1284,
  "sentiment": {
    "naive": 0.72,
    "trust_weighted": 0.54,
    "manipulation_index": 0.18,
    "manipulation_exposure": 0.31,
    "ci_95": [0.11, 0.24],
    "confidence": "high"
  },
  "flagged_clusters": [
    {"cluster_id": 3, "size": 47, "mean_weight": 0.12, "reason": "near-duplicate text"}
  ],
  "temporal_anomalies": [
    {"window_start": "2026-03-04", "z_score": 4.7, "review_count": 89}
  ],
  "computed_at": "2026-08-21T10:00:00Z"
}
```

Cache reports by `product_id`; recompute only on new ingestion. Full analysis of a large product is not a request-time operation.

---

### 7.8 Module 8 — Frontend

Vite + React + TypeScript + Tailwind. Four views behind a single product selector.

#### Design direction

The subject is forensic auditing, not e-commerce. Do not build this to look like a shopping site, and do not reach for the default dashboard look — the cream-and-terracotta palette, or the near-black canvas with one acid accent, both read as generic AI output regardless of subject.

Ground it instead in the vernacular of measurement instruments: cool neutral ground, restrained ink-on-paper contrast, one signal colour reserved exclusively for credibility loss so that it means something wherever it appears. Numbers should be set in a tabular-figures monospace face so columns align and values can be compared down a column — this is a data-forensics tool and the numerals are the content. Pair that with a characterful grotesque for headings, not the same neutral sans used for the body.

**Signature element:** render the corpus's credibility as a *density strip* — every review as a hairline tick positioned horizontally by its weight `w`, from 0 on the left to 1 on the right. A clean product shows a dense mass on the right. A manipulated one shows a distinct second cluster on the left. The reader sees the shape of the corpus's trustworthiness before reading a single aggregate number. Spend your boldness here and keep everything around it quiet.

#### Views

1. **Overview** — the density strip; naive vs trust-weighted sentiment side by side; Δ with its confidence interval; exposure.
2. **Reviews** — sortable table, credibility badge per row, expandable SHAP explanation.
3. **Network** — D3 force-directed reviewer↔product graph, detected clusters highlighted. This is the demo's money shot; make sure it renders smoothly at a few hundred nodes and degrades gracefully above that.
4. **Timeline** — daily volume and sentiment with burst windows shaded and change points marked.

Quality floor, unannounced: responsive to mobile, visible keyboard focus, `prefers-reduced-motion` respected, loading and empty states that say what to do next rather than just spinning.

---

## 8. Experiments

### 8.1 Controlled contamination — the central experiment

This exists because no public dataset carries verified fraud labels. Synthetic injection gives ground truth by construction.

```
for rate in [0.00, 0.05, 0.10, 0.20]:
    corpus = clean_corpus + inject(machine_generated, rate, polarity='positive')
    compute Δ
    record (true_rate, Δ, S_naive, S_trust)
```

Run 5 seeds per rate; report mean and std. **Success criterion:** `Δ` increases monotonically with the injection rate, and the correlation is strong and clearly visible in a plot.

Also run a negative-polarity injection to demonstrate the method catches review bombing, not just promotional inflation.

Outputs: `reports/tables/contamination_results.md`, `reports/figures/contamination_curve.png`.

### 8.2 Ablation

Toggle `config/features.yaml` and retrain:

| Configuration | AUC | F1 | ECE | Δ recovery MAE |
|---|---|---|---|---|
| Full model | | | | |
| − linguistic | | | | |
| − behavioural | | | | |
| − temporal | | | | |
| − relational | | | | |
| Text only | | | | |
| Hard filter instead of soft weighting | | | | |

That last row answers the design question from §1.4 with evidence instead of assertion.

### 8.3 Manual annotation

Stratified sample of 300–500 reviews, annotated for suspected inauthenticity. If a second annotator is available, report Cohen's kappa. Low agreement is a **finding**, not a failure — it demonstrates that human judgement on this task is itself unreliable, which is precisely the argument for an automated system.

Store as `data/external/manual_annotations.csv` with an annotation guideline document beside it.

### 8.4 Metrics summary

| Component | Metrics |
|---|---|
| Credibility | Precision, Recall, F1, ROC-AUC, PR-AUC, ECE |
| Sentiment | Accuracy, macro-F1 vs VADER and TextBlob |
| Aggregation | MAE between Δ and true injection rate |
| System | Latency per product, reviews/sec throughput |

Report PR-AUC alongside ROC-AUC. Under heavy class imbalance, ROC-AUC flatters a model that PR-AUC exposes.

---

## 9. Testing

Required tests, beyond general coverage:

```python
# tests/test_splits.py — NON-NEGOTIABLE
def test_no_reviewer_leakage():
    assert not (set(train.reviewer_id) & set(test.reviewer_id))
    assert not (set(train.reviewer_id) & set(cal.reviewer_id))
    assert not (set(cal.reviewer_id)   & set(test.reviewer_id))

# tests/test_aggregation.py
def test_uniform_weights_equal_naive():
    # w_i = 1 for all i  ⇒  S_trust == S_naive, Δ == 0
def test_zero_weight_reviews_excluded():
    # w_i = 0 reviews must not shift S_trust at all
def test_all_zero_weights_returns_none():
    # Σw ≈ 0 must not divide by zero

# tests/test_features_*.py
def test_extractors_fit_on_train_only():
    # transform() must not mutate fitted state
def test_no_nan_in_output():
```

Use a small fixture corpus (200 reviews) checked into `tests/fixtures/` so tests run in seconds without touching real datasets.

---

## 10. Build order

Execute in order. Each phase ends with a gate. Report the gate result before moving on.

| Phase | Work | Gate |
|---|---|---|
| **0** | Scaffold repo, `pyproject.toml`, config loader, logging, CI stub, fixture corpus | `pytest` runs green on an empty suite; `python -m src.cli --help` works |
| **1** | Schema, loaders, normalisation, ingestion report | 10k+ reviews load into parquet, validated; ingestion report generated |
| **2** | Reviewer-disjoint three-way split | `test_no_reviewer_leakage` passes |
| **3** | Sentiment model + VADER/TextBlob baselines | Comparison table written; fine-tuned macro-F1 beats both baselines |
| **4** | Linguistic + behavioural extractors | Feature matrix builds, no NaN, unit tests pass |
| **5** | Temporal + relational extractors | Full matrix builds within a documented time budget; FAISS path verified on 50k rows |
| **6** | Credibility model: both branches + fusion + isotonic calibration | ROC-AUC, PR-AUC, ECE reported; reliability diagram saved |
| **7** | Aggregation + bootstrap | All aggregation unit tests pass |
| **8** | Contamination experiment | Δ increases monotonically with injection rate; curve plotted |
| **9** | Ablation study | Full ablation table populated |
| **10** | SHAP + narration | Explanation returned for any review ID |
| **11** | FastAPI, all endpoints | `test_api.py` green; `/report` returns valid JSON |
| **12** | React dashboard, four views | Builds clean; loads a real report end to end |
| **13** | Manual annotation, final figures, README | Everything in §2 checked off |

**If time runs short, descope in this order:** the optional GNN extension first, then perplexity scoring, then the network visualisation. **Never descope Phase 8** — the contamination experiment is the project's actual contribution.

---

## 11. Configuration

`config/config.yaml`:

```yaml
seed: 42

paths:
  raw:       data/raw
  interim:   data/interim
  processed: data/processed
  models:    models
  reports:   reports

data:
  categories: ["Electronics", "Home_and_Kitchen"]
  max_reviews: 200000
  min_body_tokens: 3

splits:
  train: 0.6
  calibration: 0.2
  test: 0.2
  strategy: reviewer_disjoint    # do not change without reading §7.3.4

models:
  sentiment_base: distilroberta-base
  credibility_text_base: distilroberta-base
  perplexity_model: distilgpt2
  embedding_model: sentence-transformers/all-MiniLM-L6-v2

credibility:
  lgbm:
    n_estimators: 500
    learning_rate: 0.05
    num_leaves: 31
  calibration: isotonic

relational:
  faiss_k: 50
  near_dup_threshold: 0.90
  coreview_min_shared: 3

aggregation:
  bootstrap_iterations: 1000
  min_reviews_for_confidence: 5
  hard_filter_threshold: 0.5

contamination:
  rates: [0.0, 0.05, 0.10, 0.20]
  seeds: [1, 2, 3, 4, 5]
```

Every random operation reads `seed` from here. Results must reproduce across runs.

---

## 12. Guardrails

1. **Never split by review.** Split by reviewer. See §7.3.4. This is the most likely source of impressive fake results.
2. **Never fit on non-training data.** Scalers, encoders, calibrators, vocabularies — training split only.
3. **Never concatenate text embeddings into the tabular matrix.** Late fusion at score level (§7.3.3).
4. **Never scrape live sites in the core pipeline.** Anti-bot measures will break the demo during evaluation. Datasets only; an optional scraper module may exist but nothing may depend on it.
5. **Never invent labels.** Weak labels stay marked weak in every table and caption.
6. **Never accuse.** The system outputs a statistical likelihood, not a finding of fraud. Anonymise seller and product IDs in all reported results; pseudonymise reviewer IDs.
7. **Never let a NaN through silently.** Assert before writing feature matrices; impute explicitly and document the strategy.
8. **Never skip a phase gate.** The evaluation is the contribution; it only holds if each stage is correct.

---

## 13. Common failure modes

| Symptom | Likely cause |
|---|---|
| Credibility AUC > 0.98 | Reviewer leakage across splits. Check §7.3.4 first, before believing the number. |
| Δ near zero at all contamination rates | Weights not varying — check calibration output range; isotonic may have collapsed to a constant |
| Relational features take hours | Full pairwise similarity instead of FAISS top-k; or global graph projection instead of neighbourhood-local |
| Text branch dominates fusion | Feature concatenation crept in somewhere; enforce two-input fusion |
| ECE high despite good AUC | Calibration fitted on training data instead of the calibration split |
| Sentiment barely beats VADER | Fine-tuning didn't converge, or weak rating→label mapping is too noisy; check the neutral class |
| Bootstrap intervals implausibly narrow | Resampling features instead of reviews |

---

## 14. Reference reading

These are the papers the thesis cites. Read at least the first four before Phase 6 — the feature design comes directly from them.

1. Jindal & Liu, "Opinion Spam and Analysis," WSDM 2008.
2. Ott, Choi, Cardie & Hancock, "Finding Deceptive Opinion Spam by Any Stretch of the Imagination," ACL 2011.
3. Mukherjee, Venkataraman, Liu & Glance, "What Yelp Fake Review Filter Might Be Doing?" ICWSM 2013.
4. Rayana & Akoglu, "Collective Opinion Spam Detection: Bridging Review Networks and Metadata," KDD 2015.
5. Dou et al., "Enhancing GNN-based Fraud Detectors against Camouflaged Fraudsters," CIKM 2020.
6. Salminen et al., "Creating and Detecting Fake Reviews of Online Products," JRCS 2022.
7. Niculescu-Mizil & Caruana, "Predicting Good Probabilities with Supervised Learning," ICML 2005.
8. Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions," NeurIPS 2017.

---

*Build spec v1.0 — companion to the project synopsis. Update this file as decisions change; it is the source of truth for the implementation.*

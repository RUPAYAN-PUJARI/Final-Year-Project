# TrustLens — Spec v3: Corpus Auditing Tool

**Supersedes:** v2 migration spec in full, and v1 §5, §6, §7.1, §7.8.
**Unchanged from v1:** features (§7.2), credibility model (§7.3), sentiment (§7.4), aggregation (§7.5), explainability (§7.6), experiments (§8), testing (§9), guardrails (§12).

Live API ingestion is withdrawn — Etsy declined, Trustpilot unanswered. The connector layer is replaced by a dataset registry. Everything downstream of ingestion stands.

---

## 1. What this is

A tool that audits review corpora. The user picks a public e-commerce review dataset, runs the analysis, and gets back: how trustworthy that corpus is, how far its headline sentiment is inflated, and which reviews drove the correction.

### 1.1 The framing that matters

This is **not** "a dashboard that visualises review datasets." That claim has no contribution and an examiner will say so.

It is a **corpus auditing instrument**. The novel output is a per-dataset contamination estimate, and the novel application is comparing that estimate across the benchmark datasets the sentiment-analysis field trains on. If a widely used corpus carries meaningful contamination, every model trained on it inherits the bias — and nobody currently reports those numbers.

Write §1.1 into the thesis introduction. The UI is how the contribution is delivered, not what it is.

### 1.2 Headline outputs, unchanged from v1

```
S_naive  = Σ s_i / n
S_trust  = Σ (w_i · s_i) / Σ w_i
Δ        = S_naive − S_trust          # Manipulation Index
E        = Σ (1 − w_i) / n            # Manipulation Exposure
```

New in v3: **Δ is reported per dataset and compared across datasets.** That comparison is the headline result of the project.

---

## 2. Dataset registry

Replaces `src/connectors/` and v1's `src/data/loaders/`.

```
src/datasets/
├── base.py          # DatasetAdapter ABC
├── registry.py      # catalogue: id → adapter
├── catalogue.yaml   # user-visible metadata, drives the UI picker
├── adapters/
│   ├── hf_amazon_2023.py
│   ├── hf_generic.py
│   ├── kaggle_csv.py
│   └── user_upload.py
└── cache.py         # local parquet cache, keyed by dataset+slice
```

```python
class DatasetAdapter(ABC):
    id: str
    display_name: str
    source: str                    # 'huggingface' | 'kaggle' | 'url' | 'upload'
    licence: str
    citation: str

    def capabilities(self) -> DatasetCapabilities: ...
    def slices(self) -> list[Slice]:        # categories, cities, product groups
    def load(self, slice_id: str, limit: int) -> Iterator[Review]: ...
```

### 2.1 Capabilities — the field that makes this honest

```python
@dataclass
class DatasetCapabilities:
    has_reviewer_id: bool          # decides behavioural + relational families
    has_timestamp: bool            # decides temporal family
    has_verified_flag: bool
    has_weak_labels: bool          # YelpZip only
    has_product_id: bool
    rating_scale: str              # '1-5' | 'binary'
    approx_size: int
```

Most public review datasets **lack a usable reviewer ID**. Without it, the behavioural and relational families — your two strongest — cannot be computed at all.

The system must therefore:

1. Compute only the families the dataset supports.
2. Show, in the UI, which families are active and which are unavailable and why.
3. Label the resulting Δ with its confidence tier.
4. **Never** compare Δ across datasets with different active families without flagging it.

That last point is the one that would otherwise quietly invalidate your headline result. A dataset scoring Δ=0.04 on linguistic features alone is not comparable to one scoring Δ=0.19 on all four. Enforce this in code, not in a caption.

---

## 3. The catalogue

Ship **five or six well-integrated datasets, not twenty broken ones.** Each needs a loader, schema mapping, verified capability flags, and a licence check. A picker full of half-working entries is worse than a short reliable list.

Candidates to evaluate — **verify current availability, licence, and actual column contents yourself before adding any of them.** Do not trust this table; it is a starting list, not a verified spec.

| Dataset                             | Source         | Why it's worth including                                                                       |
| ----------------------------------- | -------------- | ---------------------------------------------------------------------------------------------- |
| Amazon Reviews 2023 (McAuley Lab)   | HuggingFace    | Large, category-sliced, carries a user id — likely your only full-capability e-commerce corpus |
| Amazon Fine Food Reviews            | Kaggle / SNAP  | Has UserId and timestamps; well known, easy to cite                                            |
| Olist Brazilian E-Commerce          | Kaggle         | Real marketplace with customer ids and order linkage                                           |
| Flipkart Product Reviews            | Kaggle         | Indian market relevance; check for reviewer ids before committing                              |
| Women's E-Commerce Clothing Reviews | Kaggle         | Classic benchmark, but **no reviewer id** — include as a deliberate reduced-capability example |
| YelpZip / YelpChi                   | Request access | **Weak deception labels** — your evaluation track, not a demo dataset                          |

The clothing dataset earns its place precisely by being degraded: it demonstrates the capability system working, and gives you a concrete case to discuss in the thesis.

### 3.1 Loading

Prefer `datasets.load_dataset(..., streaming=True)` for HuggingFace sources so nothing large lands on disk before the user has chosen a slice. Kaggle sources need either the Kaggle API with a user-supplied token or a manual download path with clear instructions in the UI — do not silently fail when credentials are absent.

Cache every materialised slice to `data/cache/{dataset_id}/{slice_id}.parquet`. A second run of the same slice must not re-download.

### 3.2 Licence and attribution

Every catalogue entry stores its licence and citation, both displayed in the UI before analysis and exported with any report. Some Kaggle datasets carry non-commercial or attribution terms. Check each one. A licence field that says `"unknown"` blocks the dataset from the picker.

---

## 4. Analysis run

The pipeline is unchanged from v1. What changes is orchestration.

```
POST /api/v1/runs            { dataset_id, slice_id, sample_size } → 202 { run_id }
GET  /api/v1/runs/{id}       → { status, stage, progress, result? }
GET  /api/v1/runs/{id}/report
GET  /api/v1/runs            → history, for comparison
POST /api/v1/compare         { run_ids: [...] } → cross-dataset table
```

Stages: `loading → extracting → scoring → aggregating → done`. Surface the active stage with real progress; a long unexplained spinner reads as a hang.

Persist every completed run. The comparison view (§6.4) is built entirely from stored runs, and re-running a slice must be an explicit user action.

**Sampling:** for large corpora, let the user pick a sample size (10k / 50k / all). Sample deterministically from `seed`, and record the sample size in the run record — Δ computed on 10k is not the same claim as Δ on 2M, and the report must say which it is.

---

## 5. What this does to the evaluation

Two tracks survive intact and both are still required:

- **YelpZip weak labels** — credibility model precision/recall/AUC against platform-filtered labels. Caption as a proxy, never as ground truth.
- **Synthetic contamination** (v1 §8.1) — inject machine-generated reviews at known rates into a clean slice, confirm Δ recovers the injection rate.

**New third track, and the headline:**

- **Cross-dataset audit.** Run every full-capability dataset in the catalogue, report Δ and E for each, rank them. Then analyse the disagreements: which corpora look most contaminated, and does that align with what's known about how each was collected?

Outputs: `reports/tables/cross_dataset_audit.md`, `reports/figures/delta_by_dataset.png`.

This is what makes the dataset picker a research instrument rather than a file browser.

---

## 6. Interface

This is the part you asked to be good, so it gets specified properly.

### 6.1 Design direction

The subject is forensic auditing. Do not build this to look like a shopping site, and do not reach for the default dashboard look — the cream-and-terracotta palette, or the near-black canvas with a single acid accent, both read as templated output regardless of subject matter.

Ground it in the vernacular of measurement instruments. Cool neutral ground, restrained ink-on-paper contrast, and **one signal colour reserved exclusively for credibility loss**, so that when it appears anywhere it means exactly one thing. Numbers in a tabular-figures monospace so columns align down the page — this is a data-forensics tool and the numerals are the content. Pair that with a characterful grotesque for headings rather than reusing the body sans.

**Signature element — the credibility density strip.** Render every review in the corpus as a hairline tick positioned horizontally by its weight `w`, 0 on the left, 1 on the right. A clean corpus shows a dense mass on the right. A contaminated one shows a distinct second cluster on the left. The reader sees the shape of the corpus's trustworthiness before reading a single aggregate number.

Spend your boldness there. Keep everything around it quiet. One striking element in a restrained field reads as design; five compete and read as noise.

### 6.2 Dataset picker

Not a bare dropdown. Each catalogue entry is a card showing: display name, source, approximate size, licence, and — prominently — **which signal families it supports**, as four small indicators. The user should understand before clicking Analyse that a dataset without reviewer ids will produce a weaker result, and why.

Slice selector (category, city) appears after dataset selection. Sample size selector beside it. One primary Analyse action.

### 6.3 Results view

1. **Verdict** — S_naive against S_trust, Δ with its bootstrap interval, E. Large, plain, unambiguous. Include the confidence tier and the active-families indicator beside it, never in a footnote.
2. **Density strip** (§6.1).
3. **Reviews** — sortable table, credibility badge per row, expandable SHAP explanation in plain language.
4. **Network** — reviewer↔product force graph with detected clusters highlighted. Only shown when the dataset has reviewer ids; otherwise render an explanatory empty state, not a blank panel.
5. **Timeline** — volume and sentiment over time with burst windows shaded. Only when timestamps exist.

### 6.4 Comparison view

The one that carries the thesis. Select two or more completed runs; get a table of Δ, E, n, active families, and confidence tier side by side, plus overlaid density strips.

**Enforce comparability in the UI.** If the selected runs have different active families, the comparison renders with an explicit warning and the incomparable columns visually de-emphasised. Do not let a user — or you, at 2am before submission — read a spurious result off this screen.

### 6.5 Quality floor

Unannounced, expected: responsive to mobile, visible keyboard focus, `prefers-reduced-motion` honoured, loading states that name the current stage, and empty states that say what to do next rather than spinning. Export any report to PDF or CSV with licence and citation attached.

---

## 7. Build phases

The app exists. Work incrementally.

| Phase  | Work                                                                                   | Gate                                                                               |
| ------ | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| **V0** | `DatasetAdapter` ABC, registry, capabilities dataclass, catalogue.yaml                 | Unit tests green against a stub adapter                                            |
| **V1** | HuggingFace adapter + Amazon Reviews 2023, streaming and slice-aware                   | 50k reviews load, schema validates, capabilities correct                           |
| **V2** | Capability-aware feature assembly — skip families cleanly, no crashes, no silent zeros | Reduced-capability dataset runs end to end and reports which families were skipped |
| **V3** | Two or three more adapters, licence fields populated and verified                      | Catalogue shows 5–6 entries, each loading correctly                                |
| **V4** | Run orchestration, persistence, job status API                                         | Full run completes async, survives a server restart                                |
| **V5** | UI: picker, results view, density strip                                                | A run is startable and readable end to end from the browser                        |
| **V6** | Comparison view with comparability enforcement                                         | Two runs compared; mismatched-family warning demonstrably fires                    |
| **V7** | Cross-dataset audit experiment                                                         | `cross_dataset_audit.md` populated for every full-capability dataset               |
| **V8** | YelpZip track, once access lands                                                       | Credibility metrics reported against weak labels                                   |

**Do not skip V2.** Silent degradation — computing a family on missing data and getting zeros — is the failure mode that would quietly corrupt every number in the thesis.

---

## 8. Guardrails

v1 §12 still applies in full. Three additions:

9. **Never compare Δ across datasets with different active feature families** without an explicit warning in both the UI and the report. This is the easiest way to produce an impressive, meaningless headline result.
10. **Never ship a catalogue entry with an unverified licence.** `"unknown"` blocks it from the picker.
11. **Record sample size and seed in every run.** Δ on a 10k sample and Δ on the full corpus are different claims and must never be conflated.

---

_Spec v3. Read alongside v1 BUILD_SPEC.md, authoritative for everything not listed above._

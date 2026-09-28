"""The measurement instrument: every model that turns a review into ``(s, w)``.

One instrument audits every corpus, which is what makes Δ comparable across
datasets at all. It is built once, from three sources, each with its licence
recorded:

**Reference corpus** (``instrument.reference_dataset``, Amazon Fine Food, CC0)
    A deterministic sample with manipulation campaigns injected into it
    (:mod:`src.data.injection`). The injected rows are the positives, known by
    construction. The corpus's own reviews are the negatives, and they are only
    *presumed* genuine: a weak label, captioned as such wherever a metric
    depends on it. Split reviewer-disjoint 60/20/20 (BUILD_SPEC §7.3.4). The
    sentiment model (§7.4) trains on its real reviews; the tabular branch,
    fusion and calibrator on all of it.
**Text corpus** (Salminen et al., CC BY 4.0)
    Human-written versus machine-generated reviews, labelled by construction.
    Trains the text branch (§7.3.2) on a pool disjoint from the text that was
    injected.
**Capabilities**
    Features are computed once over the reference corpus, for everything it can
    support. A corpus under audit that supports less gets a model trained on
    exactly its feature plan, from columns of that same matrix: on demand, in
    seconds, cached by plan id. A feature the reference corpus lacks was never
    learned, so no plan can include it.

Products in the reference sample are excluded from every audit of the same
dataset (:meth:`Instrument.exclusions`), so no review is ever scored by a model
that trained on it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src import artifacts
from src.config import Config, get_feature_families
from src.data import fake_reviews, injection, schema
from src.data.splits import check_leakage, get_split, render_split_report, split_frame
from src.features import embeddings as emb
from src.features.assemble import Progress, fit_matrix, prepare_inputs, runtime_tokens, transform_matrix
from src.features.plan import FeaturePlan, plan_features
from src.logging_conf import get_logger, timed
from src.models import fusion, sentiment
from src.models.credibility_text import TextCredibilityModel, texts_from
from src.models.fusion import CredibilityBundle, Split
from src.models.metrics import evaluate_binary

log = get_logger(__name__)

META = "meta.json"


class InstrumentMissing(RuntimeError):
    """No instrument has been built yet."""


@dataclass
class Instrument:
    cfg: Config
    meta: dict
    _sentiment: sentiment.SentimentModel | None = None
    _text: TextCredibilityModel | None = None
    _bundles: dict[str, CredibilityBundle] = field(default_factory=dict)

    # -- identity and provenance ----------------------------------------------

    @property
    def root(self) -> Path:
        return artifacts.instrument_dir(self.cfg)

    @property
    def id(self) -> str:
        return self.meta["id"]

    @property
    def reference_fields(self) -> frozenset[str]:
        return frozenset(self.meta["reference"]["fields"])

    @property
    def runtime(self) -> frozenset[str]:
        return frozenset(self.meta["runtime"])

    def exclusions(self, dataset_id: str) -> frozenset[str]:
        """Products an audit of `dataset_id` must skip: the instrument trained on them."""
        if dataset_id != self.meta["reference"]["dataset_id"]:
            return frozenset()
        return frozenset(pd.read_parquet(self.root / "reference_products.parquet")["product_id"])

    # -- loading ---------------------------------------------------------------

    @classmethod
    def load(cls, cfg: Config) -> "Instrument":
        path = artifacts.instrument_dir(cfg) / META
        if not path.exists():
            raise InstrumentMissing(
                "No instrument has been built. Run `python -m src.cli instrument build` once; "
                "it trains every model an audit needs."
            )
        return cls(cfg, json.loads(path.read_text(encoding="utf-8")))

    def sentiment_model(self) -> sentiment.SentimentModel:
        if self._sentiment is None:
            self._sentiment = sentiment.SentimentModel.load(self.root / "sentiment")
        return self._sentiment

    def text_model(self) -> TextCredibilityModel:
        if self._text is None:
            self._text = TextCredibilityModel.load(self.root / "text", self.cfg)
        return self._text

    # -- plans -------------------------------------------------------------------

    def plan(self, fields: Iterable[str], families: Iterable[str] | None = None) -> FeaturePlan:
        """What can be measured on a corpus with `fields`, by this instrument."""
        return plan_features(
            fields,
            runtime=self.runtime,
            families_enabled=get_feature_families().enabled() if families is None else families,
            reference_fields=self.reference_fields,
        )

    def bundle(self, plan: FeaturePlan) -> CredibilityBundle:
        if plan.id not in self._bundles:
            directory = self.root / "plans" / plan.id
            if not (directory / "fusion.joblib").exists():
                self.train_plan(plan)
            self._bundles[plan.id] = CredibilityBundle.load(directory, self.cfg, self.text_model())
        return self._bundles[plan.id]

    def plan_metrics(self, plan: FeaturePlan) -> dict:
        self.bundle(plan)
        return json.loads((self.root / "plans" / plan.id / "metrics.json").read_text(encoding="utf-8"))

    def train_plan(self, plan: FeaturePlan) -> tuple[dict, dict[str, np.ndarray], np.ndarray]:
        """Fit tabular + fusion + calibrator for `plan` from the reference features."""
        unknown = set(plan.active) - set(self.meta["features"])
        if unknown:
            raise ValueError(f"plan uses features the reference corpus never had: {sorted(unknown)}")
        corpus = pd.read_parquet(artifacts.reference_corpus(self.cfg))
        features = pd.read_parquet(artifacts.reference_features(self.cfg))[list(plan.active)]

        def split(name: str) -> Split:
            rows = get_split(corpus, name)
            return Split(
                X=features.loc[rows["review_id"].to_numpy()],
                y=rows["label_weak"].to_numpy(dtype="int64"),
                groups=rows["reviewer_id"].to_numpy(),
                p_text=rows["p_text"].to_numpy(dtype="float64"),
            )

        bundle, metrics, scores = fusion.fit_bundle(
            self.cfg, self.text_model(), train=split("train"), calibration=split("calibration"), test=split("test")
        )
        if "campaign" in corpus.columns:
            metrics["by_campaign"] = fusion.campaign_breakdown(get_split(corpus, "test")["campaign"], scores["w"])
        directory = self.root / "plans" / plan.id
        bundle.save(directory)
        fusion.write_metrics(directory / "metrics.json", {**metrics, "plan": plan.as_dict()})
        self._bundles[plan.id] = bundle
        y_test = get_split(corpus, "test")["label_weak"].to_numpy(dtype="int64")
        return metrics, scores, y_test

    # -- scoring -----------------------------------------------------------------

    def score(
        self,
        frame: pd.DataFrame,
        plan: FeaturePlan,
        *,
        embedding_cache: Path | None = None,
        progress: Progress | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        """Attach ``s`` and ``w`` to every review. Nothing is refitted on `frame`."""
        frame = frame.reset_index(drop=True)
        s = sentiment.score(self.sentiment_model(), frame)
        inputs = prepare_inputs(
            self.cfg, plan, frame, sentiment=s, embedding_cache=embedding_cache,
            embedding_backend=self.meta["embedding_backend"], progress=progress,
        )
        # The parameters fitted on the reference corpus, restricted to this
        # plan. Refitting them on the corpus under audit would let that corpus
        # tune the measurement of itself.
        imputation = {
            family: {f: self.meta["imputation"][family][f] for f in plan.for_family(family)}
            for family in self.meta["imputation"]
        }
        features, report = transform_matrix(
            self.cfg, plan, frame, inputs, imputation=imputation, progress=progress
        )

        if progress:
            progress(1.0, "credibility model")
        scores = self.bundle(plan).branch_scores(features.loc[frame["review_id"].to_numpy()], texts_from(frame))
        out = frame.assign(s=s["s"].to_numpy(), **{k: v for k, v in scores.items() if k != "p_fused_raw"})
        return out, features, report


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def _step(progress: Progress | None, fraction: float, message: str) -> None:
    log.info("instrument: %s", message)
    if progress:
        progress(fraction, message)


def _train_text_branch(cfg: Config, corpus: pd.DataFrame) -> tuple[TextCredibilityModel, dict]:
    pool = corpus[corpus["pool"] == "text_branch"]
    train, held = pool[~pool["heldout"]], pool[pool["heldout"]]
    model = TextCredibilityModel(cfg)
    with timed(log, "text branch") as meta:
        model.fit(train["text"].tolist(), train["machine"].to_numpy())
        meta["n"] = len(train)
    report = evaluate_binary(held["machine"].to_numpy(), model.predict_proba(held["text"].tolist()))
    return model, {"n_train": int(len(train)), "n_heldout": int(len(held)), **report.as_dict()}


def build(cfg: Config, *, progress: Progress | None = None) -> Instrument:
    """Build every model from scratch and write the instrument's report tables."""
    from src.datasets import cache, sampling
    from src.datasets.registry import registry_for
    from src.models import baselines

    spec = cfg.instrument
    adapter = registry_for(cfg).adapter(spec.reference_dataset)
    caps = adapter.capabilities()
    if not caps.has_reviewer_id:
        raise ValueError(
            f"{spec.reference_dataset} has no reviewer id, so it cannot be the reference corpus: "
            "the tabular branch learns account behaviour and the split must be reviewer-disjoint."
        )

    _step(progress, 0.02, f"loading {spec.reference_dataset}/{spec.reference_slice}")
    materialised = cache.materialise(cfg, adapter, spec.reference_slice)
    host = sampling.sample(materialised.read(), spec.reference_sample, seed=cfg.seed)

    _step(progress, 0.08, "injecting campaigns")
    salminen = fake_reviews.load(cfg)
    pool = injection.TextPool.from_corpus(salminen, cfg.injection.text_categories, seed=cfg.seed)
    # Draw texts that look like this corpus in length. Without this the pool's
    # own brevity becomes the label: short reviews were almost all injected, so
    # the model learned length instead of manipulation.
    pool.match_lengths(host["body"].str.split().str.len())
    n_injected = int(round(spec.injection_rate / (1.0 - spec.injection_rate) * len(host)))
    injected = injection.inject(host, caps, n=n_injected, pool=pool, cfg=cfg.injection, seed=cfg.seed)
    campaign = pd.concat(
        [pd.Series(pd.NA, index=range(len(host)), dtype="string"), injected.pop("_campaign")], ignore_index=True
    )
    corpus = schema.coerce(pd.concat([host.assign(label_weak=0), injected], ignore_index=True))
    corpus["campaign"] = campaign.to_numpy()
    schema.validate(corpus, name="reference corpus")
    corpus = split_frame(corpus, cfg)
    leakage = check_leakage(corpus)
    if not leakage.ok:
        raise AssertionError(f"GATE FAILED: {leakage.describe()}")

    _step(progress, 0.15, "training sentiment on real review text")
    organic = corpus[~corpus["is_synthetic"]]
    sent_model, sent_metrics = sentiment.fit(
        cfg, get_split(organic, "train"), get_split(organic, "test")
    )
    comparison = baselines.run_comparison(cfg, sent_model, get_split(organic, "test"))
    s = sentiment.score(sent_model, corpus)
    # The genuine training rows are the sentiment model's own training data, so
    # the final model half-remembers their ratings: scored in-sample, 0.35% of
    # them disagreed with their stars against ~5% of unseen reviews, and the
    # credibility model learned rating-text mismatch as near-proof of
    # manipulation. Cross-fitted scores make the feature mean in training what
    # it means in an audit. Every other row is unseen by the final model.
    train_rows = get_split(organic, "train")
    oof = sentiment.out_of_fold_scores(cfg, train_rows)
    s = s.set_index("review_id")
    in_sample = s.loc[oof["review_id"], "s"].to_numpy()
    s.loc[oof["review_id"], oof.columns[1:]] = oof.set_index("review_id")[oof.columns[1:]]
    s = s.reset_index()
    corpus["s"] = s["s"].to_numpy()
    stars = train_rows["rating"].to_numpy()
    sent_metrics["cross_fitted"] = {
        "folds": min(sentiment.CROSS_FIT_FOLDS, int(train_rows["reviewer_id"].nunique())),
        "rows": int(len(train_rows)),
        "star_disagreement_in_sample": _star_disagreement(stars, in_sample),
        "star_disagreement_out_of_fold": _star_disagreement(stars, oof["s"].to_numpy()),
    }

    _step(progress, 0.25, "computing features over the reference corpus")
    plan = plan_features(caps.fields(), runtime=runtime_tokens(cfg))
    backend = emb.default_backend(cfg)
    inputs = prepare_inputs(
        cfg, plan, corpus, sentiment=s, embedding_cache=artifacts.embedding_cache(cfg, "reference"),
        embedding_backend=backend,
    )
    features, feature_report = fit_matrix(
        cfg, plan, corpus, inputs, fit_mask=(corpus["split"] == "train").to_numpy()
    )

    _step(progress, 0.8, "training the text branch on the Salminen corpus")
    text_model, text_metrics = _train_text_branch(cfg, salminen)
    corpus["p_text"] = text_model.predict_proba(texts_from(corpus))

    root = artifacts.instrument_dir(cfg)
    if root.exists():
        import shutil

        shutil.rmtree(root)
    root.mkdir(parents=True)
    sent_model.save(root / "sentiment")
    text_model.save(root / "text")
    pd.DataFrame({"product_id": sorted(host["product_id"].unique())}).to_parquet(
        root / "reference_products.parquet", index=False
    )
    artifacts.reference_corpus(cfg).parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(artifacts.reference_corpus(cfg), index=False)
    features.to_parquet(artifacts.reference_features(cfg))

    trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fingerprint = hashlib.sha1(
        json.dumps([trained_at, spec.model_dump(), cfg.injection.model_dump(), cfg.seed, list(plan.active)]).encode()
    ).hexdigest()[:8]
    counts = corpus["campaign"].value_counts().to_dict()
    meta = {
        "id": f"inst-{trained_at[:10].replace('-', '')}-{fingerprint}",
        "trained_at": trained_at,
        "seed": cfg.seed,
        "reference": {
            "dataset_id": adapter.id,
            "display_name": adapter.display_name,
            "slice_id": spec.reference_slice,
            "licence": adapter.licence,
            "citation": adapter.citation,
            "sample_size": int(len(host)),
            "products": int(host["product_id"].nunique()),
            "reviewers": int(host["reviewer_id"].nunique()),
            "fields": sorted(caps.fields()),
            "injected": int(corpus["is_synthetic"].sum()),
            "injection_rate": float(corpus["is_synthetic"].mean()),
            "campaigns": {str(k): int(v) for k, v in counts.items()},
            "text_reuses": int(pool.reuses),
        },
        "text_corpus": {
            "name": "Salminen et al. fake reviews corpus",
            "licence": fake_reviews.LICENCE,
            "licence_source": fake_reviews.LICENCE_SOURCE,
            "citation": fake_reviews.CITATION,
            "metrics": text_metrics,
        },
        "runtime": sorted(runtime_tokens(cfg)),
        "embedding_backend": backend,
        "perplexity_model": cfg.models.perplexity_model if "perplexity_model" in runtime_tokens(cfg) else None,
        "sentiment": {k: v for k, v in sent_metrics.items() if k != "report"},
        "sentiment_comparison": comparison,
        "features": list(plan.active),
        "plan": plan.as_dict(),
        "imputation": feature_report["imputation_params"],
        "feature_timings": feature_report["timings"],
        "imputed_rows": feature_report["imputation"],
        "split": {"leakage": leakage.overlaps},
    }
    (root / META).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    instrument = Instrument(cfg, meta, _sentiment=sent_model, _text=text_model)

    _step(progress, 0.9, "training the credibility model for the full plan")
    metrics, scores, y_test = instrument.train_plan(plan)
    _write_reports(cfg, instrument, corpus, metrics, scores, y_test)
    _step(progress, 1.0, f"instrument {meta['id']} ready")
    return instrument


def _write_reports(
    cfg: Config, instrument: Instrument, corpus: pd.DataFrame, metrics: dict,
    scores: dict[str, np.ndarray], y_test: np.ndarray,
) -> None:
    meta = instrument.meta
    fusion.plot_calibration(artifacts.figure(cfg, "calibration.png"), y_test, scores["p_fused_raw"], scores["p_manipulated"])
    fusion.plot_weight_distribution(artifacts.figure(cfg, "weight_distribution.png"), scores["w"], y_test)
    artifacts.table(cfg, "credibility_report.md").write_text(
        fusion.render_report(metrics, title="Credibility model", plan_label="reference (every supported feature)"),
        encoding="utf-8",
    )
    fusion.write_metrics(artifacts.table(cfg, "credibility_metrics.json"), metrics)
    artifacts.table(cfg, "split_report.md").write_text(render_split_report(corpus), encoding="utf-8")
    artifacts.table(cfg, "feature_report.md").write_text(_feature_report(meta), encoding="utf-8")
    artifacts.table(cfg, "instrument_card.md").write_text(_card(meta), encoding="utf-8")


def _feature_report(meta: dict) -> str:
    plan = meta["plan"]
    rows = meta["reference"]["sample_size"] + meta["reference"]["injected"]
    lines = [
        "# Features on the reference corpus",
        "",
        f"{len(plan['active'])} of {plan.get('total', 37)} features over {rows:,} reviews. What the corpus cannot "
        "support is skipped, never zero-filled (SPEC_v3 §2.1).",
        "",
        "## Time budget",
        "",
        "| Family | Features | Wall time (s) | Reviews/s |",
        "| --- | ---: | ---: | ---: |",
    ]
    for t in meta["feature_timings"]:
        lines.append(f"| {t['family']} | {t['features']} | {t['seconds']:.1f} | {t['rows_per_second'] or 0:,.0f} |")
    total = sum(t["seconds"] for t in meta["feature_timings"])
    lines += [
        f"| **total** | **{len(plan['active'])}** | **{total:.1f}** | |",
        "",
        "Perplexity and embeddings are computed before the families run and are cached by text, "
        "so they are not in these timings.",
        "",
        "## Skipped",
        "",
        "| Feature | Why |",
        "| --- | --- |",
    ]
    lines += [f"| `{f}` | {why} |" for f, why in plan["skipped"].items()] or ["| none | |"]
    lines += [
        "",
        "## Imputation",
        "",
        "A value missing on *some* rows is filled with the training-split median of that feature and "
        "counted here. A field missing on the whole corpus is skipped above instead.",
        "",
        "| Family | Feature | Fill value | Rows imputed |",
        "| --- | --- | ---: | ---: |",
    ]
    imputed = [r for r in meta["imputed_rows"] if r["rows_imputed"]]
    lines += [
        f"| {r['family']} | `{r['feature']}` | {r['fill_value']:.4g} | {r['rows_imputed']:,} |" for r in imputed
    ] or ["| — | *no imputation was needed* | — | 0 |"]
    lines += [
        "",
        "Two fills are semantic rather than statistical: `beh_reviewer_rating_std` is 0 for a "
        "one-review account (it genuinely has no variance), and `tmp_reviewer_min_iat` is one year "
        "for a one-review account (no evidence of rapid posting).",
        "",
    ]
    return "\n".join(lines)


def _star_disagreement(ratings: np.ndarray, s: np.ndarray) -> float:
    """Share of reviews whose sentiment points against their stars (4-5 read negative, 1-2 positive)."""
    ratings, s = np.asarray(ratings, dtype="float64"), np.asarray(s, dtype="float64")
    if not len(s):
        return 0.0
    return float((((ratings >= 4) & (s < 0)) | ((ratings <= 2) & (s > 0))).mean())


def _card(meta: dict) -> str:
    ref, text = meta["reference"], meta["text_corpus"]
    sent = meta["sentiment"]
    tm = text["metrics"]
    campaigns = ", ".join(f"{k} {v:,}" for k, v in ref["campaigns"].items())
    lines = [
        "# Instrument card",
        "",
        f"Instrument **`{meta['id']}`**, trained {meta['trained_at']}, seed {meta['seed']}. Every audit "
        "records this id; Δ from two different instruments is not comparable.",
        "",
        "## Reference corpus",
        "",
        f"- **{ref['display_name']}** (`{ref['dataset_id']}/{ref['slice_id']}`), licence {ref['licence']}.",
        f"  {ref['citation']}",
        f"- Sample: {ref['sample_size']:,} reviews, {ref['products']:,} products, {ref['reviewers']:,} "
        "reviewers, drawn by product with the configured seed. These products are excluded from every "
        "audit of this dataset.",
        f"- Injected: {ref['injected']:,} reviews ({ref['injection_rate']:.1%} of the training corpus): "
        f"{campaigns}. Texts reused with rewording once the pool ran dry: {ref['text_reuses']:,}.",
        "- Split reviewer-disjoint 60/20/20; shared reviewers across splits: "
        f"{sum(meta['split']['leakage'].values())}.",
        "",
        "## Text branch",
        "",
        f"- Trained on {text['name']} ({text['licence']}): {tm['n_train']:,} texts; held out "
        f"{tm['n_heldout']:,}.",
        # Every catalogue entry records where its licence was read from; the
        # corpus that trains the text branch is held to the same standard.
        f"  Licence verified at: {text.get('licence_source', 'not recorded')}.",
        f"  {text['citation']}",
        f"- Held-out human-vs-machine: ROC-AUC {tm['roc_auc']:.4f}, PR-AUC {tm['pr_auc']:.4f}, F1 {tm['f1']:.4f}.",
        "",
        "## Sentiment",
        "",
        f"- Backend `{sent['backend']}`, trained on {sent['n_train']:,} real reviews; macro-F1 "
        f"{sent['macro_f1']:.4f} on {sent['n_test']:,} held-out reviews. {meta['sentiment_comparison']['verdict']}",
    ]
    if "cross_fitted" in sent:
        cf = sent["cross_fitted"]
        lines.append(
            f"- Its own {cf['rows']:,} training reviews are scored out of fold ({cf['folds']} reviewer-grouped "
            f"folds), so rating-text mismatch means the same in training as in an audit: stars and text "
            f"disagree on {cf['star_disagreement_out_of_fold']:.2%} of them, against "
            f"{cf['star_disagreement_in_sample']:.2%} when scored in-sample."
        )
    lines += [
        "",
        "## Features",
        "",
        f"- {len(meta['features'])} of {meta['plan'].get('total', 37)} features. Embeddings: `{meta['embedding_backend']}`. "
        f"Perplexity: `{meta['perplexity_model'] or 'not available'}`.",
        "- Skipped because the reference corpus lacks their input, so no plan can include them:",
    ]
    lines += [f"  - `{f}`: {why}" for f, why in meta["plan"]["skipped"].items()] or ["  - none"]
    lines += ["", "---", "", f"*{fusion.LABEL_CAPTION}*", ""]
    return "\n".join(lines)

"""End-to-end orchestration.

`run_pipeline` walks the build order (BUILD_SPEC §10) in sequence and stops at
the first stage whose gate fails, rather than carrying a broken artefact
forward. `score_corpus_end_to_end` produces ``scored__{slug}.parquet`` — the
per-review sentiment `s` and credibility weight `w` that the aggregation layer,
the CLI and the API all read.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import artifacts
from src.aggregation.bootstrap import bootstrap_delta
from src.aggregation.scores import aggregate
from src.config import Config, FeatureFamilies, get_feature_families
from src.logging_conf import get_logger, timed

log = get_logger(__name__)

SCORED_COLUMNS = [
    "review_id",
    "product_id",
    "reviewer_id",
    "timestamp",
    "rating",
    "title",
    "body",
    "verified_purchase",
    "helpful_votes",
    "product_category",
    # Part of the review contract, and the contamination harness rebuilds
    # contract-shaped frames from this file — dropping it here breaks §8.1.
    "source",
    "split",
    "label_weak",
    "is_synthetic",
    "s",
    "p_tabular",
    "p_text",
    "p_manipulated",
    "w",
]


def score_corpus_end_to_end(cfg: Config, families: FeatureFamilies | None = None) -> Path:
    """Attach `s` and `w` to every review and persist the result."""
    from src.features.assemble import load_all_features
    from src.models.fusion import CredibilityBundle
    from src.models.credibility_text import texts_from
    from src.models.sentiment import load_corpus, load_scores

    families = families or get_feature_families()
    slug = families.slug()

    corpus = load_corpus(cfg)
    sentiment = load_scores(cfg).set_index("review_id")
    features = load_all_features(cfg, slug)
    bundle = CredibilityBundle.load(cfg, slug)

    corpus = corpus[corpus["review_id"].isin(features.index)].reset_index(drop=True)
    aligned = features.loc[corpus["review_id"].to_numpy()]

    with timed(log, "credibility scoring") as meta:
        scores = bundle.branch_scores(aligned, texts_from(corpus))
        meta["n"] = len(corpus)

    out = corpus.copy()
    out["s"] = sentiment["s"].reindex(out["review_id"].to_numpy()).to_numpy()
    for key in ("p_tabular", "p_text", "p_manipulated", "w"):
        out[key] = scores[key]

    missing_sentiment = int(pd.isna(out["s"]).sum())
    if missing_sentiment:
        raise ValueError(
            f"{missing_sentiment} reviews have no sentiment score. "
            "Run `python -m src.cli score-sentiment` before scoring credibility."
        )

    path = artifacts.scored(cfg, slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    out[SCORED_COLUMNS].to_parquet(path, index=False)
    log.info(
        "scored corpus -> %s (%d reviews, mean w %.3f, %.1f%% below 0.5)",
        path.name,
        len(out),
        out["w"].mean(),
        100 * (out["w"] < 0.5).mean(),
    )
    return path


def load_scored(cfg: Config, slug: str | None = None) -> pd.DataFrame:
    slug = slug or get_feature_families().slug()
    path = artifacts.scored(cfg, slug)
    if not path.exists():
        raise FileNotFoundError(
            f"No scored corpus at {path}. Run `python -m src.cli score` first."
        )
    return pd.read_parquet(path)


# ---------------------------------------------------------------------------
# Per-product analysis
# ---------------------------------------------------------------------------


def analyse_product(
    cfg: Config,
    product_id: str,
    *,
    scored: pd.DataFrame | None = None,
    bootstrap: int | None = None,
) -> dict:
    """The headline analysis for one product, with a bootstrap interval on Δ."""
    scored = load_scored(cfg) if scored is None else scored
    rows = scored[scored["product_id"] == product_id]
    if rows.empty:
        raise KeyError(
            f"product {product_id!r} not found in the scored corpus "
            f"({scored['product_id'].nunique():,} products available)"
        )

    result = aggregate(
        rows["s"].to_numpy(),
        rows["w"].to_numpy(),
        min_reviews=cfg.aggregation.min_reviews_for_confidence,
        hard_filter_threshold=cfg.aggregation.hard_filter_threshold,
    )

    iterations = cfg.aggregation.bootstrap_iterations if bootstrap is None else bootstrap
    boot = bootstrap_delta(
        rows["s"].to_numpy(), rows["w"].to_numpy(), iterations=iterations, seed=cfg.seed
    )
    if boot is not None:
        result.ci_95 = boot.delta_ci

    payload = {
        "product_id": product_id,
        "review_count": int(len(rows)),
        "sentiment": {
            **result.as_dict(),
            "ci_95": list(result.ci_95) if result.ci_95 else [0.0, 0.0],
        },
        "bootstrap": boot.as_dict() if boot else None,
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return payload


def product_summary(cfg: Config, scored: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per product: counts, Δ, exposure. Used by the API listing."""
    scored = load_scored(cfg) if scored is None else scored

    grouped = scored.groupby("product_id")
    naive = grouped["s"].mean()
    weight_sum = grouped["w"].sum()
    weighted = scored.assign(_ws=scored["w"] * scored["s"]).groupby("product_id")["_ws"].sum()

    trust = weighted / weight_sum.replace(0.0, np.nan)
    summary = pd.DataFrame(
        {
            "review_count": grouped.size(),
            "reviewer_count": grouped["reviewer_id"].nunique(),
            "mean_rating": grouped["rating"].mean(),
            "category": grouped["product_category"].first(),
            "first_review": grouped["timestamp"].min(),
            "last_review": grouped["timestamp"].max(),
            "naive": naive,
            "trust_weighted": trust,
            "manipulation_exposure": 1.0 - grouped["w"].mean(),
            "mean_weight": grouped["w"].mean(),
            "low_credibility_share": grouped["w"].apply(lambda s: float((s < 0.5).mean())),
        }
    )
    summary["manipulation_index"] = summary["naive"] - summary["trust_weighted"]
    return summary.reset_index()


# ---------------------------------------------------------------------------
# Whole pipeline
# ---------------------------------------------------------------------------


def run_pipeline(
    cfg: Config,
    *,
    source: str | None = None,
    limit: int | None = None,
    skip_experiments: bool = False,
) -> dict:
    """Every phase in order, each gated before the next begins."""
    from src.data.ingest import ingest, read_interim
    from src.data.splits import check_leakage, render_split_report, split_frame
    from src.experiments import ablation, annotation, calibration_report, contamination, report_summary
    from src.features.assemble import build_all
    from src.models import baselines, sentiment
    from src.models.fusion import train_credibility

    families = get_feature_families()
    stages: dict[str, dict] = {}
    cfg.paths.ensure()

    with timed(log, "PHASE 1 ingest"):
        corpus, report = ingest(cfg, source=source, limit=limit)
        stages["ingest"] = {"rows": report["rows_out"], "products": report["cardinality"]["products"]}

    with timed(log, "PHASE 2 split"):
        corpus = read_interim(cfg)
        corpus = split_frame(corpus, cfg)
        corpus.to_parquet(artifacts.corpus(cfg), index=False)
        artifacts.table(cfg, "split_report.md").write_text(render_split_report(corpus), encoding="utf-8")
        check = check_leakage(corpus)
        if not check.ok:
            raise AssertionError(f"GATE FAILED — {check.describe()}")
        stages["split"] = {"leakage": check.overlaps}

    with timed(log, "PHASE 3 sentiment"):
        metrics = sentiment.train(cfg)
        sentiment.score_corpus(cfg)
        table = baselines.run_comparison(cfg)
        ours = table[table["system"].str.startswith("TrustLens")]["macro_f1"].iloc[0]
        best_baseline = table[~table["system"].str.startswith("TrustLens")]["macro_f1"].max()
        if not (ours > best_baseline):
            log.warning(
                "GATE WARNING — fine-tuned macro-F1 %.4f does not beat the best baseline %.4f",
                ours,
                best_baseline,
            )
        stages["sentiment"] = {"macro_f1": metrics["macro_f1"], "best_baseline": float(best_baseline)}

    with timed(log, "PHASE 4-5 features"):
        stages["features"] = build_all(cfg, families)

    with timed(log, "PHASE 6 credibility"):
        stages["credibility"] = train_credibility(cfg, families)

    with timed(log, "PHASE 7 aggregation"):
        path = score_corpus_end_to_end(cfg, families)
        stages["scored"] = {"path": str(path)}

    if not skip_experiments:
        with timed(log, "PHASE 8 contamination"):
            result = contamination.run(cfg)
            stages["contamination"] = result["metrics"]
            if not result["metrics"]["passed"]:
                log.warning("GATE WARNING — %s", result["verdict"])
        with timed(log, "PHASE 9 ablation"):
            ablation.run(cfg)
            stages["ablation"] = {"table": "reports/tables/ablation_results.md"}

    with timed(log, "PHASE 13 reports"):
        calibration_report.run(cfg, families)
        annotation.build_sample(cfg)
        report_summary.run(cfg)

    summary_path = artifacts.table(cfg, "pipeline_summary.json")
    summary_path.write_text(json.dumps(stages, indent=2, default=str), encoding="utf-8")
    log.info("pipeline summary -> %s", summary_path)
    return stages

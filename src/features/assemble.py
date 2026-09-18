"""Feature matrix assembly (BUILD_SPEC §7.2.5).

Reads ``config/features.yaml``, runs the enabled families once over the whole
corpus, and writes one parquet per split indexed by ``review_id``. The ablation
study (§8.2) works purely by flipping those flags and re-running — no code path
knows which configuration it is in.

Guarantees before anything is written:

* no NaN and no infinities — asserted, not hoped for;
* every imputed value is recorded with its fill value and row count in
  ``reports/tables/feature_imputation.md``;
* per-family wall time is recorded in ``reports/tables/feature_time_budget.md``,
  which is the documented time budget Phase 5's gate asks for.
"""

from __future__ import annotations

import json
import time
from typing import Iterable

import numpy as np
import pandas as pd

from src import artifacts
from src.config import Config, FeatureFamilies
from src.data.splits import SPLITS
from src.features.base import FeatureExtractor
from src.features.behavioural import BehaviouralExtractor
from src.features.linguistic import LinguisticExtractor
from src.features.relational import RelationalExtractor
from src.features.temporal import TemporalExtractor
from src.logging_conf import get_logger

log = get_logger(__name__)

#: Families that need review embeddings.
NEEDS_EMBEDDINGS = {"behavioural", "relational"}


def build_extractors(
    cfg: Config,
    families: FeatureFamilies,
    *,
    embeddings: np.ndarray | None = None,
    embedding_ids: pd.Index | None = None,
    perplexity_cache: pd.DataFrame | None = None,
    sentiment: pd.DataFrame | None = None,
) -> list[FeatureExtractor]:
    extractors: list[FeatureExtractor] = []
    if families.linguistic:
        extractors.append(
            LinguisticExtractor(cfg, perplexity_cache=perplexity_cache, sentiment=sentiment)
        )
    if families.behavioural:
        extractors.append(BehaviouralExtractor(cfg, embeddings=embeddings, embedding_ids=embedding_ids))
    if families.temporal:
        extractors.append(TemporalExtractor(cfg))
    if families.relational:
        extractors.append(RelationalExtractor(cfg, embeddings=embeddings, embedding_ids=embedding_ids))
    return extractors


def feature_names(cfg: Config, families: FeatureFamilies) -> list[str]:
    names: list[str] = []
    for extractor in build_extractors(cfg, families):
        names.extend(extractor.feature_names)
    return names


def build_matrix(
    cfg: Config,
    families: FeatureFamilies,
    corpus: pd.DataFrame,
    *,
    sentiment: pd.DataFrame | None = None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the enabled families over `corpus`.

    Returns ``(features, timings)``; `features` is indexed by ``review_id``.
    """
    corpus = corpus.reset_index(drop=True)
    if "split" not in corpus.columns:
        raise KeyError("corpus must carry a `split` column; run `python -m src.cli split` first")
    train_mask = (corpus["split"] == "train").to_numpy()
    if not train_mask.any():
        raise ValueError("corpus contains no training rows; imputation parameters cannot be fitted")

    embeddings = embedding_ids = None
    if any(getattr(families, f) for f in NEEDS_EMBEDDINGS):
        from src.features import embeddings as emb

        embeddings, embedding_ids = emb.compute(cfg, corpus, use_cache=use_cache)

    perplexity_cache = None
    if families.linguistic and cfg.features.use_perplexity:
        from src.features import perplexity as pp

        if pp.available():
            perplexity_cache = pp.build_cache(cfg, corpus)
        else:
            log.warning("perplexity requested but torch/transformers unavailable; features will be imputed")

    extractors = build_extractors(
        cfg,
        families,
        embeddings=embeddings,
        embedding_ids=embedding_ids,
        perplexity_cache=perplexity_cache,
        sentiment=sentiment,
    )

    blocks: list[pd.DataFrame] = []
    timings: list[dict] = []
    for extractor in extractors:
        started = time.perf_counter()
        block = extractor.fit_transform_corpus(corpus, train_mask)
        elapsed = time.perf_counter() - started
        blocks.append(block)
        timings.append(
            {
                "family": extractor.family,
                "features": len(block.columns),
                "rows": len(block),
                "seconds": round(elapsed, 2),
                "rows_per_second": round(len(block) / elapsed, 1) if elapsed > 0 else float("inf"),
                "imputed": int(sum(extractor.imputed_counts_.values())),
            }
        )
        log.info("%s: %d features in %.1fs (%.0f rows/s)", extractor.family, len(block.columns), elapsed,
                 len(block) / max(elapsed, 1e-9))

    if not blocks:
        raise ValueError("no feature families are enabled in config/features.yaml")

    features = pd.concat(blocks, axis=1)
    _assert_clean(features)

    imputation = pd.concat([e.describe_imputation() for e in extractors], ignore_index=True)
    _write_reports(cfg, pd.DataFrame(timings), imputation, families)
    save_extractors(cfg, extractors, families)
    return features, pd.DataFrame(timings)


def _extractor_state_path(cfg: Config, slug: str):
    return cfg.paths.models / f"extractors__{slug}.json"


def save_extractors(cfg: Config, extractors: list[FeatureExtractor], families: FeatureFamilies) -> None:
    """Persist the fitted imputation parameters.

    Downstream stages that build features for a *different* frame — the
    contamination experiment injects new reviews — must reuse the parameters
    fitted on the original training split rather than refitting on the
    contaminated corpus, which would let the injection influence its own
    imputation.
    """
    path = _extractor_state_path(cfg, families.slug())
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {e.family: e.imputation_ for e in extractors}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_fitted_extractors(
    cfg: Config,
    families: FeatureFamilies,
    *,
    embeddings: np.ndarray | None = None,
    embedding_ids: pd.Index | None = None,
    perplexity_cache: pd.DataFrame | None = None,
    sentiment: pd.DataFrame | None = None,
) -> list[FeatureExtractor]:
    """Rebuild extractors carrying the imputation parameters fitted on train."""
    path = _extractor_state_path(cfg, families.slug())
    if not path.exists():
        raise FileNotFoundError(
            f"No fitted extractor state at {path}. Run `python -m src.cli build-features` first."
        )
    state = json.loads(path.read_text(encoding="utf-8"))

    extractors = build_extractors(
        cfg,
        families,
        embeddings=embeddings,
        embedding_ids=embedding_ids,
        perplexity_cache=perplexity_cache,
        sentiment=sentiment,
    )
    for extractor in extractors:
        if extractor.family not in state:
            raise KeyError(f"no saved imputation parameters for family {extractor.family!r}")
        extractor.imputation_ = {k: float(v) for k, v in state[extractor.family].items()}
        extractor._fitted = True
    return extractors


def transform_with_fitted(extractors: list[FeatureExtractor], df: pd.DataFrame) -> pd.DataFrame:
    """Apply pre-fitted extractors to an arbitrary frame."""
    df = df.reset_index(drop=True)
    features = pd.concat([e.transform(df) for e in extractors], axis=1)
    _assert_clean(features)
    return features


def _assert_clean(features: pd.DataFrame) -> None:
    """Guardrail §12.7 — nothing leaves this module with a NaN or an infinity in it."""
    values = features.to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        bad = features.columns[~np.isfinite(values).all(axis=0)].tolist()
        raise AssertionError(
            f"non-finite values in feature matrix, columns: {bad}. "
            "Imputation must be explicit — see BUILD_SPEC §7.2.5."
        )
    if features.index.duplicated().any():
        raise AssertionError("duplicate review_id in the feature matrix index")


def build_all(cfg: Config, families: FeatureFamilies, corpus: pd.DataFrame | None = None) -> dict[str, dict]:
    """Build features for the whole corpus and write one parquet per split."""
    from src.models.sentiment import load_corpus

    if corpus is None:
        corpus = load_corpus(cfg)

    sentiment = _load_sentiment(cfg)
    features, timings = build_matrix(cfg, families, corpus, sentiment=sentiment)

    slug = families.slug()
    corpus = corpus.reset_index(drop=True)
    summary: dict[str, dict] = {}
    total_seconds = float(timings["seconds"].sum())

    for split in SPLITS:
        mask = (corpus["split"] == split).to_numpy()
        ids = corpus.loc[mask, "review_id"]
        block = features.loc[ids.to_numpy()]
        path = artifacts.features(cfg, split, slug)
        path.parent.mkdir(parents=True, exist_ok=True)
        block.to_parquet(path)
        summary[split] = {
            "rows": len(block),
            "features": len(block.columns),
            "seconds": total_seconds * (len(block) / max(len(features), 1)),
            "path": str(path),
        }
        log.info("features[%s/%s]: %d x %d -> %s", split, slug, len(block), len(block.columns), path.name)

    return summary


def _load_sentiment(cfg: Config) -> pd.DataFrame | None:
    from src.models.sentiment import load_scores

    try:
        return load_scores(cfg)
    except FileNotFoundError:
        log.warning(
            "no sentiment scores found; ling_rating_text_mismatch will be imputed. "
            "Run `python -m src.cli score-sentiment` first for the full feature set."
        )
        return None


def load_features(cfg: Config, split: str, slug: str = "full") -> pd.DataFrame:
    path = artifacts.features(cfg, split, slug)
    if not path.exists():
        raise FileNotFoundError(
            f"No feature matrix at {path}. Run `python -m src.cli build-features` first."
        )
    return pd.read_parquet(path)


def load_all_features(cfg: Config, slug: str = "full", splits: Iterable[str] = SPLITS) -> pd.DataFrame:
    return pd.concat([load_features(cfg, s, slug) for s in splits])


def _write_reports(
    cfg: Config, timings: pd.DataFrame, imputation: pd.DataFrame, families: FeatureFamilies
) -> None:
    total = timings["seconds"].sum()
    rows = int(timings["rows"].max()) if len(timings) else 0

    lines = [
        "# Feature extraction time budget",
        "",
        f"Configuration: **{families.slug()}** — {rows:,} reviews.",
        "",
        "| Family | Features | Wall time (s) | Reviews/s | Share |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in timings.iterrows():
        lines.append(
            f"| {r['family']} | {int(r['features'])} | {r['seconds']:.1f} | "
            f"{r['rows_per_second']:,.0f} | {r['seconds'] / total:.0%} |"
        )
    lines += [
        f"| **total** | **{int(timings['features'].sum())}** | **{total:.1f}** | | |",
        "",
        "Relational cost is dominated by the top-k similarity search; the reviewer-projected "
        "graph is built only over reviewers whose product-degree could reach the co-review "
        "threshold, which keeps it sparse (BUILD_SPEC §7.2.4).",
        "",
    ]
    slug = families.slug()
    artifacts.table(cfg, f"feature_time_budget__{slug}.md").write_text("\n".join(lines), encoding="utf-8")
    if slug == "full":
        # The ablation rebuilds features under several configurations; only the
        # full one owns the unsuffixed report the thesis cites.
        artifacts.table(cfg, "feature_time_budget.md").write_text("\n".join(lines), encoding="utf-8")

    imputed = imputation[imputation["rows_imputed"] > 0]
    imp_lines = [
        "# Feature imputation",
        "",
        "Strategy: any non-finite value is replaced with the **median of that feature over the "
        "training split**. Nothing is filled silently (BUILD_SPEC §12.7); every fill is counted here.",
        "",
        "| Family | Feature | Fill value | Rows imputed |",
        "| --- | --- | ---: | ---: |",
    ]
    if imputed.empty:
        imp_lines.append("| — | *no imputation was required* | — | 0 |")
    else:
        for _, r in imputed.iterrows():
            imp_lines.append(
                f"| {r['family']} | `{r['feature']}` | {r['fill_value']:.4g} | {int(r['rows_imputed']):,} |"
            )
    imp_lines += [
        "",
        "Two fills are semantic rather than statistical and bypass the median:",
        "",
        "- `beh_reviewer_rating_std` is 0 for a single-review reviewer — they genuinely have no "
        "rating variance, and 0 coincides with the suspicious case of a reviewer who never varies.",
        "- `tmp_reviewer_min_iat` is 365 days for a single-review reviewer, meaning *no evidence of "
        "rapid posting*. The training median would instead make singletons look like average posters.",
        "",
    ]
    if slug == "full":
        artifacts.table(cfg, "feature_imputation.md").write_text("\n".join(imp_lines), encoding="utf-8")
        artifacts.table(cfg, "feature_time_budget.json").write_text(
            json.dumps({"timings": timings.to_dict(orient="records")}, indent=2), encoding="utf-8"
        )

"""Feature matrix assembly (BUILD_SPEC §7.2.5, SPEC_v3 §2.1).

A :class:`~src.features.plan.FeaturePlan` decides which features run. This
module computes exactly those, in canonical order, and nothing else. There are
two paths:

``fit_matrix``
    For the instrument's reference corpus. Imputation parameters (training-split
    medians) are learned from the rows in `fit_mask` and returned alongside the
    matrix, to be saved with the models they were fitted with.
``transform_matrix``
    For an analysis run. The instrument's saved parameters are applied and
    nothing is refitted on the corpus under audit. Refitting would let the
    corpus tune the measurement of itself.

Guarantees, asserted rather than hoped for:

* the columns are exactly ``plan.active``: no skipped feature slips back in;
* no NaN, no infinity;
* every imputed value is counted per feature in the returned report.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.config import Config
from src.features.base import FeatureExtractor
from src.features.behavioural import BehaviouralExtractor
from src.features.linguistic import LinguisticExtractor
from src.features.plan import FeaturePlan
from src.features.relational import RelationalExtractor
from src.features.temporal import TemporalExtractor
from src.logging_conf import get_logger

log = get_logger(__name__)

EMBEDDING_FEATURES = frozenset({"beh_self_duplicate_ratio", "rel_max_cosine", "rel_dup_cluster_size"})
PERPLEXITY_FEATURES = frozenset({"ling_perplexity", "ling_burstiness"})

#: (fraction complete in [0, 1], message) -> None
Progress = Callable[[float, str], None]


def runtime_tokens(cfg: Config) -> frozenset[str]:
    """What this environment can supply beyond the corpus itself."""
    from src.features import perplexity as pp

    tokens = {"sentiment"}
    if cfg.features.use_perplexity and pp.available():
        tokens.add("perplexity_model")
    return frozenset(tokens)


@dataclass
class Inputs:
    """The expensive per-corpus inputs several families share."""

    sentiment: pd.DataFrame | None = None
    embeddings: np.ndarray | None = None
    embedding_ids: pd.Index | None = None
    perplexity_cache: pd.DataFrame | None = None


def prepare_inputs(
    cfg: Config,
    plan: FeaturePlan,
    corpus: pd.DataFrame,
    *,
    sentiment: pd.DataFrame | None,
    embedding_cache: Path | None = None,
    embedding_backend: str | None = None,
    embeddings: np.ndarray | None = None,
    embedding_ids: pd.Index | None = None,
    progress: Progress | None = None,
) -> Inputs:
    """Compute only what the plan's active features will read."""
    active = set(plan.active)
    inputs = Inputs(sentiment=sentiment, embeddings=embeddings, embedding_ids=embedding_ids)

    if active & EMBEDDING_FEATURES and inputs.embeddings is None:
        from src.features import embeddings as emb

        if progress:
            progress(0.0, "embedding review text")
        inputs.embeddings, inputs.embedding_ids = emb.compute(
            cfg, corpus, cache_path=embedding_cache, backend=embedding_backend, progress=progress
        )

    if active & PERPLEXITY_FEATURES:
        from src.features import perplexity as pp

        if progress:
            progress(0.0, "scoring token surprisal")
        inputs.perplexity_cache = pp.build_cache(cfg, corpus, progress=progress)
    return inputs


def build_extractors(cfg: Config, plan: FeaturePlan, inputs: Inputs) -> list[FeatureExtractor]:
    """One extractor per family with at least one active feature."""
    extractors: list[FeatureExtractor] = []
    if features := plan.for_family("linguistic"):
        extractors.append(
            LinguisticExtractor(
                cfg, perplexity_cache=inputs.perplexity_cache, sentiment=inputs.sentiment, features=features
            )
        )
    if features := plan.for_family("behavioural"):
        extractors.append(
            BehaviouralExtractor(
                cfg, embeddings=inputs.embeddings, embedding_ids=inputs.embedding_ids, features=features
            )
        )
    if features := plan.for_family("temporal"):
        extractors.append(TemporalExtractor(cfg, features=features))
    if features := plan.for_family("relational"):
        extractors.append(
            RelationalExtractor(
                cfg, embeddings=inputs.embeddings, embedding_ids=inputs.embedding_ids, features=features
            )
        )
    if not extractors:
        raise ValueError("the feature plan has no active features; there is nothing to measure")
    return extractors


def _run(
    extractors: list[FeatureExtractor],
    corpus: pd.DataFrame,
    step: Callable[[FeatureExtractor, pd.DataFrame], pd.DataFrame],
    progress: Progress | None,
) -> tuple[pd.DataFrame, list[dict]]:
    blocks, timings = [], []
    for i, extractor in enumerate(extractors):
        if progress:
            progress(i / len(extractors), f"{extractor.family} features")
        started = time.perf_counter()
        block = step(extractor, corpus)
        elapsed = time.perf_counter() - started
        blocks.append(block)
        # Also on the way out: reporting only on entry leaves the bar parked on
        # family i's starting value for however long that family takes, and the
        # linguistic one takes most of the phase.
        if progress:
            progress((i + 1) / len(extractors), f"{extractor.family} features")
        timings.append(
            {
                "family": extractor.family,
                "features": len(block.columns),
                "rows": len(block),
                "seconds": round(elapsed, 2),
                "rows_per_second": round(len(block) / elapsed, 1) if elapsed > 0 else None,
            }
        )
        log.info("%s: %d features in %.1fs", extractor.family, len(block.columns), elapsed)
    return pd.concat(blocks, axis=1), timings


def _report(plan: FeaturePlan, extractors: list[FeatureExtractor], timings: list[dict]) -> dict:
    imputation = []
    for e in extractors:
        for feature, fill in e.imputation_.items():
            imputation.append(
                {
                    "family": e.family,
                    "feature": feature,
                    "fill_value": fill,
                    "rows_imputed": int(e.imputed_counts_.get(feature, 0)),
                }
            )
    return {
        "plan": plan.as_dict(),
        "skipped": plan.skipped,
        "timings": timings,
        "imputation": imputation,
    }


def _assert_matches_plan(features: pd.DataFrame, plan: FeaturePlan) -> pd.DataFrame:
    """Guardrail §12.7 and SPEC_v3 §2.1, checked on the way out."""
    features = features[list(plan.active)]
    values = features.to_numpy(dtype="float64")
    if not np.isfinite(values).all():
        bad = features.columns[~np.isfinite(values).all(axis=0)].tolist()
        raise AssertionError(f"non-finite values in feature matrix, columns: {bad}")
    if features.index.duplicated().any():
        raise AssertionError("duplicate review_id in the feature matrix index")
    return features


def fit_matrix(
    cfg: Config,
    plan: FeaturePlan,
    corpus: pd.DataFrame,
    inputs: Inputs,
    *,
    fit_mask: np.ndarray,
    progress: Progress | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Compute the plan over `corpus`, fitting imputation on `fit_mask` rows only."""
    corpus = corpus.reset_index(drop=True)
    if not fit_mask.any():
        raise ValueError("fit_mask selects no rows; imputation parameters cannot be fitted")
    extractors = build_extractors(cfg, plan, inputs)
    features, timings = _run(
        extractors, corpus, lambda e, df: e.fit_transform_corpus(df, fit_mask), progress
    )
    report = _report(plan, extractors, timings)
    report["imputation_params"] = {e.family: e.imputation_ for e in extractors}
    return _assert_matches_plan(features, plan), report


def transform_matrix(
    cfg: Config,
    plan: FeaturePlan,
    corpus: pd.DataFrame,
    inputs: Inputs,
    *,
    imputation: dict[str, dict[str, float]],
    progress: Progress | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Compute the plan over `corpus` with imputation fitted elsewhere."""
    corpus = corpus.reset_index(drop=True)
    extractors = build_extractors(cfg, plan, inputs)
    for extractor in extractors:
        params = imputation.get(extractor.family, {})
        missing = [f for f in extractor.active if f not in params]
        if missing:
            raise KeyError(f"no fitted imputation parameters for {missing}")
        extractor.imputation_ = {f: float(params[f]) for f in extractor.active}
        extractor._fitted = True
    features, timings = _run(extractors, corpus, lambda e, df: e.transform(df), progress)
    return _assert_matches_plan(features, plan), _report(plan, extractors, timings)


def build_matrix(
    cfg: Config,
    plan: FeaturePlan,
    corpus: pd.DataFrame,
    *,
    sentiment: pd.DataFrame | None,
    embeddings: np.ndarray | None = None,
    embedding_ids: pd.Index | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Convenience: prepare inputs and fit on the training split (or every row)."""
    corpus = corpus.reset_index(drop=True)
    inputs = prepare_inputs(
        cfg, plan, corpus, sentiment=sentiment, embeddings=embeddings, embedding_ids=embedding_ids
    )
    fit_mask = (
        (corpus["split"] == "train").to_numpy() if "split" in corpus.columns else np.ones(len(corpus), bool)
    )
    return fit_matrix(cfg, plan, corpus, inputs, fit_mask=fit_mask)

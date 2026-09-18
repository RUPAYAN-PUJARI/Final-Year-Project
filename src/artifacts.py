"""Canonical artefact locations.

Every stage reads and writes through this module so that a path is defined once
and the ablation can namespace its outputs by feature-family slug without any
stage hardcoding a filename.
"""

from __future__ import annotations

from pathlib import Path

from src.config import Config

# --- interim / processed corpora -------------------------------------------


def corpus(cfg: Config) -> Path:
    """Normalised corpus with the `split` column attached."""
    return cfg.paths.processed / "corpus.parquet"


def features(cfg: Config, split: str, slug: str = "full") -> Path:
    """Feature matrix for one split under one feature-family configuration."""
    return cfg.paths.processed / f"features_{split}__{slug}.parquet"


def embeddings(cfg: Config) -> Path:
    return cfg.paths.processed / "embeddings.npy"


def embedding_ids(cfg: Config) -> Path:
    return cfg.paths.processed / "embedding_ids.parquet"


def perplexity_cache(cfg: Config) -> Path:
    return cfg.paths.processed / "perplexity_cache.parquet"


def sentiment_scores(cfg: Config) -> Path:
    return cfg.paths.processed / "sentiment.parquet"


def scored(cfg: Config, slug: str = "full") -> Path:
    """Per-review sentiment `s` and credibility weight `w` — the API's input."""
    return cfg.paths.processed / f"scored__{slug}.parquet"


# --- models ----------------------------------------------------------------


def sentiment_model(cfg: Config) -> Path:
    return cfg.paths.models / "sentiment"


def credibility_tabular(cfg: Config, slug: str = "full") -> Path:
    return cfg.paths.models / f"credibility_tabular__{slug}.joblib"


def credibility_text(cfg: Config) -> Path:
    return cfg.paths.models / "credibility_text"


def fusion(cfg: Config, slug: str = "full") -> Path:
    return cfg.paths.models / f"fusion__{slug}.joblib"


# --- reports ---------------------------------------------------------------


def table(cfg: Config, name: str) -> Path:
    cfg.paths.tables.mkdir(parents=True, exist_ok=True)
    return cfg.paths.tables / name


def figure(cfg: Config, name: str) -> Path:
    cfg.paths.figures.mkdir(parents=True, exist_ok=True)
    return cfg.paths.figures / name

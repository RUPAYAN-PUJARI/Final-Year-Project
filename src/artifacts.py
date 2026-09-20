"""Canonical artefact locations.

Every stage reads and writes through this module so a path is defined once.
"""

from __future__ import annotations

from pathlib import Path

from src.config import Config

# --- the instrument ----------------------------------------------------------


def instrument_dir(cfg: Config) -> Path:
    return cfg.paths.models / "instrument"


def reference_corpus(cfg: Config) -> Path:
    """The instrument's training corpus: sample, injected rows, splits, labels, `s`."""
    return cfg.paths.processed / "reference_corpus.parquet"


def reference_features(cfg: Config) -> Path:
    """Every feature the reference corpus supports, over every reference review."""
    return cfg.paths.processed / "reference_features.parquet"


def perplexity_cache(cfg: Config) -> Path:
    """Keyed by text, so shared by every corpus."""
    return cfg.paths.processed / "perplexity_cache.parquet"


def embedding_cache(cfg: Config, scope: str) -> Path:
    """Keyed by text; one file per corpus keeps each small."""
    return cfg.paths.processed / "embeddings" / f"{scope}.npz"


# --- runs --------------------------------------------------------------------


def run_dir(cfg: Config, run_id: str) -> Path:
    return cfg.paths.runs / run_id


# --- reports -----------------------------------------------------------------


def table(cfg: Config, name: str) -> Path:
    cfg.paths.tables.mkdir(parents=True, exist_ok=True)
    return cfg.paths.tables / name


def figure(cfg: Config, name: str) -> Path:
    cfg.paths.figures.mkdir(parents=True, exist_ok=True)
    return cfg.paths.figures / name

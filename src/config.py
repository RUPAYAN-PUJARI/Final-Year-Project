"""Configuration loading.

`config/config.yaml` is the single source of truth for paths, seeds and
hyper-parameters (BUILD_SPEC §11). Nothing in `src/` may hardcode a path or a
random seed; both come from here.

Usage::

    from src.config import get_config
    cfg = get_config()
    cfg.seed
    cfg.paths.processed / "features_train.parquet"
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
DEFAULT_FEATURES_PATH = PROJECT_ROOT / "config" / "features.yaml"

FAMILIES = ("linguistic", "behavioural", "temporal", "relational")


def _abs(p: str | Path) -> Path:
    """Resolve a config path relative to the project root, never the cwd."""
    p = Path(p)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


class Paths(BaseModel):
    raw: Path
    interim: Path
    processed: Path
    external: Path
    models: Path
    reports: Path

    @field_validator("*", mode="before")
    @classmethod
    def _resolve(cls, v: Any) -> Path:
        return _abs(v)

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    @property
    def tables(self) -> Path:
        return self.reports / "tables"

    def ensure(self) -> None:
        """Create every configured directory. Idempotent."""
        for p in (
            self.raw,
            self.interim,
            self.processed,
            self.external,
            self.models,
            self.reports,
            self.figures,
            self.tables,
        ):
            p.mkdir(parents=True, exist_ok=True)


class DataConfig(BaseModel):
    categories: list[str]
    max_reviews: int
    min_body_tokens: int = 3
    default_source: str = "synthetic"


class SyntheticConfig(BaseModel):
    target_reviews: int = 50000
    n_products: int = 60
    n_organic_reviewers: int = 14000
    fraud_ring_count: int = 18
    fraud_ring_size: tuple[int, int] = (8, 30)
    fraud_reviews_per_member: tuple[int, int] = (3, 10)
    singleton_shill_rate: float = 0.02
    aged_account_rate: float = 0.60
    start_date: str = "2023-01-01"
    end_date: str = "2026-06-30"


class SplitConfig(BaseModel):
    train: float
    calibration: float
    test: float
    strategy: str = "reviewer_disjoint"

    @field_validator("strategy")
    @classmethod
    def _guard_strategy(cls, v: str) -> str:
        if v != "reviewer_disjoint":
            raise ValueError(
                f"splits.strategy={v!r} is not supported. Review-level splitting "
                "leaks reviewer-aggregate features across the boundary and "
                "inflates AUC — see BUILD_SPEC §7.3.4."
            )
        return v

    def check_sums_to_one(self) -> None:
        total = self.train + self.calibration + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split fractions must sum to 1.0, got {total}")


class ModelConfig(BaseModel):
    sentiment_base: str
    credibility_text_base: str
    perplexity_model: str
    perplexity_fallback: str = "gpt2"
    embedding_model: str
    sentiment_backend: str = "linear"
    credibility_text_backend: str = "linear"


class FeatureRuntimeConfig(BaseModel):
    use_perplexity: bool = True
    perplexity_batch_size: int = 32
    perplexity_max_tokens: int = 256
    embedding_batch_size: int = 256


class LGBMConfig(BaseModel):
    n_estimators: int = 500
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 20
    subsample: float = 0.9
    colsample_bytree: float = 0.9


class CredibilityConfig(BaseModel):
    lgbm: LGBMConfig = Field(default_factory=LGBMConfig)
    calibration: str = "isotonic"
    weight_floor: float = 0.0


class RelationalConfig(BaseModel):
    faiss_k: int = 50
    near_dup_threshold: float = 0.90
    coreview_min_shared: int = 3
    coreview_min_jaccard: float = 0.5
    max_graph_nodes: int = 20000
    embedding_dim_fallback: int = 256


class AggregationConfig(BaseModel):
    bootstrap_iterations: int = 1000
    min_reviews_for_confidence: int = 5
    hard_filter_threshold: float = 0.5


class ContaminationConfig(BaseModel):
    rates: list[float]
    seeds: list[int]
    polarities: list[str] = ["positive", "negative"]


class ApiConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    db_url: str = "sqlite:///data/processed/trustlens.db"
    cors_origins: list[str] = ["http://localhost:5173"]
    page_size: int = 50
    network_max_nodes: int = 400

    def resolved_db_url(self) -> str:
        """Make a relative SQLite path absolute so the API can run from anywhere."""
        prefix = "sqlite:///"
        if self.db_url.startswith(prefix):
            raw = self.db_url[len(prefix) :]
            path = _abs(raw)
            path.parent.mkdir(parents=True, exist_ok=True)
            return prefix + path.as_posix()
        return os.environ.get("TRUSTLENS_DB_URL", self.db_url)


class Config(BaseModel):
    seed: int
    paths: Paths
    data: DataConfig
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)
    splits: SplitConfig
    models: ModelConfig
    features: FeatureRuntimeConfig = Field(default_factory=FeatureRuntimeConfig)
    credibility: CredibilityConfig = Field(default_factory=CredibilityConfig)
    relational: RelationalConfig = Field(default_factory=RelationalConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)
    contamination: ContaminationConfig
    api: ApiConfig = Field(default_factory=ApiConfig)


class FeatureFamilies(BaseModel):
    """`config/features.yaml` — drives the ablation study (BUILD_SPEC §8.2)."""

    linguistic: bool = True
    behavioural: bool = True
    temporal: bool = True
    relational: bool = True

    def enabled(self) -> list[str]:
        return [f for f in FAMILIES if getattr(self, f)]

    def slug(self) -> str:
        """Stable identifier for artefacts produced under this configuration."""
        on = self.enabled()
        if len(on) == len(FAMILIES):
            return "full"
        if not on:
            return "none"
        return "+".join(on)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}. Expected it at config/ — see BUILD_SPEC §11."
        )
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@lru_cache(maxsize=8)
def _load_config(path_str: str) -> Config:
    cfg = Config.model_validate(_read_yaml(Path(path_str)))
    cfg.splits.check_sums_to_one()
    return cfg


def get_config(path: str | Path | None = None) -> Config:
    """Load the master config. Cached — repeated calls are free."""
    resolved = Path(path) if path else Path(os.environ.get("TRUSTLENS_CONFIG", DEFAULT_CONFIG_PATH))
    return _load_config(str(_abs(resolved)))


def get_feature_families(path: str | Path | None = None) -> FeatureFamilies:
    """Load feature family toggles. Not cached — the ablation rewrites this file."""
    resolved = Path(path) if path else Path(os.environ.get("TRUSTLENS_FEATURES", DEFAULT_FEATURES_PATH))
    raw = _read_yaml(_abs(resolved))
    return FeatureFamilies.model_validate(raw.get("families", {}))


def write_feature_families(families: FeatureFamilies, path: str | Path | None = None) -> None:
    """Persist feature toggles. Used by the ablation driver, not by the pipeline."""
    resolved = _abs(Path(path) if path else DEFAULT_FEATURES_PATH)
    with resolved.open("w", encoding="utf-8") as fh:
        yaml.safe_dump({"families": families.model_dump()}, fh, sort_keys=False)

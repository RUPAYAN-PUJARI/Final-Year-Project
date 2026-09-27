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
    cache: Path
    uploads: Path
    runs: Path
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
            self.cache,
            self.uploads,
            self.runs,
            self.processed,
            self.external,
            self.models,
            self.reports,
            self.figures,
            self.tables,
        ):
            p.mkdir(parents=True, exist_ok=True)


class DatasetsConfig(BaseModel):
    sample_sizes: list[int] = [10000, 50000]
    stream_pool_rows: int = 200000


class DataConfig(BaseModel):
    min_body_tokens: int = 3


class InstrumentConfig(BaseModel):
    reference_dataset: str = "amazon_fine_food"
    reference_slice: str = "all"
    reference_sample: int = 50000
    injection_rate: float = 0.08


class InjectionConfig(BaseModel):
    ring_share: float = 0.4
    shill_share: float = 0.2
    hired_share: float = 0.2
    #: Reviews assembled from a small bank of stock sentences (see injection).
    template_share: float = 0.2
    #: Distinct sentences one template campaign writes from.
    template_bank: tuple[int, int] = (8, 24)
    #: Reviews one template campaign posts.
    template_size: tuple[int, int] = (15, 60)
    ring_size: tuple[int, int] = (5, 20)
    ring_reviews_per_member: tuple[int, int] = (2, 5)
    ring_targets: tuple[int, int] = (3, 5)
    campaign_days: tuple[int, int] = (2, 10)
    machine_text_share: float = 0.6
    near_duplicate_share: float = 0.5
    negative_campaign_share: float = 0.2
    min_target_reviews: int = 5
    text_categories: list[str] | None = None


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
    embedding_model: str
    sentiment_backend: str = "linear"
    credibility_text_backend: str = "linear"


class FeatureRuntimeConfig(BaseModel):
    use_perplexity: bool = True
    perplexity_batch_size: int = 8
    perplexity_max_tokens: int = 128
    embedding_batch_size: int = 32


class LGBMConfig(BaseModel):
    n_estimators: int = 500
    learning_rate: float = 0.05
    num_leaves: int = 31
    min_child_samples: int = 20
    subsample: float = 0.9
    colsample_bytree: float = 0.9


class ScrapeTarget(BaseModel):
    """One site to scrape. The URLs here are placeholders until you set them."""

    name: str
    url: str
    licence: str = ""
    licence_source: str = ""

    @property
    def is_placeholder(self) -> bool:
        return "example.invalid" in self.url or not self.url.strip()


class StorefrontConfig(BaseModel):
    """One review API to search for products in.

    A storefront is a site whose reviews are reachable as JSON, so a product
    name can be looked up and that product's reviews pulled directly. The
    dialect — which endpoint, which parameter names, which field holds the
    body — lives in `src/scraping/storefronts.py`; what belongs here is which
    sites to ask and on what terms their text is held.
    """

    id: str
    url: str
    dialect: str
    display_name: str = ""
    licence: str = ""
    licence_source: str = ""
    enabled: bool = True

    @property
    def name(self) -> str:
        return self.display_name or self.id


class ScrapingConfig(BaseModel):
    """Optional ingestion. Nothing in the analysis pipeline depends on it.

    BUILD_SPEC §12.4 permits a scraper so long as nothing requires one, so a
    scrape produces a stored corpus and every later step reads that copy.
    """

    max_pages: int = 25
    delay: float = 1.0
    #: A storefront can sleep between requests; a cold start on free hosting
    #: takes far longer than an ordinary response, so the budget is generous.
    timeout: float = 90.0
    #: Cap on reviews pulled for one product, so a 1,500-review product cannot
    #: silently become a 15-minute scrape.
    max_reviews_per_product: int = 2000
    targets: list[ScrapeTarget] = Field(default_factory=list)
    storefronts: list[StorefrontConfig] = Field(default_factory=list)

    def storefront(self, storefront_id: str) -> StorefrontConfig | None:
        return next((s for s in self.storefronts if s.id == storefront_id), None)

    @property
    def active_storefronts(self) -> list[StorefrontConfig]:
        return [s for s in self.storefronts if s.enabled]


class CredibilityConfig(BaseModel):
    lgbm: LGBMConfig = Field(default_factory=LGBMConfig)
    calibration: str = "isotonic"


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
    #: Empty means "a SQLite file inside `paths.runs`", which is what
    #: `Config.db_url()` resolves. Set it to a Postgres URL to move the store.
    db_url: str = ""
    cors_origins: list[str] = ["http://localhost:5173"]
    page_size: int = 50
    network_max_nodes: int = 400

    def resolved_db_url(self, runs_dir: Path) -> str:
        """Where the run store lives.

        The default is a SQLite file inside `runs_dir`, so that redirecting
        `paths.runs` moves the whole run store with it — the run records and
        the per-run directories they point at stay together. They used to be
        configured separately, which meant a test could redirect every path
        and still open, lock and write to the real database.

        `TRUSTLENS_DB_URL`, then an explicit `api.db_url`, override it; that is
        the Postgres path from BUILD_SPEC §3.
        """
        override = os.environ.get("TRUSTLENS_DB_URL") or self.db_url
        prefix = "sqlite:///"
        if not override:
            path = _abs(runs_dir) / "trustlens.db"
        elif override.startswith(prefix):
            path = _abs(override[len(prefix) :])
        else:
            return override
        path.parent.mkdir(parents=True, exist_ok=True)
        return prefix + path.as_posix()


class Config(BaseModel):
    seed: int
    paths: Paths
    datasets: DatasetsConfig = Field(default_factory=DatasetsConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    instrument: InstrumentConfig = Field(default_factory=InstrumentConfig)
    injection: InjectionConfig = Field(default_factory=InjectionConfig)
    splits: SplitConfig
    models: ModelConfig
    features: FeatureRuntimeConfig = Field(default_factory=FeatureRuntimeConfig)
    credibility: CredibilityConfig = Field(default_factory=CredibilityConfig)
    scraping: ScrapingConfig = Field(default_factory=ScrapingConfig)
    relational: RelationalConfig = Field(default_factory=RelationalConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)
    contamination: ContaminationConfig
    api: ApiConfig = Field(default_factory=ApiConfig)


class FeatureFamilies(BaseModel):
    """`config/features.yaml`: which families a run may use.

    The ablation study (BUILD_SPEC §8.2) does not edit this file; it builds a
    feature plan per configuration instead, so a sweep never mutates global
    state that another process might read mid-run.
    """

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

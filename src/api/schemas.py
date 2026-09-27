"""Request and response models (Pydantic v2).

They make the contract explicit and give the frontend an OpenAPI schema to work
against. Run reports are large nested documents and are returned as JSON as
written by :mod:`src.runs.executor`; everything a list or a form touches is
typed here, so a shape change breaks a test rather than a screen.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from src.runs.store import Stage, Status


class InstrumentStatus(BaseModel):
    built: bool
    id: str | None = None
    trained_at: str | None = None
    message: str | None = None


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    instrument: InstrumentStatus
    runs: dict[str, int]


class FamilyIndicator(BaseModel):
    family: str
    status: Literal["active", "partial", "unavailable", "disabled"]
    active: list[str]
    skipped: dict[str, str]


class SliceInfo(BaseModel):
    id: str
    label: str
    approx_size: int
    cached: bool


class DatasetCard(BaseModel):
    id: str
    display_name: str
    source: str
    licence: str
    licence_source: str
    citation: str
    homepage: str
    description: str
    notes: list[str]
    approx_size: int
    capabilities: dict[str, Any]
    families: list[FamilyIndicator]
    tier: dict[str, str]
    slices: list[SliceInfo]
    availability: str
    #: Set when the entry is withheld from the picker, e.g. an upload with no licence.
    withheld_reason: str | None = None
    #: Uploads and scrapes can be removed; the shipped catalogue cannot.
    removable: bool = False


class WithheldDataset(BaseModel):
    id: str
    display_name: str
    licence: str
    reason: str


class Catalogue(BaseModel):
    datasets: list[DatasetCard]
    withheld: list[WithheldDataset]
    sample_sizes: list[int]
    instrument_built: bool


class RunRequest(BaseModel):
    dataset_id: str
    slice_id: str
    #: An integer, or "all" for the whole slice.
    sample_size: int | Literal["all"] = "all"
    #: Restrict to these families; omit to use config/features.yaml.
    families: list[str] | None = Field(default=None)

    @field_validator("families")
    @classmethod
    def _known_families(cls, value: list[str] | None) -> list[str] | None:
        from src.config import FAMILIES

        if value is not None:
            unknown = sorted(set(value) - set(FAMILIES))
            if unknown:
                raise ValueError(f"unknown families {unknown}; choose from {list(FAMILIES)}")
        return value


class QueuePosition(BaseModel):
    """Where a waiting run stands: one analysis runs at a time."""

    ahead: int
    running: str | None


class RunStatus(BaseModel):
    run_id: str
    dataset_id: str
    slice_id: str
    sample_size: int | None
    families: list[str] | None
    seed: int
    status: Status
    stage: Stage
    progress: float
    message: str | None
    error: str | None
    created_at: str
    started_at: str | None
    finished_at: str | None
    #: Set while the run waits, so "0%" reads as queued rather than stuck.
    queue: QueuePosition | None = None
    summary: dict[str, Any] | None


class CompareRequest(BaseModel):
    run_ids: list[str] = Field(min_length=2)


class ScrapeRequest(BaseModel):
    url: str = Field(min_length=8, max_length=2000)
    display_name: str = Field(min_length=2, max_length=80)
    licence: str = Field(min_length=2, max_length=200)
    licence_source: str = Field(min_length=2, max_length=200)
    max_pages: int | None = Field(default=None, ge=1, le=500)
    delay: float | None = Field(default=None, ge=0.0, le=30.0)


class ScrapeTarget(BaseModel):
    name: str
    url: str
    licence: str
    licence_source: str
    is_placeholder: bool


class ScrapeTargets(BaseModel):
    max_pages: int
    delay: float
    targets: list[ScrapeTarget]


class Storefront(BaseModel):
    id: str
    name: str
    url: str
    dialect: str
    licence: str
    licence_source: str


class Storefronts(BaseModel):
    storefronts: list[Storefront]
    max_reviews_per_product: int


class ProductSearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=120)
    refresh: bool = False


class ProductHit(BaseModel):
    site_id: str
    site_name: str
    product_id: str
    name: str
    review_count: int | None
    brand: str
    category: str
    key: str
    score: float


class SiteOutcome(BaseModel):
    site_id: str
    site_name: str
    products_seen: int
    matches: int
    error: str | None


class ProductSelection(BaseModel):
    site_id: str = Field(min_length=1, max_length=64)
    product_id: str = Field(min_length=1, max_length=200)


class ProductScrapeRequest(BaseModel):
    selections: list[ProductSelection] = Field(min_length=1, max_length=10)
    query: str = Field(default="", max_length=120)
    display_name: str = Field(default="", max_length=120)
    max_reviews: int | None = Field(default=None, ge=10, le=20000)


class ScrapeJobStatus(BaseModel):
    job_id: str
    url: str
    display_name: str
    kind: Literal["url", "search", "product"] = "url"
    status: Literal["queued", "running", "done", "failed"]
    message: str
    dataset_id: str | None
    report: dict[str, Any] | None
    error: str | None
    started_at: str
    finished_at: str | None

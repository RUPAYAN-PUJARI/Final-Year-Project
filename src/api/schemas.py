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
    summary: dict[str, Any] | None


class CompareRequest(BaseModel):
    run_ids: list[str] = Field(min_length=2)

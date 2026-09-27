"""The dataset picker's catalogue (SPEC_v3 §3, §6.2), and uploads."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status

from src.api.deps import get_manager, get_settings, get_store
from src.runs.store import RunStore
from src.api.schemas import Catalogue, DatasetCard, FamilyIndicator, SliceInfo, WithheldDataset
from src.config import Config
from src.datasets import cache
from src.datasets.base import CatalogueEntry
from src.datasets.registry import registry_for
from src.features.assemble import runtime_tokens
from src.features.plan import FeaturePlan, plan_features
from src.instrument import InstrumentMissing

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _plan(cfg: Config, entry: CatalogueEntry) -> FeaturePlan:
    """What a run on this corpus would measure, with this instrument if one exists."""
    try:
        return get_manager().instrument().plan(entry.capabilities.fields())
    except InstrumentMissing:
        return plan_features(entry.capabilities.fields(), runtime=runtime_tokens(cfg))


def _availability(cfg: Config, entry: CatalogueEntry) -> str:
    if any(cache.cached(cfg, entry.id, s.id) for s in entry.slices):
        return "cached"
    if entry.source == "huggingface":
        return "streams on first run"
    if entry.source == "kaggle":
        archive = cfg.paths.raw / "kaggle" / entry.options["kaggle"].replace("/", "__") / "archive.zip"
        return "on disk" if archive.exists() else "downloads on first run"
    return "on disk"


def card(cfg: Config, entry: CatalogueEntry) -> DatasetCard:
    plan = _plan(cfg, entry)
    skipped = plan.skipped
    return DatasetCard(
        id=entry.id,
        display_name=entry.display_name,
        source=entry.source,
        licence=entry.licence,
        licence_source=entry.licence_source,
        citation=entry.citation,
        homepage=entry.homepage,
        description=entry.description,
        notes=list(entry.notes),
        approx_size=entry.capabilities.approx_size,
        capabilities=entry.capabilities.as_dict(),
        families=[
            FamilyIndicator(
                family=name, status=fam.status, active=list(fam.active),
                skipped={f: skipped[f] for f in fam.skipped},
            )
            for name, fam in plan.families.items()
        ],
        tier={"level": plan.tier.level, "reason": plan.tier.reason},
        slices=[
            SliceInfo(id=s.id, label=s.label, approx_size=s.approx_size, cached=cache.cached(cfg, entry.id, s.id) is not None)
            for s in entry.slices
        ],
        availability=_availability(cfg, entry),
        withheld_reason=entry.blocked_reason,
        removable=entry.source == "upload",
    )


@router.get("", response_model=Catalogue)
def catalogue(cfg: Config = Depends(get_settings)) -> Catalogue:
    registry = registry_for(cfg)
    try:
        get_manager().instrument()
        built = True
    except InstrumentMissing:
        built = False
    return Catalogue(
        datasets=[card(cfg, e) for e in registry.picker()],
        withheld=[
            WithheldDataset(id=e.id, display_name=e.display_name, licence=e.licence, reason=why)
            for e, why in registry.withheld()
        ],
        sample_sizes=cfg.datasets.sample_sizes,
        instrument_built=built,
    )


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove(
    dataset_id: str,
    cfg: Config = Depends(get_settings),
    store: RunStore = Depends(get_store),
) -> Response:
    """Remove an uploaded or scraped corpus. Runs already taken on it are kept."""
    from src.datasets.adapters.user_upload import UploadError, unregister

    # Pulling the file out from under a queued or running job would fail it
    # half way, with an error that says nothing about why.
    busy = [r.run_id for r in store.unfinished() if r.dataset_id == dataset_id]
    if busy:
        raise HTTPException(
            status_code=409,
            detail=f"{dataset_id!r} is being analysed ({', '.join(busy)}). Remove it once that finishes.",
        )
    try:
        unregister(cfg, dataset_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No uploaded dataset {dataset_id!r}.") from None
    except UploadError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/upload", response_model=DatasetCard, status_code=status.HTTP_201_CREATED)
async def upload(
    file: UploadFile = File(...),
    display_name: str = Form(..., min_length=2, max_length=80),
    provenance: str = Form(
        "third-party",
        description="'own' for data you generated or own — no licence needed; 'third-party' otherwise.",
    ),
    licence: str = Form("", description="Third-party data only: the terms it is published under."),
    licence_source: str = Form("", description="Third-party data only: where you read those terms."),
    citation: str = Form(""),
    mapping: str = Form(
        "",
        description="Optional overrides, e.g. 'body=reviews.text, rating=reviews.rating'.",
    ),
    cfg: Config = Depends(get_settings),
) -> DatasetCard:
    from src.datasets.adapters.user_upload import UploadError, register

    if not (file.filename or "").lower().endswith((".csv", ".tsv")):
        raise HTTPException(status_code=415, detail="Upload a .csv or .tsv file.")
    columns: dict[str, str] = {}
    for pair in (p for p in mapping.split(",") if p.strip()):
        field, _, column = pair.partition("=")
        if not column.strip():
            raise HTTPException(
                status_code=422,
                detail=f"Could not read {pair.strip()!r} as a mapping. Use field=column, comma separated.",
            )
        columns[field.strip()] = column.strip()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(file.filename).name
        with path.open("wb") as fh:
            shutil.copyfileobj(file.file, fh)
        try:
            entry = register(
                cfg, path, display_name=display_name, provenance=provenance, licence=licence,
                licence_source=licence_source, citation=citation or display_name,
                mapping=columns or None,
            )
        except UploadError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return card(cfg, entry)

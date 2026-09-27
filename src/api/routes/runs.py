"""Analysis runs (SPEC_v3 §4).

``POST /runs`` queues a run and returns at once with its id; ``GET /runs/{id}``
reports the stage it is in. Everything else reads a finished run's files.
Starting a run on a slice that has been analysed before is allowed and always
creates a new run: re-running is an explicit request, never a side effect.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from src import artifacts
from src.api.deps import get_instrument, get_manager, get_settings, get_store
from src.api.schemas import RunRequest, RunStatus
from src.config import Config
from src.datasets.registry import registry_for
from src.instrument import Instrument
from src.runs import analysis, export
from src.runs.store import RunRecord, RunStore

router = APIRouter(prefix="/runs", tags=["runs"])


def _record(store: RunStore, run_id: str) -> RunRecord:
    try:
        return store.get(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No run {run_id!r}.") from None


def _finished(store: RunStore, run_id: str) -> RunRecord:
    record = _record(store, run_id)
    if record.status != "done":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run {run_id} is {record.status} ({record.stage}); its results are not ready.",
        )
    return record


@lru_cache(maxsize=8)
def _load(directory: str, stamp: float) -> tuple[dict, pd.DataFrame]:
    path = Path(directory)
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    # Runs taken before template reuse existed gain it here, from their own
    # stored text, without being re-scored. Cached with the load, so once.
    return analysis.with_reuse(report, pd.read_parquet(path / "scored.parquet"))


def load_run(cfg: Config, run_id: str) -> tuple[dict, pd.DataFrame]:
    directory = artifacts.run_dir(cfg, run_id)
    report = directory / "report.json"
    if not report.exists():
        raise HTTPException(status_code=410, detail=f"Run {run_id}'s files are missing from {directory}.")
    return _load(str(directory), report.stat().st_mtime)


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=RunStatus)
def create_run(
    body: RunRequest,
    cfg: Config = Depends(get_settings),
    store: RunStore = Depends(get_store),
    _: Instrument = Depends(get_instrument),
) -> dict:
    registry = registry_for(cfg)
    try:
        entry = registry.get(body.dataset_id)
        entry.slice(body.slice_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from None
    if entry.blocked_reason:
        raise HTTPException(status_code=403, detail=entry.blocked_reason)
    size = None if body.sample_size == "all" else int(body.sample_size)
    if size is not None and size <= 0:
        raise HTTPException(status_code=422, detail="sample_size must be positive, or 'all'.")
    record = store.create(
        dataset_id=body.dataset_id, slice_id=body.slice_id, sample_size=size, seed=cfg.seed, families=body.families
    )
    get_manager().submit(record.run_id)
    return _with_queue(store.get(record.run_id))


def _with_queue(record: RunRecord) -> dict:
    """A run's status, plus what it is waiting behind if it is waiting."""
    payload = record.as_dict()
    if record.status == "queued":
        payload["queue"] = get_manager().queue_position(record.run_id)
    return payload


@router.get("", response_model=list[RunStatus])
def list_runs(store: RunStore = Depends(get_store)) -> list[dict]:
    return [_with_queue(r) for r in store.list()]


@router.get("/{run_id}", response_model=RunStatus)
def get_run(run_id: str, store: RunStore = Depends(get_store)) -> dict:
    return _with_queue(_record(store, run_id))


@router.post("/{run_id}/cancel", response_model=RunStatus)
def cancel_run(run_id: str, store: RunStore = Depends(get_store)) -> dict:
    """Stop a queued or running analysis.

    A waiting run is cancelled at once. A running one stops at its next
    checkpoint, within seconds; until then it reads "Cancelling…". Work it had
    finished (embeddings, surprisal scores) stays cached for the next run.
    """
    _record(store, run_id)
    try:
        record = get_manager().cancel(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    return _with_queue(record)


@router.get("/{run_id}/report")
def get_report(run_id: str, cfg: Config = Depends(get_settings), store: RunStore = Depends(get_store)) -> dict:
    _finished(store, run_id)
    return load_run(cfg, run_id)[0]


@router.get("/{run_id}/reviews")
def get_reviews(
    run_id: str,
    page: int = Query(1, ge=1),
    size: int = Query(50, ge=1, le=200),
    sort: str = Query("w"),
    order: str = Query("asc", pattern="^(asc|desc)$"),
    max_weight: float | None = Query(None, ge=0.0, le=1.0),
    cfg: Config = Depends(get_settings),
    store: RunStore = Depends(get_store),
) -> dict:
    _finished(store, run_id)
    _, scored = load_run(cfg, run_id)
    return analysis.review_page(scored, page=page, size=size, sort=sort, descending=order == "desc", max_weight=max_weight)


@router.get("/{run_id}/reviews/{review_id}/explanation")
def get_explanation(
    run_id: str,
    review_id: str,
    cfg: Config = Depends(get_settings),
    store: RunStore = Depends(get_store),
    instrument: Instrument = Depends(get_instrument),
) -> dict:
    from src.explain.shap_service import ShapService
    from src.features.plan import FeaturePlan

    _finished(store, run_id)
    report, scored = load_run(cfg, run_id)
    if report["instrument"]["id"] != instrument.id:
        raise HTTPException(
            status_code=409,
            detail="This run was scored by an instrument that has since been rebuilt; its explanations "
            "can no longer be reproduced. Re-run the slice to explain it with the current instrument.",
        )
    rows = scored[scored["review_id"] == review_id]
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"Review {review_id!r} is not in run {run_id}.")
    features = pd.read_parquet(artifacts.run_dir(cfg, run_id) / "features.parquet").loc[[review_id]]
    plan = FeaturePlan.from_dict(report["plan"])
    payload = ShapService(instrument.bundle(plan)).explain(features, rows.reset_index(drop=True))[0]
    return {"review_id": review_id, "rating": float(rows["rating"].iloc[0]), "s": float(rows["s"].iloc[0]), **payload}


@router.get("/{run_id}/export.csv")
def export_csv(run_id: str, cfg: Config = Depends(get_settings), store: RunStore = Depends(get_store)) -> Response:
    _finished(store, run_id)
    report, scored = load_run(cfg, run_id)
    return Response(
        content=export.to_csv(report, scored),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{run_id}.csv"'},
    )


@router.get("/{run_id}/export.pdf")
def export_pdf(run_id: str, cfg: Config = Depends(get_settings), store: RunStore = Depends(get_store)) -> Response:
    _finished(store, run_id)
    report, _ = load_run(cfg, run_id)
    return Response(
        content=export.to_pdf(report),
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{run_id}.pdf"'},
    )

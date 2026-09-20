"""Cross-run comparison (SPEC_v3 §4, §6.4)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.api.deps import get_store
from src.api.schemas import CompareRequest
from src.runs.compare import ComparisonError, compare
from src.runs.store import RunStore

router = APIRouter(tags=["compare"])


@router.post("/compare")
def compare_runs(body: CompareRequest, store: RunStore = Depends(get_store)) -> dict:
    try:
        records = [store.get(run_id) for run_id in body.run_ids]
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from None
    try:
        return compare(records)
    except ComparisonError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

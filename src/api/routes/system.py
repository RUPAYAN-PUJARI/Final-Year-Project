"""Liveness, and what the instrument is."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src import __version__
from src.api.deps import get_instrument, get_manager, get_store
from src.api.schemas import Health, InstrumentStatus
from src.instrument import Instrument, InstrumentMissing

router = APIRouter(tags=["system"])


@router.get("/health", response_model=Health)
def health() -> Health:
    counts = {s: 0 for s in ("queued", "running", "done", "failed")}
    for run in get_store().list():
        counts[run.status] += 1
    try:
        inst = get_manager().instrument()
        instrument = InstrumentStatus(built=True, id=inst.id, trained_at=inst.meta["trained_at"])
    except InstrumentMissing as exc:
        instrument = InstrumentStatus(built=False, message=str(exc))
    return Health(
        status="ok" if instrument.built else "degraded", version=__version__, instrument=instrument, runs=counts
    )


@router.get("/instrument")
def instrument(inst: Instrument = Depends(get_instrument)) -> dict:
    """Provenance and held-out quality of the models every run is scored by."""
    meta = inst.meta
    full_plan = inst.plan(inst.reference_fields, families=meta["plan"]["families"].keys())
    return {
        "id": inst.id,
        "trained_at": meta["trained_at"],
        "reference": meta["reference"],
        "text_corpus": meta["text_corpus"],
        "sentiment": meta["sentiment"],
        "sentiment_verdict": meta["sentiment_comparison"]["verdict"],
        "embedding_backend": meta["embedding_backend"],
        "perplexity_model": meta["perplexity_model"],
        "plan": meta["plan"],
        "metrics": {k: v for k, v in inst.plan_metrics(full_plan).items() if k not in ("plan", "feature_importance")},
    }

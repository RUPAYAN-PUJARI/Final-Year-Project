"""Liveness and corpus-level overview."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src import __version__
from src.api.deps import get_ready_store, get_store
from src.api.schemas import CorpusOverview, Health
from src.api.store import AnalysisStore

router = APIRouter(tags=["system"])


@router.get("/health", response_model=Health)
def health(store: AnalysisStore = Depends(get_store)) -> Health:
    if not store.ready:
        return Health(
            status="degraded",
            version=__version__,
            corpus_loaded=False,
            message=store.load_error or "No scored corpus loaded. Run `python -m src.cli pipeline`.",
        )
    scored = store.scored
    return Health(
        status="ok",
        version=__version__,
        corpus_loaded=True,
        reviews=int(len(scored)),
        products=int(scored["product_id"].nunique()),
        configuration=store.slug,
    )


@router.get("/overview", response_model=CorpusOverview)
def overview(store: AnalysisStore = Depends(get_ready_store)) -> dict:
    return store.overview()


@router.get("/categories", response_model=list[str])
def categories(store: AnalysisStore = Depends(get_ready_store)) -> list[str]:
    return store.categories()

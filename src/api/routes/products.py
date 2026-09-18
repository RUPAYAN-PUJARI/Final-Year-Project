"""Product listing, report, network and timeline."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.deps import get_ready_store
from src.api.schemas import Network, ProductPage, ProductReport, Timeline
from src.api.store import AnalysisStore

router = APIRouter(prefix="/products", tags=["products"])


@router.get("", response_model=ProductPage)
def list_products(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    search: str | None = None,
    category: str | None = None,
    sort: str = Query("review_count"),
    descending: bool = True,
    store: AnalysisStore = Depends(get_ready_store),
) -> dict:
    return store.products(
        page=page, size=page_size, search=search, sort=sort, descending=descending, category=category
    )


@router.get("/{product_id}/report", response_model=ProductReport)
def product_report(
    product_id: str,
    refresh: bool = Query(False, description="Bypass the cached report and recompute."),
    store: AnalysisStore = Depends(get_ready_store),
) -> dict:
    try:
        return store.report(product_id, refresh=refresh)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown product {product_id!r}")


@router.get("/{product_id}/network", response_model=Network)
def product_network(
    product_id: str,
    max_nodes: int | None = Query(None, ge=20, le=2000),
    store: AnalysisStore = Depends(get_ready_store),
) -> dict:
    try:
        return store.network(product_id, max_nodes=max_nodes)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown product {product_id!r}")


@router.get("/{product_id}/timeline", response_model=Timeline)
def product_timeline(
    product_id: str, store: AnalysisStore = Depends(get_ready_store)
) -> dict:
    try:
        return store.timeline(product_id)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown product {product_id!r}")

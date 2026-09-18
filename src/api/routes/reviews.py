"""Per-review listing and SHAP explanation."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from src.api.deps import get_ready_store
from src.api.schemas import Explanation, ReviewPage
from src.api.store import AnalysisStore
from src.logging_conf import get_logger

log = get_logger(__name__)

router = APIRouter(tags=["reviews"])


@router.get("/products/{product_id}/reviews", response_model=ReviewPage)
def product_reviews(
    product_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    sort: str = Query("timestamp"),
    descending: bool = True,
    max_weight: float | None = Query(None, ge=0.0, le=1.0, description="Only reviews at or below this weight."),
    store: AnalysisStore = Depends(get_ready_store),
) -> dict:
    try:
        return store.reviews(
            product_id,
            page=page,
            size=page_size,
            sort=sort,
            descending=descending,
            max_weight=max_weight,
        )
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown product {product_id!r}")


@router.get("/reviews/{review_id}/explanation", response_model=Explanation)
def review_explanation(review_id: str, store: AnalysisStore = Depends(get_ready_store)) -> dict:
    try:
        return store.explanation(review_id)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown review {review_id!r}")
    except FileNotFoundError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc))
    except Exception as exc:  # pragma: no cover - explainer backend failures
        log.exception("explanation failed for %s", review_id)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, f"Could not build an explanation: {exc}"
        )

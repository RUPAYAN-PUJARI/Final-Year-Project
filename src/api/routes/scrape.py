"""Scraping endpoints.

A scrape is dispatched to a worker and polled, like a run: walking several
pages politely takes longer than a request should stay open.

`src.scraping` is imported inside the handlers, never at module level, so
importing the API does not pull in the optional HTML stack. Every other
endpoint keeps working whether or not the scraper's dependencies are present.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.deps import get_settings
from src.api.schemas import (
    ProductScrapeRequest,
    ProductSearchRequest,
    ScrapeJobStatus,
    ScrapeRequest,
    ScrapeTargets,
    Storefronts,
)
from src.config import Config

router = APIRouter(prefix="/scrape", tags=["scrape"])

_manager = None


def manager(cfg: Config):
    """One manager per process, created on first use."""
    global _manager
    if _manager is None:
        from src.scraping.jobs import ScrapeManager

        _manager = ScrapeManager(cfg)
    return _manager


@router.get("/targets", response_model=ScrapeTargets)
def targets(cfg: Config = Depends(get_settings)) -> dict:
    """The sites configured in config.yaml, and whether they are still placeholders."""
    return {
        "max_pages": cfg.scraping.max_pages,
        "delay": cfg.scraping.delay,
        "targets": [
            {
                "name": t.name,
                "url": t.url,
                "licence": t.licence,
                "licence_source": t.licence_source,
                "is_placeholder": t.is_placeholder,
            }
            for t in cfg.scraping.targets
        ],
    }


@router.post("", status_code=status.HTTP_202_ACCEPTED, response_model=ScrapeJobStatus)
def start(body: ScrapeRequest, cfg: Config = Depends(get_settings)) -> dict:
    if not body.url.lower().startswith(("http://", "https://")):
        raise HTTPException(status_code=422, detail="The URL must start with http:// or https://.")
    if "example.invalid" in body.url:
        raise HTTPException(
            status_code=422,
            detail="That is the placeholder URL from config/config.yaml. Put in the listing you want scraped.",
        )
    job = manager(cfg).submit(
        body.url,
        display_name=body.display_name,
        licence=body.licence,
        licence_source=body.licence_source,
        max_pages=body.max_pages or cfg.scraping.max_pages,
        delay=cfg.scraping.delay if body.delay is None else body.delay,
    )
    return job.as_dict()


@router.get("/storefronts", response_model=Storefronts)
def storefronts(cfg: Config = Depends(get_settings)) -> dict:
    """The sites a product-name search will ask."""
    return {
        "max_reviews_per_product": cfg.scraping.max_reviews_per_product,
        "storefronts": [
            {
                "id": s.id,
                "name": s.name,
                "url": s.url,
                "dialect": s.dialect,
                "licence": s.licence,
                "licence_source": s.licence_source,
            }
            for s in cfg.scraping.active_storefronts
        ],
    }


@router.post("/search", status_code=status.HTTP_202_ACCEPTED, response_model=ScrapeJobStatus)
def search(body: ProductSearchRequest, cfg: Config = Depends(get_settings)) -> dict:
    """Start a product-name search across the storefronts.

    A job rather than a plain response: a cold storefront can take twenty
    seconds to answer, which is far too long to hold a request open.
    """
    if not cfg.scraping.active_storefronts:
        raise HTTPException(
            status_code=422,
            detail="No storefronts are configured. Add them under scraping.storefronts in config/config.yaml.",
        )
    return manager(cfg).submit_search(body.query.strip(), refresh=body.refresh).as_dict()


@router.post("/product", status_code=status.HTTP_202_ACCEPTED, response_model=ScrapeJobStatus)
def product(body: ProductScrapeRequest, cfg: Config = Depends(get_settings)) -> dict:
    """Pull the chosen products' reviews into one corpus, ready to analyse."""
    known = {s.id for s in cfg.scraping.active_storefronts}
    unknown = sorted({sel.site_id for sel in body.selections} - known)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"No storefront configured with id(s) {unknown}. Known: {sorted(known)}.",
        )
    job = manager(cfg).submit_product(
        [sel.model_dump() for sel in body.selections],
        query=body.query.strip(),
        display_name=body.display_name.strip(),
        max_reviews=body.max_reviews,
    )
    return job.as_dict()


@router.get("", response_model=list[ScrapeJobStatus])
def history(cfg: Config = Depends(get_settings)) -> list[dict]:
    return [job.as_dict() for job in manager(cfg).list()]


@router.get("/{job_id}", response_model=ScrapeJobStatus)
def get_job(job_id: str, cfg: Config = Depends(get_settings)) -> dict:
    job = manager(cfg).get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"No scrape job {job_id!r}.")
    return job.as_dict()

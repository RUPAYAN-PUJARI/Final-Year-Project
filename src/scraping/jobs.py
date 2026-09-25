"""Scrapes as background jobs, so the browser is never left on a dead request.

A scrape walks several pages and waits politely between them, which is far too
long for a synchronous request to sit open. Jobs are dispatched to a single
worker — one scrape at a time, so the target site is never hit in parallel —
and the browser polls for progress exactly as it does for a run.

Jobs are in-memory and deliberately not persisted: the *output* of a scrape is
a registered dataset, and that is the durable artefact. A job record is only
the story of how it went.
"""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from src.config import Config
from src.logging_conf import get_logger

log = get_logger(__name__)

STATUSES = ("queued", "running", "done", "failed")


@dataclass
class ScrapeJob:
    job_id: str
    url: str
    display_name: str
    #: 'url' walks a listing page; 'search' looks a product name up across the
    #: storefronts; 'product' pulls the reviews of the products then chosen.
    kind: str = "url"
    status: str = "queued"
    message: str = "Waiting to start"
    dataset_id: str | None = None
    report: dict[str, Any] | None = None
    error: str | None = None
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    finished_at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "url": self.url,
            "display_name": self.display_name,
            "kind": self.kind,
            "status": self.status,
            "message": self.message,
            "dataset_id": self.dataset_id,
            "report": self.report,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class ScrapeManager:
    """Runs one scrape at a time and remembers how each went."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._jobs: dict[str, ScrapeJob] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trustlens-scrape")

    # -- dispatch ---------------------------------------------------------

    def _start(self, kind: str, url: str, display_name: str, work) -> ScrapeJob:
        """Queue `work` and return the job record straight away.

        `work(job, report)` does the job and returns `(dataset_id, report_dict,
        message)`. Every kind of job shares this so that status, timing and
        failure reporting are written once and cannot drift apart between them.
        """
        job = ScrapeJob(
            job_id=f"scrape-{uuid.uuid4().hex[:10]}", url=url,
            display_name=display_name, kind=kind,
        )
        with self._lock:
            self._jobs[job.job_id] = job
        self._pool.submit(self._run, job.job_id, work)
        return job

    def submit(
        self,
        url: str,
        *,
        display_name: str,
        licence: str,
        licence_source: str,
        max_pages: int,
        delay: float,
    ) -> ScrapeJob:
        """Walk a review listing at a URL."""

        def work(job: ScrapeJob):
            from src.scraping.ingest import scrape_to_dataset

            self._set(job.job_id, message=f"Fetching {job.url}")
            entry, report = scrape_to_dataset(
                self.cfg, job.url, display_name=job.display_name, licence=licence,
                licence_source=licence_source, max_pages=max_pages, delay=delay,
            )
            return (
                entry.id,
                report.as_dict(),
                f"{report.reviews_found:,} reviews from {report.pages_fetched} page(s)",
            )

        return self._start("url", url, display_name, work)

    def submit_search(self, query: str, *, refresh: bool = False) -> ScrapeJob:
        """Look a product name up across every enabled storefront."""

        def work(job: ScrapeJob):
            from src.scraping import storefronts as sf

            def announce(site_name: str) -> None:
                self._set(job.job_id, message=f"Searching {site_name}")

            result = sf.search(self.cfg, query, refresh=refresh, on_site=announce)
            reachable = [s for s in result.sites if not s.error]
            if not reachable:
                raise RuntimeError(
                    "no storefront could be reached. They may be asleep — free hosting "
                    "spins down when idle — so try once more in a minute."
                )
            message = (
                f"{len(result.hits)} match(es) across {len(reachable)} storefront(s)"
                if result.hits
                else f"No product matching {query!r} on {len(reachable)} storefront(s)"
            )
            return None, result.as_dict(), message

        return self._start("search", "", query, work)

    def submit_product(
        self,
        selections: list[dict],
        *,
        query: str = "",
        display_name: str = "",
        max_reviews: int | None = None,
    ) -> ScrapeJob:
        """Pull the chosen products' reviews into one stored corpus."""

        def work(job: ScrapeJob):
            from src.scraping.ingest import product_to_dataset

            def progress(label: str, count: int) -> None:
                self._set(job.job_id, message=f"{label} — {count:,} reviews so far")

            entry, report = product_to_dataset(
                self.cfg, selections, query=query, display_name=display_name,
                max_reviews=max_reviews, on_progress=progress,
            )
            sites = len({p["site_id"] for p in report.products if not p.get("error")})
            return (
                entry.id,
                report.as_dict(),
                f"{report.reviews_found:,} reviews from {sites} storefront(s)",
            )

        return self._start("product", "", display_name or query, work)

    def get(self, job_id: str) -> ScrapeJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> list[ScrapeJob]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.started_at, reverse=True)

    def _set(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            for key, value in fields.items():
                setattr(job, key, value)

    def _run(self, job_id: str, work) -> None:
        job = self.get(job_id)
        assert job is not None
        self._set(job_id, status="running", message="Starting")
        try:
            dataset_id, report, message = work(job)
            self._set(
                job_id,
                status="done",
                dataset_id=dataset_id,
                report=report,
                message=message,
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            log.info("scrape job %s (%s) finished: %s", job_id, job.kind, message)
        except Exception as exc:  # noqa: BLE001 - the reason belongs in the job, not a traceback
            self._set(
                job_id,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                message="The job did not finish",
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            log.warning("scrape job %s (%s) failed: %s", job_id, job.kind, exc)

"""FastAPI application (BUILD_SPEC §7.7, SPEC_v3 §4).

    uvicorn src.api.main:app --reload
    python -m src.cli serve

Everything sits under ``/api/v1``. Interactive docs at ``/docs``.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src import __version__
from src.api.deps import get_manager, get_settings
from src.api.routes import compare, datasets, runs, scrape, system
from src.logging_conf import get_logger, setup_logging

log = get_logger(__name__)

API_PREFIX = "/api/v1"
#: Seconds a shutdown waits for the running analysis to reach a checkpoint.
SHUTDOWN_GRACE = 30.0

DESCRIPTION = """
A corpus auditing instrument for public e-commerce review datasets.

Pick a dataset and slice, start a run, and every review gets a calibrated
credibility weight `w ∈ [0, 1]` and a sentiment polarity `s ∈ [-1, 1]`. The
headline numbers follow from those two:

* `S_naive` — the unweighted mean, what a conventional star average reports
* `S_trust` — the credibility-weighted mean
* `Δ` — `S_naive − S_trust`, the manipulation index
* `E` — `mean(1 − w)`, the share of the corpus the model declines to trust

Δ is only comparable between runs scored by the same instrument under the same
feature plan; `POST /compare` says when it is not.

**These are statistical estimates, not findings of fraud.** A low weight means
the system observed patterns that often accompany inauthentic reviews. Reviewer
identifiers are pseudonymised in every response.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    manager = get_manager()
    # A run the user started survives a restart: anything left queued or
    # running by the previous process goes back on the queue (SPEC_v3 §7, V4).
    manager.resume()
    yield
    # Interrupt the running analysis and wait (briefly) for it to stop, so the
    # process actually exits and the run is left queued to resume. Without
    # this the web server stopped and the analysis carried on invisibly.
    if not await asyncio.to_thread(manager.shutdown, SHUTDOWN_GRACE):
        log.warning("the running analysis did not stop within %ss; it will be resumed next start", SHUTDOWN_GRACE)


app = FastAPI(
    title="TrustLens API",
    description=DESCRIPTION,
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    openapi_url="/openapi.json",
)

_cfg = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cfg.api.cors_origins,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1):\d+",
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(system.router, prefix=API_PREFIX)
app.include_router(datasets.router, prefix=API_PREFIX)
app.include_router(runs.router, prefix=API_PREFIX)
app.include_router(compare.router, prefix=API_PREFIX)
app.include_router(scrape.router, prefix=API_PREFIX)


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {
        "name": "TrustLens",
        "version": __version__,
        "docs": "/docs",
        "api": API_PREFIX,
    }

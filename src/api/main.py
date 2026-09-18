"""FastAPI application (BUILD_SPEC §7.7).

    uvicorn src.api.main:app --reload
    python -m src.cli serve

Everything sits under ``/api/v1``. Interactive docs at ``/docs``.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src import __version__
from src.api.deps import get_settings, get_store
from src.api.routes import health, ingest, products, reviews
from src.logging_conf import get_logger, setup_logging

log = get_logger(__name__)

API_PREFIX = "/api/v1"

DESCRIPTION = """
Trust-weighted sentiment analysis of e-commerce product reviews.

Every review carries a calibrated credibility weight `w ∈ [0, 1]` and a sentiment
polarity `s ∈ [-1, 1]`. The headline numbers follow from those two:

* `S_naive` — the unweighted mean, what a conventional star average reports
* `S_trust` — the credibility-weighted mean
* `Δ` — `S_naive − S_trust`, the manipulation index
* `E` — `mean(1 − w)`, the share of the corpus the model declines to trust

**These are statistical estimates, not findings of fraud.** A low weight means
the system observed patterns that often accompany inauthentic reviews. Reviewer
identifiers are pseudonymised in every response.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    store = get_store()
    if store.ready:
        log.info("API ready: %d reviews loaded", len(store.scored))
    else:
        log.warning("API started without a corpus: %s", store.load_error)
    yield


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
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix=API_PREFIX)
app.include_router(products.router, prefix=API_PREFIX)
app.include_router(reviews.router, prefix=API_PREFIX)
app.include_router(ingest.router, prefix=API_PREFIX)


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request: Request, exc: RuntimeError) -> JSONResponse:
    """Surface "no corpus loaded" as a 503 with the command that fixes it."""
    log.warning("runtime error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {
        "name": "TrustLens",
        "version": __version__,
        "docs": "/docs",
        "api": API_PREFIX,
    }

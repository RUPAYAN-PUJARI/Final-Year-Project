"""Shared dependencies.

The analysis store is a process-level singleton: loading the scored corpus takes
a second or two and every request reads the same immutable frame.
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, HTTPException, status

from src.api.store import AnalysisStore
from src.config import Config, get_config


@lru_cache(maxsize=1)
def get_settings() -> Config:
    return get_config()


@lru_cache(maxsize=1)
def _store() -> AnalysisStore:
    store = AnalysisStore(get_settings())
    store.load()
    return store


def get_store() -> AnalysisStore:
    return _store()


def get_ready_store(store: AnalysisStore = Depends(get_store)) -> AnalysisStore:
    """Store guaranteed to hold a corpus, or a 503 explaining what to run."""
    if not store.ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                store.load_error
                or "No scored corpus is loaded. Run `python -m src.cli pipeline`, then restart the API."
            ),
        )
    return store

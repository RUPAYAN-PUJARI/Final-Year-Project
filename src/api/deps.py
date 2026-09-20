"""Shared dependencies: one config, one run store, one run manager per process."""

from __future__ import annotations

from functools import lru_cache

from fastapi import HTTPException, status

from src.config import Config, get_config
from src.instrument import Instrument, InstrumentMissing
from src.runs.executor import RunManager
from src.runs.store import RunStore


@lru_cache(maxsize=1)
def get_settings() -> Config:
    return get_config()


@lru_cache(maxsize=1)
def get_store() -> RunStore:
    return RunStore.for_config(get_settings())


@lru_cache(maxsize=1)
def get_manager() -> RunManager:
    return RunManager(get_settings(), get_store())


def get_instrument() -> Instrument:
    """The instrument, or a 503 naming the command that builds it."""
    try:
        return get_manager().instrument()
    except InstrumentMissing as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc

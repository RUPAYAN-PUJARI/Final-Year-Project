"""SQLite persistence for report caching and ingestion jobs.

SQLAlchemy Core, so moving to Postgres is a connection-string change and
nothing else (BUILD_SPEC §3). Full analysis of a large product is not a
request-time operation, so reports are computed once and cached here, keyed by
product id and invalidated when new data is ingested.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    delete,
    select,
)
from sqlalchemy.engine import Engine

from src.config import Config
from src.logging_conf import get_logger

log = get_logger(__name__)

metadata = MetaData()

report_cache = Table(
    "report_cache",
    metadata,
    Column("product_id", String(64), primary_key=True),
    Column("payload", Text, nullable=False),
    Column("computed_at", DateTime(timezone=True), nullable=False),
    Column("review_count", Integer, nullable=False),
)

ingest_jobs = Table(
    "ingest_jobs",
    metadata,
    Column("job_id", String(64), primary_key=True),
    Column("status", String(24), nullable=False),
    Column("filename", String(255)),
    Column("rows_in", Integer, default=0),
    Column("rows_accepted", Integer, default=0),
    Column("message", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)


def make_engine(cfg: Config) -> Engine:
    engine = create_engine(cfg.api.resolved_db_url(), future=True)
    metadata.create_all(engine)
    return engine


def _now() -> datetime:
    return datetime.now(timezone.utc)


# --- report cache ----------------------------------------------------------


def get_cached_report(engine: Engine, product_id: str) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(
            select(report_cache.c.payload).where(report_cache.c.product_id == product_id)
        ).first()
    return json.loads(row[0]) if row else None


def put_cached_report(engine: Engine, product_id: str, payload: dict, review_count: int) -> None:
    with engine.begin() as conn:
        conn.execute(delete(report_cache).where(report_cache.c.product_id == product_id))
        conn.execute(
            report_cache.insert().values(
                product_id=product_id,
                payload=json.dumps(payload, default=str),
                computed_at=_now(),
                review_count=review_count,
            )
        )


def clear_report_cache(engine: Engine) -> int:
    """Called after ingestion — every cached report is now stale."""
    with engine.begin() as conn:
        result = conn.execute(delete(report_cache))
    log.info("report cache cleared (%s rows)", result.rowcount)
    return int(result.rowcount or 0)


# --- ingestion jobs --------------------------------------------------------


def create_job(engine: Engine, job_id: str, filename: str) -> None:
    with engine.begin() as conn:
        conn.execute(
            ingest_jobs.insert().values(
                job_id=job_id,
                status="pending",
                filename=filename,
                rows_in=0,
                rows_accepted=0,
                message="Queued.",
                created_at=_now(),
                updated_at=_now(),
            )
        )


def update_job(engine: Engine, job_id: str, **fields: Any) -> None:
    with engine.begin() as conn:
        conn.execute(
            ingest_jobs.update().where(ingest_jobs.c.job_id == job_id).values(updated_at=_now(), **fields)
        )


def get_job(engine: Engine, job_id: str) -> dict | None:
    with engine.connect() as conn:
        row = conn.execute(select(ingest_jobs).where(ingest_jobs.c.job_id == job_id)).mappings().first()
    return dict(row) if row else None

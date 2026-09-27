"""Run persistence (SPEC_v3 §4).

Every run is a row in SQLite (behind SQLAlchemy, so Postgres is a connection
string away) plus a directory ``data/runs/{run_id}/`` holding its scored
reviews, feature matrix and full report. The row is what the history list and
the comparison view read; the directory is what the results view reads.

A run records everything that makes its Δ a particular claim: dataset, slice,
requested and actual sample size, seed, the instrument that scored it, and the
exact feature plan. The comparison view (§6.4) is built from nothing else.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, get_args

from sqlalchemy import (
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    select,
    update,
)
from sqlalchemy.engine import Engine

from src.config import Config

#: The run vocabulary, defined once. ``src/api/schemas.py`` types its wire
#: contract from these, so the API cannot drift from what the store writes.
Status = Literal["queued", "running", "done", "failed", "cancelled"]
Stage = Literal["queued", "loading", "extracting", "scoring", "aggregating", "done"]
STATUSES: tuple[str, ...] = get_args(Status)
STAGES: tuple[str, ...] = get_args(Stage)

metadata = MetaData()

runs = Table(
    "runs",
    metadata,
    Column("run_id", String(40), primary_key=True),
    Column("dataset_id", String(120), nullable=False, index=True),
    Column("slice_id", String(120), nullable=False),
    Column("sample_size", Integer, nullable=True),  # requested; null = the whole slice
    Column("families", Text, nullable=True),  # JSON list, null = config/features.yaml
    Column("seed", Integer, nullable=False),
    Column("status", String(16), nullable=False),
    Column("stage", String(16), nullable=False),
    Column("progress", Float, nullable=False, default=0.0),
    Column("message", Text, nullable=True),
    Column("error", Text, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("started_at", DateTime(timezone=True), nullable=True),
    Column("finished_at", DateTime(timezone=True), nullable=True),
    Column("summary", Text, nullable=True),  # JSON: the headline numbers, for lists and comparison
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class RunRecord:
    run_id: str
    dataset_id: str
    slice_id: str
    sample_size: int | None
    families: list[str] | None
    seed: int
    status: Status
    stage: Stage
    progress: float
    message: str | None
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    summary: dict[str, Any] | None

    @classmethod
    def from_row(cls, row: Any) -> "RunRecord":
        data = dict(row._mapping)
        data["families"] = json.loads(data["families"]) if data["families"] else None
        data["summary"] = json.loads(data["summary"]) if data["summary"] else None
        return cls(**data)

    def as_dict(self) -> dict[str, Any]:
        out = dict(self.__dict__)
        for key in ("created_at", "started_at", "finished_at"):
            out[key] = out[key].isoformat() if out[key] else None
        return out


class RunStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        metadata.create_all(engine)

    @classmethod
    def for_config(cls, cfg: Config) -> "RunStore":
        url = cfg.api.resolved_db_url(cfg.paths.runs)
        engine = create_engine(url, future=True, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
        return cls(engine)

    def create(
        self, *, dataset_id: str, slice_id: str, sample_size: int | None, seed: int, families: list[str] | None = None
    ) -> RunRecord:
        run_id = f"run-{_now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        with self.engine.begin() as conn:
            conn.execute(
                runs.insert().values(
                    run_id=run_id,
                    dataset_id=dataset_id,
                    slice_id=slice_id,
                    sample_size=sample_size,
                    families=json.dumps(families) if families is not None else None,
                    seed=seed,
                    status="queued",
                    stage="queued",
                    progress=0.0,
                    message="Waiting to start",
                    created_at=_now(),
                )
            )
        return self.get(run_id)

    def get(self, run_id: str) -> RunRecord:
        with self.engine.connect() as conn:
            row = conn.execute(select(runs).where(runs.c.run_id == run_id)).first()
        if row is None:
            raise KeyError(f"no run {run_id!r}")
        return RunRecord.from_row(row)

    def list(self, *, status: str | None = None) -> list[RunRecord]:
        query = select(runs).order_by(runs.c.created_at.desc())
        if status:
            query = query.where(runs.c.status == status)
        with self.engine.connect() as conn:
            return [RunRecord.from_row(r) for r in conn.execute(query)]

    def update(self, run_id: str, **fields: Any) -> None:
        if "summary" in fields and fields["summary"] is not None:
            fields["summary"] = json.dumps(fields["summary"], default=str)
        with self.engine.begin() as conn:
            conn.execute(update(runs).where(runs.c.run_id == run_id).values(**fields))

    def start(self, run_id: str) -> None:
        self.update(run_id, status="running", stage="loading", progress=0.0, started_at=_now(), error=None)

    def finish(self, run_id: str, summary: dict) -> None:
        self.update(run_id, status="done", stage="done", progress=1.0, message="Finished",
                    finished_at=_now(), summary=summary)

    def fail(self, run_id: str, error: str) -> None:
        self.update(run_id, status="failed", message="Failed", error=error, finished_at=_now())

    def cancel(self, run_id: str, message: str = "Cancelled") -> None:
        """Ended at the user's request. Final: it is not resumed."""
        self.update(run_id, status="cancelled", message=message, finished_at=_now())

    def interrupt(self, run_id: str) -> None:
        """Stopped by a server shutdown. Back on the queue to resume on the next start.

        Stage and progress go back to the start because the run re-executes
        from the top; the work it had finished is not repeated, because
        embeddings and surprisal scores are saved as they are computed.
        """
        self.update(run_id, status="queued", stage="queued", progress=0.0,
                    message="Interrupted by a server shutdown; resumes, keeping its saved work, "
                            "when the server starts again")

    def unfinished(self) -> list[RunRecord]:
        return [r for r in self.list() if r.status in ("queued", "running")]

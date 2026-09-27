"""Local parquet cache of materialised slices (SPEC_v3 §3.1).

``data/cache/{dataset_id}/{slice_id}.parquet`` holds the slice after
normalisation and validation. A ``.meta.json`` sidecar records what was read
and what was dropped, and why. That sidecar is the load report every run
carries.

A second run of the same slice never re-downloads. Two cases re-materialise:
an explicit ``refresh``, or a request for more rows than a *partial* cache holds.
Partial caches exist only for streamed sources, where a slice can run to tens of
millions of reviews; those are materialised up to
``datasets.stream_pool_rows``, and the sidecar says so, so a run can state
that its sample came from the first N reviews of the stream.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import Config
from src.data import schema
from src.data.normalise import normalise
from src.datasets.base import DatasetAdapter, DatasetError, capability_mismatches
from src.logging_conf import get_logger, timed

log = get_logger(__name__)


@dataclass(frozen=True)
class Materialised:
    path: Path
    meta: dict[str, Any]

    @property
    def rows(self) -> int:
        return int(self.meta["rows_out"])

    @property
    def complete(self) -> bool:
        return bool(self.meta["complete"])

    def read(self) -> pd.DataFrame:
        return schema.coerce(pd.read_parquet(self.path))


def slice_path(cfg: Config, dataset_id: str, slice_id: str) -> Path:
    return cfg.paths.cache / dataset_id / f"{slice_id}.parquet"


def _meta_path(path: Path) -> Path:
    return path.with_suffix(".meta.json")


def cached(
    cfg: Config, dataset_id: str, slice_id: str, *, adapter: DatasetAdapter | None = None
) -> Materialised | None:
    """The cached slice, if there is one.

    Given the adapter, a slice written by an older revision of it counts as
    absent: the adapter has since changed what it produces. Caches from before
    revisions were recorded count as revision 1.
    """
    path = slice_path(cfg, dataset_id, slice_id)
    meta = _meta_path(path)
    if not (path.exists() and meta.exists()):
        return None
    found = Materialised(path, json.loads(meta.read_text(encoding="utf-8")))
    if adapter is not None and found.meta.get("adapter_revision", 1) != adapter.REVISION:
        log.info(
            "cache stale: %s/%s was written by adapter revision %s, now %s",
            dataset_id, slice_id, found.meta.get("adapter_revision", 1), adapter.REVISION,
        )
        return None
    return found


def materialise(
    cfg: Config,
    adapter: DatasetAdapter,
    slice_id: str,
    *,
    limit: int | None = None,
    refresh: bool = False,
) -> Materialised:
    """Load, normalise, validate and cache a slice. Idempotent.

    `limit` caps the rows read from the source. A cache that is complete, or
    already holds at least `limit` rows, is reused without touching the source.
    """
    existing = None if refresh else cached(cfg, adapter.id, slice_id, adapter=adapter)
    if existing is not None and (existing.complete or (limit is not None and existing.meta["rows_in"] >= limit)):
        log.info("cache hit: %s/%s (%d rows)", adapter.id, slice_id, existing.rows)
        return existing

    caps = adapter.capabilities()
    with timed(log, f"materialise {adapter.id}/{slice_id}") as timing:
        batches = list(adapter.load(slice_id, limit))
        if not batches:
            raise DatasetError(f"{adapter.id}/{slice_id}: the source yielded no rows")
        raw = pd.concat(batches, ignore_index=True)
        clean, report = normalise(raw, capabilities=caps, min_body_tokens=cfg.data.min_body_tokens)
        clean = schema.coerce(clean, capabilities=caps)
        schema.validate(clean, capabilities=caps, name=f"{adapter.id}/{slice_id}")
        timing["rows"] = len(clean)

    rows_read = len(raw) + sum(adapter.source_drops.values())
    meta = {
        "dataset_id": adapter.id,
        "slice_id": slice_id,
        "adapter_revision": adapter.REVISION,
        "materialised_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_in": len(raw),
        "rows_read_from_source": rows_read,
        "rows_out": len(clean),
        # A limited read that came back short means the slice ran out first.
        "complete": limit is None or len(raw) < limit,
        "limit": limit,
        "drop_reasons": {**adapter.source_drops, **report.drop_reasons},
        "notes": adapter.source_notes + report.notes,
        "capabilities": caps.as_dict(),
        "licence": adapter.licence,
        "citation": adapter.citation,
        "null_rates": schema.null_report(clean).to_dict(orient="records"),
    }

    path = slice_path(cfg, adapter.id, slice_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(path, index=False)
    _meta_path(path).write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    log.info("cached %s/%s: %d rows -> %s", adapter.id, slice_id, len(clean), path)
    return Materialised(path, meta)


def verify(cfg: Config, adapter: DatasetAdapter, slice_id: str, *, rows: int | None) -> dict[str, Any]:
    """Materialise a slice and check it against the adapter's declaration.

    The V1 and V3 gates: rows load, the contract validates, and every
    capability flag the catalogue declares is what the data actually shows.
    """
    mat = materialise(cfg, adapter, slice_id, limit=rows)
    frame = mat.read()
    schema.validate(frame, capabilities=adapter.capabilities(), name=f"{adapter.id}/{slice_id}")
    mismatches = capability_mismatches(adapter.capabilities(), frame)
    return {
        "dataset_id": adapter.id,
        "slice_id": slice_id,
        "rows_read": mat.meta["rows_read_from_source"],
        "rows_kept": mat.rows,
        "products": int(frame["product_id"].nunique()),
        "reviewers": int(frame["reviewer_id"].nunique()),
        "drop_reasons": {k: v for k, v in mat.meta["drop_reasons"].items() if v},
        "notes": mat.meta["notes"],
        "capability_mismatches": mismatches,
        "passed": not mismatches,
    }

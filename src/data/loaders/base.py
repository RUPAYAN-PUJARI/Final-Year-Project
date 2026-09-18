"""Loader interface (BUILD_SPEC §7.1).

Large dumps are streamed in chunks; nothing here ever reads a multi-gigabyte
file into memory in one call.
"""

from __future__ import annotations

import gzip
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from src.data import schema
from src.logging_conf import get_logger

log = get_logger(__name__)

DEFAULT_CHUNK = 50_000


class LoaderError(RuntimeError):
    """Raised when a source cannot supply the contract's required fields."""


class BaseLoader(ABC):
    """Base class for every dataset loader.

    Subclasses implement :meth:`iter_raw`, yielding raw DataFrames of any shape,
    and :meth:`to_contract`, mapping one raw chunk onto the §5 columns.
    :meth:`load` handles chunking, coercion, validation and the row limit.
    """

    name: str = "base"
    source: str = "user_upload"

    @abstractmethod
    def iter_raw(self, path: Path, chunk_size: int) -> Iterator[pd.DataFrame]:
        """Yield raw chunks from `path`."""

    @abstractmethod
    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Map one raw chunk onto the review contract columns."""

    def load(
        self,
        path: str | Path,
        limit: int | None = None,
        *,
        chunk_size: int = DEFAULT_CHUNK,
        validate: bool = True,
    ) -> pd.DataFrame:
        """Load up to `limit` rows, validated against :mod:`src.data.schema`."""
        path = Path(path)
        if not path.exists():
            raise LoaderError(f"{self.name}: path does not exist: {path}")

        frames: list[pd.DataFrame] = []
        total = 0
        for raw in self.iter_raw(path, chunk_size):
            if raw.empty:
                continue
            mapped = schema.coerce(self.to_contract(raw))
            frames.append(mapped)
            total += len(mapped)
            log.debug("%s: %d rows accumulated", self.name, total)
            if limit is not None and total >= limit:
                break

        if not frames:
            raise LoaderError(f"{self.name}: no rows read from {path}")

        df = pd.concat(frames, ignore_index=True)
        if limit is not None:
            df = df.head(limit)
        df = schema.coerce(df)

        self._assert_required_present(df)
        if validate:
            schema.validate(df, name=f"{self.name} loader output")
        log.info("%s: loaded %d rows from %s", self.name, len(df), path.name)
        return df

    def _assert_required_present(self, df: pd.DataFrame) -> None:
        """Fail loudly when the source cannot supply an unfabricatable field."""
        for col in ("reviewer_id", "timestamp"):
            if col not in df.columns or df[col].isna().all():
                raise LoaderError(
                    f"{self.name}: source supplies no usable {col!r}. The behavioural and "
                    "temporal feature families are unrecoverable without it, and filling it "
                    "synthetically would fabricate evidence (BUILD_SPEC §5). Use this dataset "
                    "for the sentiment branch only."
                )

    # -- helpers shared by the concrete loaders --------------------------------

    @staticmethod
    def open_text(path: Path):
        """Open plain or gzipped text transparently."""
        if path.suffix == ".gz":
            return gzip.open(path, "rt", encoding="utf-8", errors="replace")
        return path.open("r", encoding="utf-8", errors="replace")

    def iter_jsonl(self, path: Path, chunk_size: int) -> Iterator[pd.DataFrame]:
        """Stream a (possibly gzipped) JSON-lines file in chunks."""
        buf: list[dict[str, Any]] = []
        with self.open_text(path) as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    buf.append(json.loads(line))
                except json.JSONDecodeError:
                    if line_no <= 5:
                        log.warning("%s: unparseable JSON at line %d, skipping", self.name, line_no)
                    continue
                if len(buf) >= chunk_size:
                    yield pd.DataFrame(buf)
                    buf = []
        if buf:
            yield pd.DataFrame(buf)

    @staticmethod
    def first_present(raw: pd.DataFrame, *candidates: str) -> pd.Series | None:
        """Return the first of `candidates` present in `raw`, else None."""
        for c in candidates:
            if c in raw.columns:
                return raw[c]
        return None

"""The dataset catalogue: id -> adapter (SPEC_v3 §2, §3).

Two sources are merged:

* ``src/datasets/catalogue.yaml``: the curated public corpora, each with a
  verified licence and citation;
* ``<uploads>/catalogue.yaml``: CSVs a user uploaded, written at runtime by
  :mod:`src.datasets.adapters.user_upload`.

The picker sees only entries with no :attr:`CatalogueEntry.blocked_reason`.
Blocked entries are still listed by :meth:`Registry.withheld`, so the UI can say
*why* a corpus is missing rather than letting it silently not exist.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import yaml

from src.config import Config
from src.datasets.base import CatalogueEntry, DatasetAdapter, DatasetCapabilities, DatasetError, Slice

CATALOGUE_PATH = Path(__file__).with_name("catalogue.yaml")
UPLOADS_CATALOGUE = "catalogue.yaml"


class DatasetBlocked(DatasetError):
    """Raised when a withheld dataset is requested for analysis."""


def parse_entry(raw: dict[str, Any]) -> CatalogueEntry:
    """Build a :class:`CatalogueEntry` from one YAML mapping."""
    try:
        caps = DatasetCapabilities(**raw["capabilities"])
        slices = tuple(Slice(**s) for s in raw["slices"])
        return CatalogueEntry(
            id=raw["id"],
            display_name=raw["display_name"],
            adapter=raw["adapter"],
            source=raw["source"],
            licence=str(raw.get("licence") or ""),
            licence_source=str(raw.get("licence_source") or ""),
            citation=str(raw.get("citation") or "").strip(),
            homepage=str(raw.get("homepage") or ""),
            description=" ".join(str(raw.get("description") or "").split()),
            capabilities=caps,
            slices=slices,
            notes=tuple(" ".join(str(n).split()) for n in raw.get("notes") or ()),
            options=dict(raw.get("options") or {}),
        )
    except KeyError as exc:
        raise ValueError(f"catalogue entry {raw.get('id', '?')!r} is missing field {exc}") from exc


def read_catalogue(path: Path) -> list[CatalogueEntry]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as fh:
        payload = yaml.safe_load(fh) or {}
    return [parse_entry(raw) for raw in payload.get("datasets") or []]


def resolve_adapter_class(spec: str) -> type[DatasetAdapter]:
    """``"module.path:ClassName"``, or ``"file:ClassName"`` under ``adapters/``."""
    module_name, _, class_name = spec.partition(":")
    if not class_name:
        raise ValueError(f"adapter spec {spec!r} must look like 'module:Class'")
    if "." not in module_name:
        module_name = f"src.datasets.adapters.{module_name}"
    cls = getattr(importlib.import_module(module_name), class_name)
    if not (isinstance(cls, type) and issubclass(cls, DatasetAdapter)):
        raise TypeError(f"{spec} is not a DatasetAdapter")
    return cls


class Registry:
    def __init__(self, entries: list[CatalogueEntry], raw_root: Path) -> None:
        ids = [e.id for e in entries]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate dataset ids in the catalogue: {dupes}")
        self._entries = {e.id: e for e in entries}
        self.raw_root = Path(raw_root)

    @classmethod
    def from_files(cls, catalogue: Path, raw_root: Path, uploads: Path | None = None) -> "Registry":
        entries = read_catalogue(catalogue)
        if uploads is not None:
            entries += read_catalogue(uploads / UPLOADS_CATALOGUE)
        return cls(entries, raw_root)

    # -- lookup ---------------------------------------------------------------

    def entries(self) -> list[CatalogueEntry]:
        return list(self._entries.values())

    def picker(self) -> list[CatalogueEntry]:
        """What the dataset picker may offer (SPEC_v3 §3.2)."""
        return [e for e in self._entries.values() if e.blocked_reason is None]

    def withheld(self) -> list[tuple[CatalogueEntry, str]]:
        return [(e, e.blocked_reason) for e in self._entries.values() if e.blocked_reason]

    def get(self, dataset_id: str) -> CatalogueEntry:
        try:
            return self._entries[dataset_id]
        except KeyError:
            raise KeyError(
                f"unknown dataset {dataset_id!r}; the catalogue has {sorted(self._entries)}"
            ) from None

    def adapter(self, dataset_id: str, *, allow_blocked: bool = False) -> DatasetAdapter:
        """Instantiate the adapter.

        Blocked datasets refuse by default. `allow_blocked` exists for the
        capability gates and tests, which must be able to load a corpus to
        check its declaration even while its licence is unresolved. It is never
        reachable from the API.
        """
        entry = self.get(dataset_id)
        if entry.blocked_reason and not allow_blocked:
            raise DatasetBlocked(f"{dataset_id}: {entry.blocked_reason}")
        return resolve_adapter_class(entry.adapter)(entry, self.raw_root)


def registry_for(cfg: Config) -> Registry:
    """The registry for a config. Uploads are re-read on every call."""
    return Registry.from_files(CATALOGUE_PATH, cfg.paths.raw, cfg.paths.uploads)


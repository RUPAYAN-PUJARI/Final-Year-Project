"""Dataset adapter interface (SPEC_v3 §2).

An adapter turns one public corpus into batches of the review contract
(:mod:`src.data.schema`). It also *declares* what that corpus can support, and
the declaration decides which feature families run. It is not a hint.

Most public review corpora lack a usable reviewer id. Without one, the
behavioural and relational families cannot be computed at all. The failure mode
this module exists to prevent is computing them anyway and getting zeros. So:

* an adapter never emits a column its capabilities say it lacks, and never
  fills one in (no synthetic reviewer ids, no epoch-zero timestamps);
* :func:`observe_capabilities` re-derives the flags from loaded rows, so a
  declaration that has drifted from the data fails a test instead of quietly
  shaping a result.

`load` yields DataFrame batches of contract rows, not one `Review` object per
row as the §2 sketch has it. The per-row form costs a Python object per review
on corpora of half a million rows and buys nothing downstream, which is
columnar throughout.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

#: Licence strings that mean "not verified". Any of these blocks the picker.
UNVERIFIED_LICENCES = frozenset({"", "unknown", "unverified", "tbd", "none"})

SOURCES = ("huggingface", "kaggle", "url", "upload")
RATING_SCALES = ("1-5", "binary")
TIMESTAMP_RESOLUTIONS = ("second", "day")


class DatasetError(RuntimeError):
    """A corpus could not be loaded or does not match its declaration."""


class DatasetUnavailable(DatasetError):
    """The data is not on disk and cannot be fetched.

    Carries the instructions the UI shows instead of a spinner: where to get
    the files and exactly where to put them.
    """

    def __init__(self, message: str, instructions: str) -> None:
        self.instructions = instructions
        super().__init__(f"{message}\n{instructions}")


@dataclass(frozen=True)
class DatasetCapabilities:
    """What a corpus can support (SPEC_v3 §2.1).

    The first seven fields are the specification's. The last four are
    additions, and each one gates at least one feature that would otherwise be
    computed on data that is not there:

    ``has_helpful_votes``
        gates ``beh_helpful_votes_norm``. A corpus without vote counts would
        otherwise report every review as having zero votes.
    ``has_category``
        gates ``beh_category_breadth``. Without categories every reviewer
        would read as posting in zero of them.
    ``timestamp_resolution``
        ``'day'`` means every timestamp sits at midnight. ``tmp_hour`` would
        then read as "everyone posts at 00:00", which is not an observation.
    ``language``
        the linguistic family and the sentiment model are English-only.
    """

    has_reviewer_id: bool
    has_timestamp: bool
    has_verified_flag: bool
    has_weak_labels: bool
    has_product_id: bool
    rating_scale: str
    approx_size: int
    has_helpful_votes: bool = False
    has_category: bool = False
    timestamp_resolution: str | None = None
    language: str = "en"

    def __post_init__(self) -> None:
        if self.rating_scale not in RATING_SCALES:
            raise ValueError(f"rating_scale must be one of {RATING_SCALES}, got {self.rating_scale!r}")
        if self.has_timestamp and self.timestamp_resolution not in TIMESTAMP_RESOLUTIONS:
            raise ValueError(
                "a corpus with timestamps must declare timestamp_resolution "
                f"{TIMESTAMP_RESOLUTIONS}; got {self.timestamp_resolution!r}"
            )
        if not self.has_timestamp and self.timestamp_resolution is not None:
            raise ValueError("timestamp_resolution is set but has_timestamp is false")

    def fields(self) -> frozenset[str]:
        """The field tokens feature requirements are written against."""
        present = set()
        if self.has_reviewer_id:
            present.add("reviewer_id")
        if self.has_product_id:
            present.add("product_id")
        if self.has_timestamp:
            present.add("timestamp")
            if self.timestamp_resolution == "second":
                present.add("time_of_day")
        if self.has_verified_flag:
            present.add("verified_flag")
        if self.has_helpful_votes:
            present.add("helpful_votes")
        if self.has_category:
            present.add("category")
        if self.has_weak_labels:
            present.add("weak_labels")
        return frozenset(present)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Slice:
    """A subset a user can pick: a category, a department, or the whole corpus."""

    id: str
    label: str
    approx_size: int
    description: str = ""


@dataclass(frozen=True)
class CatalogueEntry:
    """One entry of ``catalogue.yaml``. Everything the picker shows lives here."""

    id: str
    display_name: str
    adapter: str
    source: str
    licence: str
    licence_source: str
    citation: str
    homepage: str
    description: str
    capabilities: DatasetCapabilities
    slices: tuple[Slice, ...]
    notes: tuple[str, ...] = ()
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"{self.id}: source must be one of {SOURCES}, got {self.source!r}")
        if not self.slices:
            raise ValueError(f"{self.id}: at least one slice is required")
        ids = [s.id for s in self.slices]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{self.id}: duplicate slice ids {ids}")

    @property
    def licence_verified(self) -> bool:
        """SPEC_v3 §3.2: an unverified licence blocks the dataset from the picker.

        Verified means a licence is named *and* the place it was read from is
        recorded, so the claim can be re-checked.
        """
        return (
            self.licence.strip().lower() not in UNVERIFIED_LICENCES
            and bool(self.licence_source.strip())
        )

    @property
    def blocked_reason(self) -> str | None:
        if not self.licence_verified:
            return (
                f"Licence not verified ({self.licence!r}). A dataset without a verified "
                "licence is withheld from the picker (SPEC_v3 §3.2)."
            )
        if self.capabilities.language != "en":
            return (
                f"Text is in {self.capabilities.language!r}; the linguistic family and the "
                "sentiment model are English-only."
            )
        if self.capabilities.rating_scale != "1-5":
            return "Binary ratings are not supported: sentiment labels are derived from a 1-5 scale."
        return None

    def slice(self, slice_id: str) -> Slice:
        for s in self.slices:
            if s.id == slice_id:
                return s
        raise KeyError(f"{self.id}: unknown slice {slice_id!r}; available {[s.id for s in self.slices]}")


class DatasetAdapter(ABC):
    """Base class for every corpus in the catalogue (SPEC_v3 §2).

    Subclasses implement :meth:`iter_raw` and :meth:`to_contract`. The public
    :meth:`load` stays here so that every adapter enforces its capability
    declaration the same way.
    """

    #: Bump when a change to the adapter alters the rows it produces. A cached
    #: slice written by an older revision is then stale and re-read, instead of
    #: the corrected adapter serving the uncorrected data it cached earlier.
    REVISION: int = 1

    def __init__(self, entry: CatalogueEntry, raw_root: Path) -> None:
        self.entry = entry
        self.raw_root = Path(raw_root)
        #: Rows removed for source-specific reasons during the last `load`,
        #: e.g. one review listed on several product variants. Reported
        #: alongside the normalisation drops, never hidden.
        self.source_drops: dict[str, int] = {}
        self.source_notes: list[str] = []

    # -- metadata, straight from the catalogue ------------------------------

    @property
    def id(self) -> str:
        return self.entry.id

    @property
    def display_name(self) -> str:
        return self.entry.display_name

    @property
    def source(self) -> str:
        return self.entry.source

    @property
    def licence(self) -> str:
        return self.entry.licence

    @property
    def citation(self) -> str:
        return self.entry.citation

    def capabilities(self) -> DatasetCapabilities:
        return self.entry.capabilities

    def slices(self) -> list[Slice]:
        return list(self.entry.slices)

    # -- to implement ---------------------------------------------------------

    @abstractmethod
    def iter_raw(self, slice_id: str) -> Iterator[pd.DataFrame]:
        """Yield raw chunks of the slice, in a stable order."""

    @abstractmethod
    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Map one raw chunk onto contract columns.

        Columns the capabilities say are absent must not be emitted.
        """

    def ensure_available(self) -> None:
        """Raise :class:`DatasetUnavailable` if the data cannot be reached."""

    # -- public ---------------------------------------------------------------

    def load(self, slice_id: str, limit: int | None = None) -> Iterator[pd.DataFrame]:
        """Yield contract batches for `slice_id`, at most `limit` rows in total."""
        from src.data import schema

        self.entry.slice(slice_id)  # unknown slice -> KeyError before any I/O
        self.ensure_available()
        self.source_drops = {}
        self.source_notes = []
        emitted = 0
        for raw in self.iter_raw(slice_id):
            if raw.empty:
                continue
            batch = self.to_contract(raw)
            self._refuse_undeclared(batch)
            batch = schema.coerce(batch, capabilities=self.capabilities())
            batch["source"] = self.id
            if limit is not None and emitted + len(batch) > limit:
                batch = batch.iloc[: limit - emitted]
            emitted += len(batch)
            yield batch
            if limit is not None and emitted >= limit:
                return

    def _refuse_undeclared(self, batch: pd.DataFrame) -> None:
        """An adapter must not smuggle in a field its declaration disowns."""
        caps = self.capabilities()
        forbidden = {
            "reviewer_id": caps.has_reviewer_id,
            "timestamp": caps.has_timestamp,
            "verified_purchase": caps.has_verified_flag,
            "helpful_votes": caps.has_helpful_votes,
            "label_weak": caps.has_weak_labels,
            "product_id": caps.has_product_id,
            "product_category": caps.has_category,
        }
        smuggled = [col for col, allowed in forbidden.items() if not allowed and col in batch.columns]
        if smuggled:
            raise DatasetError(
                f"{self.id}: to_contract emitted {smuggled}, which the capability declaration "
                "says this corpus does not have. Either the declaration is wrong or the "
                "adapter is fabricating the field."
            )


def observe_capabilities(df: pd.DataFrame) -> dict[str, Any]:
    """Re-derive capability flags from loaded rows.

    Used by the V1 and V3 gates: a declaration is only trusted once the data
    agrees with it.
    """

    def usable(col: str) -> bool:
        return col in df.columns and bool(df[col].notna().any())

    observed: dict[str, Any] = {
        "has_reviewer_id": usable("reviewer_id"),
        "has_timestamp": usable("timestamp"),
        "has_verified_flag": usable("verified_purchase"),
        "has_weak_labels": usable("label_weak"),
        "has_product_id": usable("product_id"),
        "has_helpful_votes": usable("helpful_votes"),
        "has_category": usable("product_category"),
        "timestamp_resolution": None,
    }
    if observed["has_timestamp"]:
        ts = df["timestamp"].dropna()
        at_midnight = (ts == ts.dt.normalize()).mean()
        observed["timestamp_resolution"] = "day" if at_midnight > 0.999 else "second"
    return observed


def capability_mismatches(declared: DatasetCapabilities, df: pd.DataFrame) -> list[str]:
    """Every flag where the declaration and the data disagree."""
    observed = observe_capabilities(df)
    problems = []
    for key, seen in observed.items():
        claimed = getattr(declared, key)
        if claimed != seen:
            problems.append(f"{key}: declared {claimed!r}, observed {seen!r}")
    return problems


def observed_fields(df: pd.DataFrame) -> frozenset[str]:
    """Field tokens a frame actually supplies, read from the data rather than declared.

    For user uploads, where there is no curated declaration to check against,
    and for tests that need a plan matching a fixture.
    """
    seen = observe_capabilities(df)
    return DatasetCapabilities(
        **{k: v for k, v in seen.items() if k != "timestamp_resolution"},
        timestamp_resolution=seen["timestamp_resolution"],
        rating_scale="1-5",
        approx_size=len(df),
    ).fields()

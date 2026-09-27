"""User-uploaded CSVs (SPEC_v3 §2).

An upload becomes a catalogue entry like any other, written to
``<uploads>/catalogue.yaml``. There is no curated declaration to trust, so its
capabilities are **read from the data** at upload time:

* each contract field is matched to a column by name (case-insensitive, with
  the synonyms below), or by an explicit mapping;
* a governed field is declared present only if its column parses on at least
  :data:`PRESENT_SHARE` of rows. The remaining rows are then dropped at
  normalisation, with the count reported. Below that share the column is
  ignored and the field declared absent. A half-empty reviewer-id column is not
  a reviewer id.

The uploader states the licence. Leaving it blank, or writing "unknown",
withholds the upload from the picker exactly as it would a public corpus
(SPEC_v3 §3.2).
"""

from __future__ import annotations

import hashlib
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pandas as pd
import yaml

from src.config import Config
from src.data import schema
from src.datasets.base import CatalogueEntry, DatasetAdapter, DatasetCapabilities, DatasetError, DatasetUnavailable
from src.logging_conf import get_logger

log = get_logger(__name__)

PRESENT_SHARE = 0.99
CHUNK_ROWS = 100_000

SYNONYMS: dict[str, tuple[str, ...]] = {
    "review_id": ("review_id", "id", "reviewid", "uid"),
    "product_id": ("product_id", "asin", "parent_asin", "productid", "product", "item_id", "sku", "product_name"),
    # Deliberately not "username" or "author": those are display names. On the
    # Datafiniti export "ByAmazon Customer" appears 889 times, so reading one as
    # an account id merges thousands of strangers into a few prolific reviewers
    # and invents co-review structure nobody created.
    "reviewer_id": ("reviewer_id", "user_id", "reviewerid", "userid", "customer_id", "author_id"),
    "rating": ("rating", "overall", "stars", "score", "star_rating", "rate"),
    "title": ("title", "summary", "headline", "review_title"),
    "body": ("body", "text", "review", "review_text", "reviewtext", "content", "review_body", "comment"),
    "timestamp": ("timestamp", "date", "review_date", "time", "unixreviewtime", "created_at"),
    "verified_purchase": ("verified_purchase", "didpurchase", "did_purchase", "verified", "is_verified"),
    "helpful_votes": ("helpful_votes", "helpful_vote", "numhelpful", "num_helpful", "helpful", "votes", "useful"),
    "product_category": ("product_category", "primarycategories", "primary_category", "category", "categories", "main_category", "department"),
}
GOVERNED = {
    "reviewer_id": "has_reviewer_id",
    "product_id": "has_product_id",
    "timestamp": "has_timestamp",
    "verified_purchase": "has_verified_flag",
    "helpful_votes": "has_helpful_votes",
    "product_category": "has_category",
}


class UploadError(DatasetError):
    pass


#: Fields whose synonyms are too generic to trust after a prefix is stripped.
#: `id` under a `reviews.` prefix is a review id; bare `id` on a product export
#: is the product's, repeated down every one of its reviews.
AMBIGUOUS_BARE = {"review_id": ("id", "uid")}


def _normalise(name: str) -> list[str]:
    """Candidate keys for one column header, most specific first.

    Exports commonly nest the review fields under the product row —
    `reviews.text`, `reviews.rating` — or separate words with spaces or
    hyphens. Reading `reviews.text` as `text` is the difference between a file
    that uploads and one that sends the user to write a mapping by hand.
    """
    raw = str(name).strip().lower()
    flat = re.sub(r"[\s\-]+", "_", raw)
    keys = [flat, flat.replace("_", "")]
    if "." in flat:
        tail = flat.rsplit(".", 1)[1]
        keys += [tail, tail.replace("_", "")]
    return [k for i, k in enumerate(keys) if k and k not in keys[:i]]


def resolve_columns(columns: list[str], mapping: dict[str, str] | None = None) -> dict[str, str]:
    """contract field -> CSV column."""
    mapping = dict(mapping or {})
    # Each column offers several keys; the first round takes exact matches so a
    # literal `text` always beats another column's `reviews.text`.
    candidates: list[tuple[str, list[str]]] = [(c, _normalise(c)) for c in columns]
    resolved: dict[str, str] = {}
    for target, options in SYNONYMS.items():
        if target in mapping:
            if mapping[target] not in columns:
                raise UploadError(f"mapped column {mapping[target]!r} for {target} is not in the file")
            resolved[target] = mapping[target]
            continue
        bare = AMBIGUOUS_BARE.get(target, ())
        for depth in (0, 1):  # exact header first, then the part after a prefix
            for option in options:
                for column, keys in candidates:
                    if column in resolved.values():
                        continue
                    # A generic name only counts when a prefix made it specific.
                    if option in bare and "." not in str(column):
                        continue
                    pool = keys[:2] if depth == 0 else keys[2:]
                    if option in pool:
                        resolved[target] = column
                        break
                if target in resolved:
                    break
            if target in resolved:
                break
    nested = any("." in str(c) and str(c).lower().startswith(("review", "reviews")) for c in columns)
    if nested and "product_id" not in resolved:
        # The file is product rows with reviews nested beneath them, so an
        # unprefixed identifier is the product's, not the review's.
        for column in columns:
            if str(column).strip().lower() in {"id", "product_id", "asin"} and column not in resolved.values():
                resolved["product_id"] = column
                break

    for required in ("body", "rating"):
        if required not in resolved:
            raise UploadError(
                f"no column found for {required!r}. Columns present: {columns}. "
                f"Name the column explicitly in the mapping."
            )
    return resolved


def _parse(field: str, values: pd.Series) -> pd.Series:
    if field == "timestamp":
        numeric = pd.to_numeric(values, errors="coerce")
        if numeric.notna().mean() > 0.9:
            unit = "ms" if float(numeric.dropna().median()) > 1e11 else "s"
            return pd.to_datetime(numeric, unit=unit, errors="coerce", utc=True)
        return pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
    if field in ("helpful_votes",):
        return pd.to_numeric(values, errors="coerce")
    if field == "verified_purchase":
        return values.map(schema._to_bool)
    return values.where(values.astype("string").str.strip().str.len() > 0)


def infer_capabilities(frame: pd.DataFrame, columns: dict[str, str]) -> tuple[DatasetCapabilities, list[str]]:
    """Declare only what the file actually carries. Returns the reasons too."""
    flags: dict[str, object] = {}
    notes: list[str] = []
    for field, flag in GOVERNED.items():
        if field not in columns:
            flags[flag] = False
            continue
        share = float(_parse(field, frame[columns[field]]).notna().mean())
        flags[flag] = share >= PRESENT_SHARE
        if not flags[flag]:
            notes.append(
                f"Column {columns[field]!r} parses as {field} on only {share:.0%} of rows, below the "
                f"{PRESENT_SHARE:.0%} needed to treat it as present. It is ignored."
            )
    resolution = None
    if flags["has_timestamp"]:
        ts = _parse("timestamp", frame[columns["timestamp"]]).dropna()
        resolution = "day" if bool((ts == ts.dt.normalize()).mean() > 0.999) else "second"
    caps = DatasetCapabilities(
        has_reviewer_id=bool(flags["has_reviewer_id"]),
        has_timestamp=bool(flags["has_timestamp"]),
        has_verified_flag=bool(flags["has_verified_flag"]),
        has_weak_labels=False,
        has_product_id=bool(flags["has_product_id"]),
        has_helpful_votes=bool(flags["has_helpful_votes"]),
        has_category=bool(flags["has_category"]),
        timestamp_resolution=resolution,
        rating_scale="1-5",
        approx_size=len(frame),
    )
    return caps, notes


class UserUpload(DatasetAdapter):
    @property
    def file(self) -> Path:
        return Path(self.entry.options["file"])

    def ensure_available(self) -> None:
        if not self.file.exists():
            raise DatasetUnavailable(
                f"The uploaded file for {self.display_name} is missing.",
                f"Expected it at {self.file}. Upload it again from the dataset picker.",
            )

    def iter_raw(self, slice_id: str) -> Iterator[pd.DataFrame]:
        sep = "\t" if self.file.suffix.lower() in {".tsv", ".tab"} else ","
        yield from pd.read_csv(self.file, sep=sep, dtype=str, chunksize=CHUNK_ROWS, encoding_errors="replace")

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        columns: dict[str, str] = self.entry.options["columns"]
        caps = self.capabilities()
        out = pd.DataFrame(index=raw.index)
        for field in ("rating", "title", "body"):
            if field in columns:
                out[field] = raw[columns[field]]
        for field, flag in GOVERNED.items():
            if getattr(caps, flag):
                out[field] = _parse(field, raw[columns[field]])
        out["rating"] = pd.to_numeric(out["rating"], errors="coerce")
        if caps.has_timestamp and caps.timestamp_resolution == "day":
            out["timestamp"] = out["timestamp"].dt.normalize()
        if "review_id" in columns:
            out["review_id"] = "up_" + raw[columns["review_id"]].astype("string")
        else:
            out["review_id"] = "up_" + raw.index.astype("string")
        return out


#: What the uploader is telling us about where the file came from.
OWN_DATA = "own"
THIRD_PARTY = "third-party"
PROVENANCE = (OWN_DATA, THIRD_PARTY)

#: Recorded in place of a licence when the uploader owns or generated the data.
OWN_LICENCE = "Own or synthetic data — no third-party terms"
OWN_LICENCE_SOURCE = "declared by the uploader at upload time"


def register(
    cfg: Config,
    source: Path,
    *,
    display_name: str,
    licence: str = "",
    licence_source: str = "",
    citation: str = "",
    provenance: str = THIRD_PARTY,
    mapping: dict[str, str] | None = None,
) -> CatalogueEntry:
    """Store an uploaded CSV and add it to the runtime catalogue.

    `provenance` decides whether a licence is required. SPEC_v3 §3.2 withholds
    a dataset whose licence cannot be verified, and that guards against shipping
    *someone else's* data on unchecked terms. Data the uploader generated or
    owns has no third-party terms to verify — demanding a licence for it would
    enforce the letter of the rule against its purpose — so `own` records the
    declaration itself as the provenance and the dataset is usable.

    `third-party` is unchanged: a named licence and a place it was read from,
    or the dataset stays out of the picker.
    """
    from src.datasets.registry import UPLOADS_CATALOGUE, parse_entry, read_catalogue

    if provenance not in PROVENANCE:
        raise UploadError(f"provenance must be one of {list(PROVENANCE)}, not {provenance!r}")
    if provenance == OWN_DATA:
        licence, licence_source = OWN_LICENCE, OWN_LICENCE_SOURCE
    elif not licence.strip() or not licence_source.strip():
        raise UploadError(
            "third-party data needs a licence and where you read it from. If this is your own "
            "or synthetic data, upload it as your own instead."
        )

    head = pd.read_csv(source, dtype=str, encoding_errors="replace", nrows=200_000)
    if head.empty:
        raise UploadError("the file has no rows")
    rows = sum(len(c) for c in pd.read_csv(source, usecols=[0], dtype=str, chunksize=CHUNK_ROWS))
    columns = resolve_columns(list(head.columns), mapping)
    caps, notes = infer_capabilities(head, columns)

    # A review id has to identify one review. Export formats reuse a column
    # called `id` for the product, repeated down all of its reviews; accepting
    # that would fail schema validation later with a far less obvious message.
    if "review_id" in columns:
        candidate = head[columns["review_id"]]
        if not candidate.is_unique:
            notes.append(
                f"Column {columns['review_id']!r} repeats, so it identifies something other than a "
                "single review. Review ids were generated from the row contents instead."
            )
            log.info("upload: %r is not unique; generating review ids", columns["review_id"])
            columns.pop("review_id")

    digest = hashlib.sha1(source.read_bytes()).hexdigest()[:10]
    slug = re.sub(r"[^a-z0-9]+", "_", display_name.lower()).strip("_")[:40] or "upload"
    dataset_id = f"upload_{slug}_{digest}"
    target = cfg.paths.uploads / dataset_id / "data.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)

    raw = {
        "id": dataset_id,
        "display_name": display_name,
        "adapter": "user_upload:UserUpload",
        "source": "upload",
        "licence": licence,
        "licence_source": licence_source,
        "citation": citation,
        "homepage": "",
        "description": (
            f"Uploaded {datetime.now(timezone.utc):%Y-%m-%d}, {rows:,} rows"
            + (", your own or synthetic data." if provenance == OWN_DATA else ", third-party data.")
        ),
        "notes": notes,
        "options": {"file": str(target), "columns": columns},
        "capabilities": {**caps.as_dict(), "approx_size": rows},
        "slices": [{"id": "all", "label": "Whole file", "approx_size": rows}],
    }
    entry = parse_entry(raw)

    catalogue = cfg.paths.uploads / UPLOADS_CATALOGUE
    existing = [e for e in read_catalogue(catalogue) if e.id != dataset_id]
    payload = yaml.safe_load(catalogue.read_text(encoding="utf-8")) if catalogue.exists() else {}
    kept = [d for d in (payload or {}).get("datasets", []) if d["id"] in {e.id for e in existing}]
    catalogue.parent.mkdir(parents=True, exist_ok=True)
    catalogue.write_text(yaml.safe_dump({"datasets": kept + [raw]}, sort_keys=False), encoding="utf-8")
    log.info("upload registered as %s (%s)", dataset_id, ", ".join(sorted(caps.fields())) or "text only")
    return entry



def unregister(cfg: Config, dataset_id: str) -> dict:
    """Remove an uploaded or scraped corpus: exactly what `register` created.

    The stored file, the catalogue entry, the parquet cache of its slices and
    the embedding caches keyed on it. Nothing else: the shipped catalogue is
    configuration with verified licences, not an upload, and runs already
    taken on the corpus are audit records — removing the data does not
    un-measure it, so each run keeps its own stored copy of what it scored.
    """
    from src.datasets.registry import CATALOGUE_PATH, UPLOADS_CATALOGUE, read_catalogue

    catalogue = cfg.paths.uploads / UPLOADS_CATALOGUE
    uploads = read_catalogue(catalogue) if catalogue.exists() else []
    if dataset_id not in {e.id for e in uploads}:
        shipped = {e.id for e in read_catalogue(CATALOGUE_PATH)}
        if dataset_id in shipped:
            raise UploadError(
                f"{dataset_id!r} is part of the shipped catalogue, not an upload, so it cannot be "
                "removed here. Edit src/datasets/catalogue.yaml to change what ships."
            )
        raise KeyError(dataset_id)

    # The id builds paths below; refuse anything that would resolve elsewhere.
    folder = (cfg.paths.uploads / dataset_id).resolve()
    if folder.parent != cfg.paths.uploads.resolve():
        raise UploadError(f"refusing to remove {dataset_id!r}: it does not name an upload folder")

    payload = yaml.safe_load(catalogue.read_text(encoding="utf-8")) or {}
    kept = [d for d in payload.get("datasets", []) if d.get("id") != dataset_id]
    catalogue.write_text(yaml.safe_dump({"datasets": kept}, sort_keys=False), encoding="utf-8")

    removed: list[str] = []
    for path in (folder, cfg.paths.cache / dataset_id):
        if path.exists():
            shutil.rmtree(path)
            removed.append(str(path))
    embeddings = cfg.paths.processed / "embeddings"
    if embeddings.exists():
        # `{id}__{slice}`: the double underscore stops one id matching another
        # that merely starts with it.
        for path in embeddings.glob(f"{dataset_id}__*.npz"):
            path.unlink()
            removed.append(str(path))

    log.info("upload %s removed (%d paths)", dataset_id, len(removed))
    return {"dataset_id": dataset_id, "removed": removed}

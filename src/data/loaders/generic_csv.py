"""Generic CSV loader.

Backs the ``POST /api/v1/ingest`` upload path and any Kaggle export. Column
names are matched case-insensitively against a synonym table; an explicit
``mapping`` overrides the guesses.

A CSV without a reviewer id or timestamp fails here rather than loading with
nulls — several Flipkart/Amazon-India Kaggle sets drop those fields, and they
are usable for the sentiment branch only (BUILD_SPEC §6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pandas as pd

from src.data.loaders.base import BaseLoader, LoaderError
from src.logging_conf import get_logger

log = get_logger(__name__)

SYNONYMS: dict[str, tuple[str, ...]] = {
    "review_id": ("review_id", "id", "reviewid", "review", "uid"),
    "product_id": ("product_id", "asin", "productid", "product", "item_id", "business_id", "sku", "prod_id"),
    "reviewer_id": ("reviewer_id", "user_id", "reviewerid", "userid", "author_id", "customer_id", "author"),
    "rating": ("rating", "overall", "stars", "score", "star_rating", "ratings"),
    "title": ("title", "summary", "headline", "review_title", "review_headline"),
    "body": ("body", "text", "review", "review_text", "reviewtext", "content", "review_body", "comment"),
    "timestamp": ("timestamp", "date", "review_date", "time", "unixreviewtime", "reviewtime", "created_at"),
    "verified_purchase": ("verified_purchase", "verified", "is_verified", "verified_reviews"),
    "helpful_votes": ("helpful_votes", "helpful", "vote", "votes", "useful", "helpful_vote", "helpfulness"),
    "product_category": ("product_category", "category", "main_category", "product_type", "department"),
    "label_weak": ("label_weak", "label", "is_fake", "fake", "spam", "flagged"),
}


class GenericCSVLoader(BaseLoader):
    name = "csv"
    source = "user_upload"

    def __init__(self, mapping: dict[str, str] | None = None, source: str | None = None) -> None:
        self.mapping = mapping or {}
        if source:
            self.source = source

    def iter_raw(self, path: Path, chunk_size: int) -> Iterator[pd.DataFrame]:
        sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
        reader = pd.read_csv(
            path,
            chunksize=chunk_size,
            dtype=str,
            sep=sep,
            on_bad_lines="skip",
            encoding_errors="replace",
        )
        for chunk in reader:
            yield chunk

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        resolved = self._resolve_columns(raw)

        for required in ("body", "rating", "product_id", "reviewer_id", "timestamp"):
            if required not in resolved:
                raise LoaderError(
                    f"csv: could not find a column for {required!r}. Columns present: "
                    f"{list(raw.columns)}. Pass an explicit mapping, e.g. "
                    f"GenericCSVLoader(mapping={{'{required}': '<your column>'}})."
                )

        out = pd.DataFrame(index=raw.index)
        for target, col in resolved.items():
            out[target] = raw[col]

        out["source"] = self.source
        out["is_synthetic"] = False
        if "helpful_votes" not in out.columns:
            out["helpful_votes"] = 0
        if "label_weak" in out.columns:
            out["label_weak"] = _normalise_label(out["label_weak"])
        if "review_id" not in out.columns:
            ts = pd.to_datetime(out["timestamp"], errors="coerce", utc=True)
            key = (
                out["reviewer_id"].astype("string").fillna("")
                + "|"
                + out["product_id"].astype("string").fillna("")
                + "|"
                + ts.astype("string").fillna("")
                + "|"
                + out["body"].astype("string").fillna("").str.slice(0, 48)
            )
            out["review_id"] = "cs_" + pd.util.hash_pandas_object(key, index=False).astype("string")
        return out

    def _resolve_columns(self, raw: pd.DataFrame) -> dict[str, str]:
        lower = {str(c).strip().lower(): c for c in raw.columns}
        resolved: dict[str, str] = {}
        for target, options in SYNONYMS.items():
            if target in self.mapping:
                col = self.mapping[target]
                if col not in raw.columns:
                    raise LoaderError(f"csv: mapped column {col!r} not in file")
                resolved[target] = col
                continue
            for opt in options:
                if opt in lower:
                    resolved[target] = lower[opt]
                    break
        log.debug("csv: resolved columns %s", resolved)
        return resolved


def _normalise_label(s: pd.Series) -> pd.Series:
    """Map assorted spam-label conventions onto {0, 1, NA}.

    Yelp-style ``-1`` (filtered) becomes 1; ``1`` (published) becomes 0.
    Anything unrecognised stays null rather than being guessed.
    """
    txt = s.astype("string").str.strip().str.lower()
    numeric = pd.to_numeric(txt, errors="coerce")
    out = pd.Series(pd.NA, index=s.index, dtype="Int64")
    out[numeric == -1] = 1
    out[numeric == 1] = 0
    out[txt.isin(["fake", "spam", "filtered", "true", "yes"])] = 1
    out[txt.isin(["real", "genuine", "published", "false", "no"])] = 0
    return out

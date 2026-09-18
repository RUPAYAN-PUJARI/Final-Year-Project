"""Amazon Reviews loader (McAuley Lab, UCSD).

Handles both public layouts:

* **2023 release** — ``rating, title, text, asin, parent_asin, user_id,
  timestamp`` (epoch milliseconds), ``helpful_vote``, ``verified_purchase``.
* **2018 release** — ``overall, reviewText, summary, asin, reviewerID,
  unixReviewTime`` (epoch seconds), ``vote``, ``verified``.

Files are streamed as JSON lines, gzipped or plain. Category is taken from the
filename when the file does not carry one, since the McAuley dumps are shipped
one category per file.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from src.data.loaders.base import BaseLoader, LoaderError
from src.logging_conf import get_logger

log = get_logger(__name__)

_CATEGORY_RE = re.compile(r"^(?:reviews?_)?(?P<cat>[A-Za-z0-9_&-]+?)(?:_5|_reviews)?$")


class AmazonLoader(BaseLoader):
    name = "amazon"
    source = "amazon"

    def iter_raw(self, path: Path, chunk_size: int) -> Iterator[pd.DataFrame]:
        files = sorted(_expand(path))
        if not files:
            raise LoaderError(f"amazon: no .json/.jsonl(.gz) files under {path}")
        for f in files:
            log.info("amazon: streaming %s", f.name)
            category = _category_from_filename(f)
            for chunk in self.iter_jsonl(f, chunk_size):
                chunk = chunk.copy()
                chunk["_source_category"] = category
                yield chunk

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        n = len(raw)

        body = self.first_present(raw, "text", "reviewText", "review_body", "body")
        if body is None:
            raise LoaderError("amazon: no review text column ('text' or 'reviewText')")

        rating = self.first_present(raw, "rating", "overall", "star_rating")
        if rating is None:
            raise LoaderError("amazon: no rating column ('rating' or 'overall')")

        reviewer = self.first_present(raw, "user_id", "reviewerID", "customer_id")
        if reviewer is None:
            raise LoaderError(
                "amazon: no reviewer id ('user_id' / 'reviewerID'). Behavioural and temporal "
                "features are unrecoverable without it (BUILD_SPEC §5)."
            )

        product = self.first_present(raw, "parent_asin", "asin", "product_id")
        if product is None:
            raise LoaderError("amazon: no product id ('parent_asin' / 'asin')")

        ts = self._timestamps(raw)

        out = pd.DataFrame(
            {
                "product_id": product.astype("string"),
                "reviewer_id": reviewer.astype("string"),
                "rating": pd.to_numeric(rating, errors="coerce"),
                "body": body.astype("string"),
                "timestamp": ts,
                "source": "amazon",
                "is_synthetic": False,
            }
        )

        title = self.first_present(raw, "title", "summary", "review_headline")
        out["title"] = title.astype("string") if title is not None else pd.NA

        votes = self.first_present(raw, "helpful_vote", "vote", "helpful_votes")
        out["helpful_votes"] = _parse_votes(votes, n)

        verified = self.first_present(raw, "verified_purchase", "verified")
        out["verified_purchase"] = verified if verified is not None else pd.NA

        category = self.first_present(raw, "product_category", "category", "main_category")
        if category is None:
            category = raw.get("_source_category", pd.Series([pd.NA] * n, index=raw.index))
        out["product_category"] = pd.Series(category, index=raw.index).astype("string")

        # No deception labels ship with Amazon. Leaving these unknown is
        # deliberate — inventing them would violate BUILD_SPEC §12.5.
        out["label_weak"] = pd.NA

        out["review_id"] = _stable_review_ids(out)
        return out

    def _timestamps(self, raw: pd.DataFrame) -> pd.Series:
        if "timestamp" in raw.columns:
            vals = pd.to_numeric(raw["timestamp"], errors="coerce")
            if vals.notna().any():
                # 2023 dump is epoch milliseconds; guard against a seconds file.
                unit = "ms" if float(vals.dropna().median()) > 1e11 else "s"
                return pd.to_datetime(vals, unit=unit, errors="coerce", utc=True)
            return pd.to_datetime(raw["timestamp"], errors="coerce", utc=True)
        if "unixReviewTime" in raw.columns:
            return pd.to_datetime(
                pd.to_numeric(raw["unixReviewTime"], errors="coerce"), unit="s", errors="coerce", utc=True
            )
        if "reviewTime" in raw.columns:
            return pd.to_datetime(raw["reviewTime"], errors="coerce", utc=True)
        if "review_date" in raw.columns:
            return pd.to_datetime(raw["review_date"], errors="coerce", utc=True)
        raise LoaderError(
            "amazon: no timestamp column. The temporal family is unrecoverable without it "
            "(BUILD_SPEC §5)."
        )


def _expand(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    out: list[Path] = []
    for pattern in ("*.jsonl", "*.json", "*.jsonl.gz", "*.json.gz"):
        out.extend(path.glob(pattern))
    return out


def _category_from_filename(f: Path) -> str:
    stem = f.name
    for suffix in (".gz", ".jsonl", ".json"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    m = _CATEGORY_RE.match(stem)
    return (m.group("cat") if m else stem) or "unknown"


def _parse_votes(votes: pd.Series | None, n: int) -> pd.Series:
    if votes is None:
        return pd.Series(np.zeros(n, dtype="int64"))
    # 2018 dumps store vote as a string with thousands separators ("1,024").
    cleaned = votes.astype("string").str.replace(",", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce").fillna(0).astype("int64")


def _stable_review_ids(out: pd.DataFrame) -> pd.Series:
    """Amazon rows carry no review id; derive a deterministic one.

    This is an identifier, not a label — reruns must produce the same key so
    that cached embeddings and perplexity stay valid.
    """
    key = (
        out["reviewer_id"].astype("string").fillna("")
        + "|"
        + out["product_id"].astype("string").fillna("")
        + "|"
        + out["timestamp"].astype("int64").astype("string")
        + "|"
        + out["body"].astype("string").fillna("").str.slice(0, 64)
    )
    return ("az_" + pd.util.hash_pandas_object(key, index=False).astype("string")).astype("string")

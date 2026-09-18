"""Yelp loader — YelpChi / YelpZip / YelpNYC (Rayana & Akoglu, KDD 2015).

Those releases ship two tab-separated files per city:

* ``metadata``      — ``user_id, prod_id, rating, label, date`` where
  ``label = -1`` means the review was **filtered by Yelp's own spam filter** and
  ``label = 1`` means it was published.
* ``reviewContent`` — ``user_id, prod_id, date, review_text``

The filter flag is mapped to ``label_weak`` and nothing else. It is a *proxy*
for deception, not a verified fraud finding: Yelp's filter has its own false
positives and its criteria are undisclosed. Every table built on it must say so
(BUILD_SPEC §6, §12.5) — :func:`weak_label_caption` supplies the wording.

The Yelp Open Dataset (``review.json``) is also accepted, but carries no labels,
so ``label_weak`` stays null for it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from src.data.loaders.base import BaseLoader, LoaderError
from src.logging_conf import get_logger

log = get_logger(__name__)

WEAK_LABEL_CAPTION = (
    "Labels are Yelp's platform filter decisions used as a weak proxy for "
    "deception. They are not verified fraud findings; the filter's criteria are "
    "undisclosed and it has its own error rate."
)


def weak_label_caption() -> str:
    return WEAK_LABEL_CAPTION


class YelpLoader(BaseLoader):
    name = "yelp"
    source = "yelp"

    def iter_raw(self, path: Path, chunk_size: int) -> Iterator[pd.DataFrame]:
        path = Path(path)
        if path.is_file() and path.suffix in {".json", ".jsonl", ".gz"}:
            yield from self.iter_jsonl(path, chunk_size)
            return

        directory = path if path.is_dir() else path.parent
        meta_path = _find(directory, "metadata")
        content_path = _find(directory, "reviewContent")
        if meta_path is None or content_path is None:
            raise LoaderError(
                f"yelp: expected 'metadata' and 'reviewContent' files under {directory}. "
                "Download YelpChi/YelpZip from the Rayana & Akoglu release, or point this "
                "loader at a Yelp Open Dataset review.json."
            )

        log.info("yelp: reading %s + %s", meta_path.name, content_path.name)
        meta = _read_tsv(meta_path, ["user_id", "prod_id", "rating", "label", "date"])
        content = _read_tsv(content_path, ["user_id", "prod_id", "date", "review_text"])

        merged = meta.merge(content, on=["user_id", "prod_id", "date"], how="inner")
        if merged.empty:
            raise LoaderError(
                "yelp: metadata and reviewContent share no (user, product, date) keys. "
                "Check that both files come from the same city release."
            )
        log.info("yelp: %d metadata rows joined to %d content rows -> %d", len(meta), len(content), len(merged))

        for start in range(0, len(merged), chunk_size):
            yield merged.iloc[start : start + chunk_size]

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        if "review_text" in raw.columns:
            return self._from_release(raw)
        return self._from_open_dataset(raw)

    def _from_release(self, raw: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "reviewer_id": "yu_" + raw["user_id"].astype("string"),
                "product_id": "yp_" + raw["prod_id"].astype("string"),
                "rating": pd.to_numeric(raw["rating"], errors="coerce"),
                "body": raw["review_text"].astype("string"),
                "timestamp": pd.to_datetime(raw["date"], errors="coerce", utc=True),
                "title": pd.NA,
                "verified_purchase": pd.NA,
                "helpful_votes": 0,
                "product_category": "Restaurants",
                "source": "yelp",
                "is_synthetic": False,
            }
        )
        # -1 = filtered by Yelp -> weak spam label; 1 = published -> presumed genuine.
        label = pd.to_numeric(raw["label"], errors="coerce")
        out["label_weak"] = np.where(label < 0, 1, np.where(label > 0, 0, np.nan))
        out["review_id"] = _ids(out)
        return out

    def _from_open_dataset(self, raw: pd.DataFrame) -> pd.DataFrame:
        for col in ("user_id", "business_id", "text", "date"):
            if col not in raw.columns:
                raise LoaderError(f"yelp open dataset: missing column {col!r}")
        out = pd.DataFrame(
            {
                "reviewer_id": "yu_" + raw["user_id"].astype("string"),
                "product_id": "yp_" + raw["business_id"].astype("string"),
                "rating": pd.to_numeric(raw.get("stars"), errors="coerce"),
                "body": raw["text"].astype("string"),
                "timestamp": pd.to_datetime(raw["date"], errors="coerce", utc=True),
                "title": pd.NA,
                "verified_purchase": pd.NA,
                "helpful_votes": pd.to_numeric(raw.get("useful", 0), errors="coerce").fillna(0),
                "product_category": "Restaurants",
                "source": "yelp",
                "is_synthetic": False,
                # The open dataset carries no filter flag. Unknown stays unknown.
                "label_weak": pd.NA,
            }
        )
        out["review_id"] = (
            "yr_" + raw["review_id"].astype("string") if "review_id" in raw.columns else _ids(out)
        )
        return out


def _find(directory: Path, stem: str) -> Path | None:
    for candidate in (
        directory / stem,
        directory / f"{stem}.txt",
        directory / f"{stem}.csv",
        directory / f"{stem}.tsv",
    ):
        if candidate.exists():
            return candidate
    matches = sorted(directory.glob(f"*{stem}*"))
    return matches[0] if matches else None


def _read_tsv(path: Path, names: list[str]) -> pd.DataFrame:
    """The releases are inconsistent about tab vs multi-space separators."""
    df = pd.read_csv(
        path,
        sep="\t",
        names=names,
        header=None,
        dtype=str,
        engine="python",
        on_bad_lines="skip",
        quoting=3,
    )
    if df.shape[1] != len(names) or df[names[0]].isna().all():
        df = pd.read_csv(
            path, sep=r"\s{2,}|\t", names=names, header=None, dtype=str, engine="python", on_bad_lines="skip"
        )
    return df.dropna(subset=[names[0], names[1]])


def _ids(out: pd.DataFrame) -> pd.Series:
    key = (
        out["reviewer_id"].astype("string").fillna("")
        + "|"
        + out["product_id"].astype("string").fillna("")
        + "|"
        + out["timestamp"].astype("string").fillna("")
    )
    return ("yl_" + pd.util.hash_pandas_object(key, index=False).astype("string")).astype("string")

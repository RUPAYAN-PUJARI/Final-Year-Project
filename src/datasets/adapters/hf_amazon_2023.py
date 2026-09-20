"""Amazon Reviews 2023 (McAuley Lab), streamed from the HuggingFace Hub.

Each category is one JSON-lines file under ``raw/review_categories/``. They are
read with ``datasets.load_dataset("json", ..., streaming=True)`` (SPEC_v3 §3.1),
so nothing lands on disk until a slice is materialised by the cache, and then
only up to ``datasets.stream_pool_rows`` rows.

The dataset's own loading script is bypassed. It needs ``trust_remote_code``,
which ``datasets`` 3.x and later no longer run, and reading the raw files
directly has the same effect without executing remote code.

Field mapping::

    user_id            -> reviewer_id
    parent_asin        -> product_id    (groups colour/size variants of one item)
    timestamp (ms)     -> timestamp     (second resolution)
    text, title        -> body, title
    rating             -> rating
    helpful_vote       -> helpful_votes
    verified_purchase  -> verified_purchase

The file carries no review id, so one is derived from a hash of the identifying
fields. It is an identifier, not a label: reruns must produce the same key so
cached embeddings and perplexity stay valid.
"""

from __future__ import annotations

import importlib.util
from typing import Iterator

import pandas as pd

from src.datasets.base import DatasetAdapter, DatasetUnavailable

REPO = "McAuley-Lab/Amazon-Reviews-2023"
BATCH_ROWS = 20_000


def category_url(category: str) -> str:
    return f"hf://datasets/{REPO}/raw/review_categories/{category}.jsonl"


class AmazonReviews2023(DatasetAdapter):
    def ensure_available(self) -> None:
        if importlib.util.find_spec("datasets") is None:
            raise DatasetUnavailable(
                f"{self.id}: the `datasets` package is not installed.",
                "Install it with `pip install datasets`, then start the run again.",
            )

    def iter_raw(self, slice_id: str) -> Iterator[pd.DataFrame]:
        from datasets import load_dataset

        stream = load_dataset("json", data_files=category_url(slice_id), split="train", streaming=True)
        # `images` is a list of dicts per review and is never used downstream.
        stream = stream.remove_columns(["images"])
        for batch in stream.iter(batch_size=BATCH_ROWS):
            yield pd.DataFrame(batch).assign(_category=slice_id)

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        millis = pd.to_numeric(raw["timestamp"], errors="coerce").astype("Int64")
        out = pd.DataFrame(
            {
                "product_id": raw["parent_asin"].astype("string"),
                "reviewer_id": raw["user_id"].astype("string"),
                "rating": pd.to_numeric(raw["rating"], errors="coerce"),
                "title": raw["title"].astype("string"),
                "body": raw["text"].astype("string"),
                "timestamp": pd.to_datetime(millis, unit="ms", utc=True),
                "verified_purchase": raw["verified_purchase"],
                "helpful_votes": pd.to_numeric(raw["helpful_vote"], errors="coerce"),
                "product_category": raw["_category"].astype("string"),
            }
        )
        out["review_id"] = stable_review_ids(out, millis)
        return out


def stable_review_ids(out: pd.DataFrame, millis: pd.Series) -> pd.Series:
    key = (
        out["reviewer_id"].fillna("")
        + "|"
        + out["product_id"].fillna("")
        + "|"
        + millis.astype("string").fillna("")
        + "|"
        + out["body"].fillna("").str.slice(0, 64)
    )
    return ("az23_" + pd.util.hash_pandas_object(key, index=False).astype("string")).astype("string")

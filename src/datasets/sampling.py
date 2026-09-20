"""Deterministic sampling of a materialised slice (SPEC_v3 §4).

The unit of sampling is the **product**, not the review. Manipulation is a
property of a product's review stream: a burst, a co-reviewing group, a sudden
shift in rating. Sampling reviews at random would thin every product's stream
evenly and erase exactly the patterns the temporal and relational families look
for. Whole products are drawn in a seeded hash order until the budget is met. To
hit the requested size exactly, only the last product drawn is cut short, and it
keeps its earliest reviews.

The price is that reviewer histories are truncated to the sampled products,
which is one concrete reason Δ on a 10k sample and Δ on the full corpus are
different claims. Every run records both the requested and the actual size.
"""

from __future__ import annotations

import hashlib

import pandas as pd

ALL = "all"


def order_key(values: pd.Series, seed: int) -> pd.Series:
    """Stable per-value hash in [0, 1). Python's `hash` is salted per process."""
    uniq = values.astype("string").unique()
    mapping = {
        v: int.from_bytes(hashlib.blake2b(f"{seed}:{v}".encode(), digest_size=8).digest(), "big")
        for v in uniq
    }
    return values.astype("string").map(mapping)


def sample(df: pd.DataFrame, size: int | None, seed: int) -> pd.DataFrame:
    """Return exactly `size` rows (or all of them), deterministically from `seed`."""
    if size is None or size >= len(df):
        return df.reset_index(drop=True)
    if size <= 0:
        raise ValueError(f"sample size must be positive, got {size}")

    if df["product_id"].isna().all():
        order = order_key(df["review_id"], seed).sort_values(kind="stable")
        return df.loc[order.index[:size]].reset_index(drop=True)

    work = df.assign(_key=order_key(df["product_id"], seed))
    sort_cols = ["_key", "product_id"] + (["timestamp"] if work["timestamp"].notna().any() else []) + ["review_id"]
    work = work.sort_values(sort_cols, kind="stable")
    return work.head(size).drop(columns="_key").reset_index(drop=True)


def parse_size(value: int | str | None) -> int | None:
    """``'all'`` / ``None`` -> None; anything else must be a positive integer."""
    if value is None or (isinstance(value, str) and value.lower() == ALL):
        return None
    size = int(value)
    if size <= 0:
        raise ValueError(f"sample size must be positive, got {value!r}")
    return size

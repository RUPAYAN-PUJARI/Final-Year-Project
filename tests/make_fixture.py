"""Regenerate the checked-in 200-review test fixture.

    python -m tests.make_fixture

Real reviews from Amazon Fine Food (CC0), plus campaigns injected by
:mod:`src.data.injection` using Salminen corpus text (CC BY 4.0). It is small
but structurally complete: repeat reviewers, shared products, one coordinated
ring, lone shills and hired accounts, so every feature family has something to
find and both label classes survive a reviewer-disjoint split.

Needs the Fine Food slice materialised (``python -m src.cli datasets check
amazon_fine_food``) and the Salminen corpus, which downloads on first use.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import get_config
from src.data import fake_reviews, injection
from src.datasets import cache
from src.datasets.registry import registry_for

OUT = Path(__file__).parent / "fixtures" / "mini_corpus.csv"
REAL_ROWS = 150
INJECTED_ROWS = 50
SEED = 7


def main() -> None:
    cfg = get_config()
    adapter = registry_for(cfg).adapter("amazon_fine_food")
    corpus = cache.materialise(cfg, adapter, "all").read()

    # A neighbourhood, not a random draw: the products that reviewers with
    # several reviews have in common, so accounts and products actually overlap.
    counts = corpus.groupby("reviewer_id").size()
    regulars = corpus[corpus["reviewer_id"].isin(counts[counts.between(3, 12)].index)]
    popular = regulars["product_id"].value_counts().head(6).index
    real = corpus[corpus["product_id"].isin(popular)].sort_values(["product_id", "timestamp"])
    real = real.groupby("product_id", group_keys=False).head(REAL_ROWS // len(popular) + 5).head(REAL_ROWS)
    real = real.assign(label_weak=0)

    pool = injection.TextPool.from_corpus(fake_reviews.load(cfg), cfg.injection.text_categories, SEED)
    rules = cfg.injection.model_copy(update={"ring_size": (4, 6), "ring_targets": (3, 3), "min_target_reviews": 3})
    injected = injection.inject(
        real, adapter.capabilities(), n=INJECTED_ROWS, pool=pool, cfg=rules, seed=SEED
    ).drop(columns="_campaign")

    out = pd.concat([real, injected], ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(
        f"wrote {len(out)} reviews -> {OUT}\n"
        f"  products={out['product_id'].nunique()} reviewers={out['reviewer_id'].nunique()} "
        f"injected={int(out['is_synthetic'].sum())}"
    )


if __name__ == "__main__":
    main()

"""Regenerate the checked-in 200-review test fixture.

    python -m tests.make_fixture

The fixture is deliberately small but structurally complete: it contains
organic reviewers, one coordinated ring and a couple of singleton shills, so
every feature family has something to find.
"""

from __future__ import annotations

from pathlib import Path

from src.config import get_config
from src.data.synthetic import build_corpus

OUT = Path(__file__).parent / "fixtures" / "mini_corpus.csv"
TARGET_ROWS = 200


def main() -> None:
    cfg = get_config().model_copy(deep=True)
    sc = cfg.synthetic
    sc.target_reviews = 900
    sc.n_products = 6
    sc.n_organic_reviewers = 90
    sc.fraud_ring_count = 2
    sc.fraud_ring_size = (5, 8)
    sc.fraud_reviews_per_member = (3, 6)
    sc.singleton_shill_rate = 0.03

    df, stats = build_corpus(cfg, seed=7)

    # Keep whole reviewers, never a slice of one: a truncated reviewer history
    # would silently corrupt every behavioural aggregate the tests check.
    # Aim for roughly a quarter manipulated so both classes survive the split.
    sizes = df.groupby("reviewer_id").size()
    is_manipulated = df.groupby("reviewer_id")["label_weak"].max().eq(1)

    keep: list[str] = []
    total = 0
    manipulated_budget = int(TARGET_ROWS * 0.25)
    manipulated_taken = 0

    for rid in is_manipulated[is_manipulated].index:
        n = int(sizes[rid])
        if manipulated_taken + n > manipulated_budget:
            continue
        keep.append(rid)
        manipulated_taken += n
        total += n

    for rid in is_manipulated[~is_manipulated].index:
        n = int(sizes[rid])
        if total + n > TARGET_ROWS:
            continue
        keep.append(rid)
        total += n
        if total >= TARGET_ROWS:
            break

    out = df[df["reviewer_id"].isin(keep)].sort_values("timestamp").reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(
        f"wrote {len(out)} reviews -> {OUT}\n"
        f"  products={out['product_id'].nunique()} reviewers={out['reviewer_id'].nunique()} "
        f"manipulated={int((out['label_weak'] == 1).sum())}"
    )


if __name__ == "__main__":
    main()

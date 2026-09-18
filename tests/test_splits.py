"""Split tests.

`test_no_reviewer_leakage` is non-negotiable (BUILD_SPEC §9). If it ever fails,
every credibility number in the thesis is void — a reviewer present on both
sides of the boundary carries their behavioural aggregates across it.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.splits import (
    SPLITS,
    assign_splits,
    check_leakage,
    hash_fractions,
    split_frame,
    split_report,
)


# ---------------------------------------------------------------------------
# The non-negotiable test
# ---------------------------------------------------------------------------


def test_no_reviewer_leakage(split_corpus: pd.DataFrame) -> None:
    train = set(split_corpus.loc[split_corpus["split"] == "train", "reviewer_id"])
    cal = set(split_corpus.loc[split_corpus["split"] == "calibration", "reviewer_id"])
    test = set(split_corpus.loc[split_corpus["split"] == "test", "reviewer_id"])

    assert not (train & test)
    assert not (train & cal)
    assert not (cal & test)


def test_leakage_check_reports_clean(split_corpus: pd.DataFrame) -> None:
    check = check_leakage(split_corpus)
    assert check.ok
    assert sum(check.overlaps.values()) == 0


def test_leakage_check_catches_a_planted_leak(split_corpus: pd.DataFrame) -> None:
    """The guard must actually fire — a check that can never fail proves nothing."""
    leaked = split_corpus.copy()
    train_reviewer = leaked.loc[leaked["split"] == "train", "reviewer_id"].iloc[0]
    test_row = leaked.index[leaked["split"] == "test"][0]
    leaked.loc[test_row, "reviewer_id"] = train_reviewer

    check = check_leakage(leaked)
    assert not check.ok
    assert check.overlaps["train∩test"] == 1
    assert "LEAKAGE" in check.describe()


# ---------------------------------------------------------------------------
# Determinism and shape
# ---------------------------------------------------------------------------


def test_assignment_is_deterministic_across_calls(corpus: pd.DataFrame) -> None:
    a = assign_splits(corpus, seed=42)
    b = assign_splits(corpus.sample(frac=1.0, random_state=1).sort_index(), seed=42)
    pd.testing.assert_series_equal(a, b)


def test_assignment_depends_only_on_reviewer_id(corpus: pd.DataFrame) -> None:
    """Every review by one reviewer lands in the same split, by construction."""
    assigned = corpus.assign(split=assign_splits(corpus, seed=42))
    per_reviewer = assigned.groupby("reviewer_id")["split"].nunique()
    assert (per_reviewer == 1).all()


def test_a_different_seed_moves_reviewers(corpus: pd.DataFrame) -> None:
    a = assign_splits(corpus, seed=42)
    b = assign_splits(corpus, seed=1234)
    assert not a.equals(b)


def test_hash_fractions_are_in_unit_interval(corpus: pd.DataFrame) -> None:
    frac = hash_fractions(corpus["reviewer_id"], seed=42)
    assert frac.between(0.0, 1.0).all()


def test_every_split_is_populated(split_corpus: pd.DataFrame) -> None:
    counts = split_corpus["split"].value_counts()
    for name in SPLITS:
        assert counts.get(name, 0) > 0, f"split {name} is empty"


def test_split_shares_are_broadly_right(cfg, corpus: pd.DataFrame) -> None:
    """Reviewer shares track the configured fractions; review shares need not."""
    big = pd.concat(
        [corpus.assign(reviewer_id=corpus["reviewer_id"] + f"_{i}") for i in range(60)],
        ignore_index=True,
    )
    big["review_id"] = [f"r{i}" for i in range(len(big))]
    rep = split_report(big.assign(split=assign_splits(big, seed=cfg.seed)))
    assert abs(rep.loc["train", "reviewer_share"] - cfg.splits.train) < 0.04
    assert abs(rep.loc["calibration", "reviewer_share"] - cfg.splits.calibration) < 0.04
    assert abs(rep.loc["test", "reviewer_share"] - cfg.splits.test) < 0.04


def test_null_reviewer_id_is_rejected(corpus: pd.DataFrame) -> None:
    broken = corpus.copy()
    broken.loc[broken.index[0], "reviewer_id"] = None
    with pytest.raises(ValueError, match="reviewer_id"):
        assign_splits(broken, seed=42)


def test_fractions_must_sum_to_one(corpus: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="sum to 1"):
        assign_splits(corpus, seed=42, train=0.7, calibration=0.2, test=0.2)


def test_split_frame_asserts_disjointness(corpus, cfg) -> None:
    out = split_frame(corpus, cfg)
    assert "split" in out.columns
    assert check_leakage(out).ok


def test_review_level_strategy_is_refused(cfg) -> None:
    """§7.3.4: the config must not be able to express a review-level split."""
    from src.config import SplitConfig

    with pytest.raises(ValueError, match="7.3.4"):
        SplitConfig(train=0.6, calibration=0.2, test=0.2, strategy="random_by_review")

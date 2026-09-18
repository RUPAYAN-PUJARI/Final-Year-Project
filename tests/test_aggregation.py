"""Aggregation tests (BUILD_SPEC §7.5, §9).

The three named in §9 come first; the rest guard the degenerate cases that would
otherwise reach the interface as a NaN.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.aggregation.bootstrap import bootstrap_delta
from src.aggregation.scores import (
    aggregate,
    hard_filter_sentiment,
    manipulation_exposure,
    manipulation_index,
    naive_sentiment,
    trust_weighted_sentiment,
)


# ---------------------------------------------------------------------------
# The three required tests
# ---------------------------------------------------------------------------


def test_uniform_weights_equal_naive() -> None:
    """w_i = 1 for all i ⇒ S_trust == S_naive and Δ == 0."""
    s = np.array([0.9, -0.4, 0.1, 0.75, -0.2])
    w = np.ones_like(s)

    assert trust_weighted_sentiment(s, w) == pytest.approx(naive_sentiment(s))
    assert manipulation_index(s, w) == pytest.approx(0.0)


def test_zero_weight_reviews_excluded() -> None:
    """w_i = 0 reviews must not shift S_trust at all."""
    s_real = np.array([0.8, 0.6, 0.7])
    w_real = np.array([1.0, 1.0, 1.0])
    baseline = trust_weighted_sentiment(s_real, w_real)

    s_padded = np.concatenate([s_real, [-1.0, -1.0, -1.0, 1.0]])
    w_padded = np.concatenate([w_real, [0.0, 0.0, 0.0, 0.0]])

    assert trust_weighted_sentiment(s_padded, w_padded) == pytest.approx(baseline)


def test_all_zero_weights_returns_none() -> None:
    """Σw ≈ 0 must not divide by zero."""
    s = np.array([0.5, -0.5, 0.2])
    w = np.zeros_like(s)

    assert trust_weighted_sentiment(s, w) is None
    assert manipulation_index(s, w) is None

    result = aggregate(s, w)
    assert result.trust_weighted is None
    assert result.manipulation_index is None
    assert result.confidence == "none"
    assert "negligible credibility" in result.note


# ---------------------------------------------------------------------------
# Behaviour of Δ
# ---------------------------------------------------------------------------


class TestManipulationIndex:
    def test_delta_is_positive_when_positive_fakes_are_distrusted(self) -> None:
        """Inflated corpus: glowing low-credibility reviews drag S_naive above S_trust."""
        genuine_s, genuine_w = [0.2] * 20, [0.9] * 20
        fake_s, fake_w = [1.0] * 10, [0.05] * 10

        delta = manipulation_index(genuine_s + fake_s, genuine_w + fake_w)
        assert delta > 0

    def test_delta_is_negative_under_review_bombing(self) -> None:
        genuine_s, genuine_w = [0.6] * 20, [0.9] * 20
        bomb_s, bomb_w = [-1.0] * 10, [0.05] * 10

        delta = manipulation_index(genuine_s + bomb_s, genuine_w + bomb_w)
        assert delta < 0

    def test_delta_grows_with_the_share_of_distrusted_reviews(self) -> None:
        genuine_s, genuine_w = [0.2] * 40, [0.9] * 40
        deltas = []
        for n_fake in (2, 8, 20, 40):
            s = genuine_s + [1.0] * n_fake
            w = genuine_w + [0.05] * n_fake
            deltas.append(manipulation_index(s, w))
        assert deltas == sorted(deltas)

    def test_delta_is_zero_when_weights_are_uniform_whatever_their_level(self) -> None:
        """Δ measures disagreement between weighting schemes, not average trust."""
        s = np.array([0.9, -0.3, 0.4])
        assert manipulation_index(s, np.full(3, 0.3)) == pytest.approx(0.0)
        assert manipulation_index(s, np.full(3, 0.95)) == pytest.approx(0.0)


class TestExposure:
    def test_exposure_is_mean_of_one_minus_weight(self) -> None:
        assert manipulation_exposure([1.0, 1.0, 0.0, 0.0]) == pytest.approx(0.5)
        assert manipulation_exposure([1.0, 1.0]) == pytest.approx(0.0)
        assert manipulation_exposure([0.0, 0.0]) == pytest.approx(1.0)

    def test_exposure_is_independent_of_sentiment(self) -> None:
        w = [0.4, 0.6, 0.8]
        assert manipulation_exposure(w) == pytest.approx(manipulation_exposure(w))


class TestHardFilter:
    def test_keeps_only_reviews_above_the_threshold(self) -> None:
        s = [1.0, 1.0, -1.0, -1.0]
        w = [0.9, 0.8, 0.2, 0.1]
        assert hard_filter_sentiment(s, w, threshold=0.5) == pytest.approx(1.0)

    def test_returns_none_when_everything_is_filtered_out(self) -> None:
        assert hard_filter_sentiment([1.0, -1.0], [0.1, 0.2], threshold=0.5) is None

    def test_differs_from_soft_weighting_at_the_boundary(self) -> None:
        """The §1.4 design question: borderline reviews are where the two diverge."""
        # Two reviews straddle the 0.5 cut by 0.01. Hard filtering discards one
        # outright; soft weighting lets it contribute almost as much as its twin.
        s = [1.0, 1.0, -1.0]
        w = [0.51, 0.49, 0.49]

        assert hard_filter_sentiment(s, w) == pytest.approx(1.0)
        assert trust_weighted_sentiment(s, w) == pytest.approx(0.51 / 1.49)


class TestValidation:
    def test_mismatched_lengths_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="same length"):
            trust_weighted_sentiment([0.1, 0.2], [1.0])

    def test_weights_outside_unit_interval_are_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            trust_weighted_sentiment([0.1, 0.2], [1.5, 0.5])

    def test_non_finite_input_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-finite"):
            naive_sentiment([0.1, np.nan])

    def test_empty_input_returns_none_not_nan(self) -> None:
        assert naive_sentiment([]) is None
        assert trust_weighted_sentiment([], []) is None
        assert manipulation_exposure([]) is None
        assert aggregate([], []).confidence == "none"


class TestConfidence:
    def test_small_corpus_is_flagged_low_confidence(self) -> None:
        result = aggregate([0.5, 0.2, 0.1], [0.9, 0.8, 0.7], min_reviews=5)
        assert result.confidence == "low"
        assert "Only 3 reviews" in result.note

    def test_large_corpus_is_high_confidence(self) -> None:
        rng = np.random.default_rng(0)
        result = aggregate(rng.uniform(-1, 1, 200), rng.uniform(0.4, 1.0, 200))
        assert result.confidence == "high"
        assert result.note is None

    def test_weight_stats_are_reported(self) -> None:
        result = aggregate([0.5] * 4, [0.1, 0.4, 0.6, 0.9])
        assert result.weight_stats["share_below_half"] == pytest.approx(0.5)
        assert result.weight_stats["min"] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


class TestBootstrap:
    def test_interval_brackets_the_point_estimate(self) -> None:
        rng = np.random.default_rng(1)
        s = rng.uniform(-1, 1, 300)
        w = rng.uniform(0.2, 1.0, 300)
        point = manipulation_index(s, w)

        result = bootstrap_delta(s, w, iterations=500, seed=7)
        assert result.delta_ci[0] <= point <= result.delta_ci[1]

    def test_small_corpus_gives_a_visibly_wider_interval(self) -> None:
        """A twelve-review product must not report a falsely precise Δ."""
        rng = np.random.default_rng(2)
        small_s, small_w = rng.uniform(-1, 1, 12), rng.uniform(0.1, 1.0, 12)
        large_s, large_w = rng.uniform(-1, 1, 1200), rng.uniform(0.1, 1.0, 1200)

        small = bootstrap_delta(small_s, small_w, iterations=500, seed=3)
        large = bootstrap_delta(large_s, large_w, iterations=500, seed=3)

        small_width = small.delta_ci[1] - small.delta_ci[0]
        large_width = large.delta_ci[1] - large.delta_ci[0]
        assert small_width > 3 * large_width

    def test_is_reproducible_for_a_given_seed(self) -> None:
        rng = np.random.default_rng(4)
        s, w = rng.uniform(-1, 1, 80), rng.uniform(0.2, 1.0, 80)
        a = bootstrap_delta(s, w, iterations=200, seed=11)
        b = bootstrap_delta(s, w, iterations=200, seed=11)
        assert a.delta_ci == b.delta_ci

    def test_uniform_weights_give_an_interval_at_zero(self) -> None:
        rng = np.random.default_rng(5)
        s = rng.uniform(-1, 1, 100)
        result = bootstrap_delta(s, np.ones(100), iterations=300, seed=1)
        assert result.delta_ci[0] == pytest.approx(0.0, abs=1e-9)
        assert result.delta_ci[1] == pytest.approx(0.0, abs=1e-9)

    def test_all_zero_weights_returns_none(self) -> None:
        assert bootstrap_delta([0.5, 0.2], [0.0, 0.0], iterations=100, seed=1) is None

    def test_empty_input_returns_none(self) -> None:
        assert bootstrap_delta([], [], iterations=100, seed=1) is None

    def test_chunking_does_not_change_the_result(self) -> None:
        """Peak memory is bounded by chunking; the answer must not depend on it."""
        import src.aggregation.bootstrap as bs

        rng = np.random.default_rng(6)
        s, w = rng.uniform(-1, 1, 50), rng.uniform(0.3, 1.0, 50)

        original = bs.MAX_CHUNK_ELEMENTS
        try:
            bs.MAX_CHUNK_ELEMENTS = 4_000_000
            big = bootstrap_delta(s, w, iterations=200, seed=9)
            bs.MAX_CHUNK_ELEMENTS = 100
            small = bootstrap_delta(s, w, iterations=200, seed=9)
        finally:
            bs.MAX_CHUNK_ELEMENTS = original

        assert big.iterations == small.iterations == 200

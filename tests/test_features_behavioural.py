"""Behavioural and temporal family tests (BUILD_SPEC §7.2.2, §7.2.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import schema
from src.features.base import FeatureInputMissing
from src.features.behavioural import FEATURES as BEHAVIOURAL, BehaviouralExtractor
from src.features.temporal import (
    FEATURES as TEMPORAL,
    SINGLETON_IAT_MINUTES,
    TemporalExtractor,
    bimodality_coefficient,
    daily_series,
    detect_change_points,
    rating_entropy,
)


def _frame(rows: list[dict]) -> pd.DataFrame:
    base = {
        "title": None,
        "body": "an ordinary review body of sufficient length",
        "verified_purchase": True,
        "helpful_votes": 0,
        "product_category": "Electronics",
        "source": "fixture",
        "is_synthetic": False,
        "label_weak": 0,
    }
    out = pd.DataFrame([{**base, **r} for r in rows])
    out["review_id"] = [f"r{i}" for i in range(len(out))]
    # format="mixed": these cases deliberately mix bare dates with full ISO stamps.
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, format="mixed")
    return schema.coerce(out)


#: Everything that does not need review embeddings.
WITHOUT_EMBEDDINGS = [f for f in BEHAVIOURAL if f != "beh_self_duplicate_ratio"]
#: These frames use bare dates, so there is no time of day to read.
DAY_RESOLUTION = [f for f in TEMPORAL if f != "tmp_hour"]


class TestBehavioural:
    def test_review_count_and_singleton_flag(self, offline_cfg) -> None:
        df = _frame(
            [
                {"reviewer_id": "busy", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01"},
                {"reviewer_id": "busy", "product_id": "p2", "rating": 5.0, "timestamp": "2025-01-02"},
                {"reviewer_id": "lone", "product_id": "p1", "rating": 3.0, "timestamp": "2025-01-03"},
            ]
        )
        out = BehaviouralExtractor(offline_cfg, features=WITHOUT_EMBEDDINGS).fit_transform(df)
        assert out["beh_reviewer_review_count"].tolist() == [2.0, 2.0, 1.0]
        assert out["beh_is_singleton"].tolist() == [0.0, 0.0, 1.0]

    def test_max_reviews_in_a_single_day(self, offline_cfg) -> None:
        """The Jindal & Liu signal: a burst of posts from one account in one day."""
        df = _frame(
            [
                {"reviewer_id": "ring", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01T09:00Z"},
                {"reviewer_id": "ring", "product_id": "p2", "rating": 5.0, "timestamp": "2025-01-01T10:00Z"},
                {"reviewer_id": "ring", "product_id": "p3", "rating": 5.0, "timestamp": "2025-01-01T11:00Z"},
                {"reviewer_id": "slow", "product_id": "p1", "rating": 4.0, "timestamp": "2025-01-01"},
                {"reviewer_id": "slow", "product_id": "p2", "rating": 4.0, "timestamp": "2025-06-01"},
            ]
        )
        out = BehaviouralExtractor(offline_cfg, features=WITHOUT_EMBEDDINGS).fit_transform(df)
        assert out["beh_reviewer_max_per_day"].tolist() == [3.0, 3.0, 3.0, 1.0, 1.0]

    def test_five_star_ratio_and_rating_std(self, offline_cfg) -> None:
        df = _frame(
            [
                {"reviewer_id": "shill", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01"},
                {"reviewer_id": "shill", "product_id": "p2", "rating": 5.0, "timestamp": "2025-02-01"},
                {"reviewer_id": "real", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01"},
                {"reviewer_id": "real", "product_id": "p2", "rating": 2.0, "timestamp": "2025-02-01"},
            ]
        )
        out = BehaviouralExtractor(offline_cfg, features=WITHOUT_EMBEDDINGS).fit_transform(df)
        assert out["beh_reviewer_five_star_ratio"].tolist() == [1.0, 1.0, 0.5, 0.5]
        assert out["beh_reviewer_rating_std"].iloc[0] == 0.0
        assert out["beh_reviewer_rating_std"].iloc[2] > 0

    def test_days_after_the_products_first_review(self, offline_cfg) -> None:
        df = _frame(
            [
                {"reviewer_id": "a", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01"},
                {"reviewer_id": "b", "product_id": "p1", "rating": 4.0, "timestamp": "2025-01-11"},
            ]
        )
        out = BehaviouralExtractor(offline_cfg, features=WITHOUT_EMBEDDINGS).fit_transform(df)
        assert out["beh_days_after_first_review"].tolist() == [0.0, 10.0]

    def test_category_breadth(self, offline_cfg) -> None:
        df = _frame(
            [
                {"reviewer_id": "a", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01",
                 "product_category": "Electronics"},
                {"reviewer_id": "a", "product_id": "p2", "rating": 5.0, "timestamp": "2025-01-02",
                 "product_category": "Home_and_Kitchen"},
                {"reviewer_id": "b", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01",
                 "product_category": "Electronics"},
            ]
        )
        out = BehaviouralExtractor(offline_cfg, features=WITHOUT_EMBEDDINGS).fit_transform(df)
        assert out["beh_category_breadth"].tolist() == [2.0, 2.0, 1.0]

    def test_verified_flag_is_passed_through(self, offline_cfg) -> None:
        df = _frame(
            [
                {"reviewer_id": "a", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01",
                 "verified_purchase": False},
                {"reviewer_id": "c", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01",
                 "verified_purchase": True},
            ]
        )
        out = BehaviouralExtractor(offline_cfg, features=["beh_verified_purchase"]).fit_transform(df)
        assert out["beh_verified_purchase"].tolist() == [0.0, 1.0]

    def test_a_missing_flag_is_not_read_as_unverified(self, offline_cfg) -> None:
        """v1 filled an unknown flag with False, so every review in a corpus that
        never recorded verification read as an unverified purchase."""
        df = _frame(
            [
                {"reviewer_id": "a", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01",
                 "verified_purchase": None},
                {"reviewer_id": "b", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01",
                 "verified_purchase": True},
            ]
        )
        with pytest.raises(FeatureInputMissing, match="verified_purchase"):
            BehaviouralExtractor(offline_cfg, features=["beh_verified_purchase"]).fit_transform(df)

    def test_self_duplicate_ratio_detects_recycled_copy(self, offline_cfg) -> None:
        df = _frame(
            [
                {"reviewer_id": "recycler", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01"},
                {"reviewer_id": "recycler", "product_id": "p2", "rating": 5.0, "timestamp": "2025-01-02"},
                {"reviewer_id": "varied", "product_id": "p1", "rating": 4.0, "timestamp": "2025-01-01"},
                {"reviewer_id": "varied", "product_id": "p2", "rating": 4.0, "timestamp": "2025-01-02"},
            ]
        )
        # First reviewer posts the same vector twice; second posts orthogonal ones.
        embeddings = np.array(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype="float32"
        )
        ids = pd.Index(df["review_id"].to_numpy(), name="review_id")
        out = BehaviouralExtractor(offline_cfg, embeddings=embeddings, embedding_ids=ids).fit_transform(df)
        assert out["beh_self_duplicate_ratio"].iloc[0] == 1.0
        assert out["beh_self_duplicate_ratio"].iloc[2] == 0.0

    def test_self_duplication_without_embeddings_is_refused(self, offline_cfg) -> None:
        """It used to be imputed to a constant; a constant is not a measurement."""
        df = _frame([{"reviewer_id": "a", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01"}])
        with pytest.raises(FeatureInputMissing, match="embeddings"):
            BehaviouralExtractor(offline_cfg, features=["beh_self_duplicate_ratio"]).fit_transform(df)


class TestTemporal:
    def test_min_inter_arrival_time(self, offline_cfg) -> None:
        df = _frame(
            [
                {"reviewer_id": "fast", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01T09:00Z"},
                {"reviewer_id": "fast", "product_id": "p2", "rating": 5.0, "timestamp": "2025-01-01T09:05Z"},
                {"reviewer_id": "solo", "product_id": "p1", "rating": 4.0, "timestamp": "2025-01-01T09:00Z"},
            ]
        )
        out = TemporalExtractor(offline_cfg, features=DAY_RESOLUTION).fit_transform(df)
        assert out["tmp_reviewer_min_iat"].iloc[0] == pytest.approx(5.0)
        assert out["tmp_reviewer_min_iat"].iloc[2] == SINGLETON_IAT_MINUTES

    def test_day_of_week_and_hour(self, offline_cfg) -> None:
        df = _frame(
            [{"reviewer_id": "a", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-06T14:30Z"}]
        )
        out = TemporalExtractor(offline_cfg, features=TEMPORAL).fit_transform(df)
        assert out["tmp_dow"].iloc[0] == 0.0  # 2025-01-06 is a Monday
        assert out["tmp_hour"].iloc[0] == 14.0

    def test_hour_is_refused_on_day_resolution_timestamps(self, offline_cfg) -> None:
        df = _frame([{"reviewer_id": "a", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-06"}])
        with pytest.raises(FeatureInputMissing, match="midnight"):
            TemporalExtractor(offline_cfg, features=["tmp_hour"]).fit_transform(df)

    def test_burst_flag_fires_on_an_injected_spike(self, offline_cfg) -> None:
        """A quiet trickle for a year, then 80 reviews in two days."""
        rows = [
            {"reviewer_id": f"u{i}", "product_id": "p1", "rating": 4.0,
             "timestamp": pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=2 * i)}
            for i in range(180)
        ]
        rows += [
            {"reviewer_id": f"ring{i}", "product_id": "p1", "rating": 5.0,
             "timestamp": pd.Timestamp("2025-02-01", tz="UTC") + pd.Timedelta(hours=i)}
            for i in range(80)
        ]
        out = TemporalExtractor(offline_cfg, features=DAY_RESOLUTION).fit_transform(_frame(rows))
        assert out["tmp_in_burst"].iloc[180:].sum() > 0
        assert out["tmp_arrival_zscore"].iloc[180:].max() > 3.0

    def test_no_burst_in_a_steady_stream(self, offline_cfg) -> None:
        rows = [
            {"reviewer_id": f"u{i}", "product_id": "p1", "rating": 4.0,
             "timestamp": pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=i)}
            for i in range(365)
        ]
        out = TemporalExtractor(offline_cfg, features=DAY_RESOLUTION).fit_transform(_frame(rows))
        assert out["tmp_in_burst"].sum() == 0


class TestTemporalStatistics:
    def test_rating_entropy_is_maximal_when_uniform(self) -> None:
        uniform = rating_entropy(np.array([10, 10, 10, 10, 10]))
        skewed = rating_entropy(np.array([50, 0, 0, 0, 0]))
        assert uniform == pytest.approx(np.log2(5))
        assert skewed == 0.0

    def test_bimodality_higher_for_two_humps(self) -> None:
        rng = np.random.default_rng(0)
        two_humps = np.concatenate([np.ones(60), np.full(60, 5.0)])
        one_hump = rng.normal(4.0, 0.6, 120)
        assert bimodality_coefficient(two_humps) > bimodality_coefficient(one_hump)

    def test_bimodality_needs_enough_points(self) -> None:
        assert np.isnan(bimodality_coefficient(np.array([1.0, 2.0])))

    def test_cusum_finds_a_level_shift(self) -> None:
        rng = np.random.default_rng(1)
        idx = pd.date_range("2025-01-01", periods=120, freq="D", tz="UTC")
        values = np.concatenate([rng.normal(0.2, 0.05, 60), rng.normal(0.9, 0.05, 60)])
        points = detect_change_points(pd.Series(values, index=idx))
        assert points
        assert any(abs((p - idx[60]).days) < 15 for p in points)

    def test_cusum_is_quiet_on_stationary_noise(self) -> None:
        rng = np.random.default_rng(2)
        idx = pd.date_range("2025-01-01", periods=120, freq="D", tz="UTC")
        series = pd.Series(rng.normal(0.5, 0.05, 120), index=idx)
        assert len(detect_change_points(series)) <= 2

    def test_daily_series_shape(self) -> None:
        df = _frame(
            [
                {"reviewer_id": "a", "product_id": "p1", "rating": 5.0, "timestamp": "2025-01-01T09:00Z"},
                {"reviewer_id": "b", "product_id": "p1", "rating": 3.0, "timestamp": "2025-01-01T18:00Z"},
                {"reviewer_id": "c", "product_id": "p1", "rating": 1.0, "timestamp": "2025-01-05T09:00Z"},
            ]
        )
        out = daily_series(df)
        assert out["review_count"].tolist() == [2, 1]
        assert out["mean_rating"].tolist() == [4.0, 1.0]

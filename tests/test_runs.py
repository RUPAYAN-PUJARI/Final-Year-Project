"""What a run reports (SPEC_v3 §6.3), tested directly on scored frames.

These are the guts of every report: the verdict, the strip, the share of Δ each
review carries, and the two views that exist only when the corpus can support
them. The API wiring around them is tested in `test_api.py`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import schema
from src.runs import analysis
from src.runs.store import RunStore


def scored_frame(n: int = 40, *, reviewerless: bool = False, dateless: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "review_id": [f"r{i:03d}" for i in range(n)],
            "product_id": [f"p{i % 4}" for i in range(n)],
            "reviewer_id": pd.NA if reviewerless else [f"u{i % 9}" for i in range(n)],
            "rating": rng.integers(1, 6, n).astype(float),
            "title": "A title",
            "body": [f"review body number {i} with a few words" for i in range(n)],
            "timestamp": pd.NaT if dateless else pd.date_range("2024-01-01", periods=n, freq="3D", tz="UTC"),
            "helpful_votes": rng.integers(0, 5, n),
            "source": "fixture",
        }
    )
    frame = schema.coerce(frame)
    frame["s"] = np.clip(rng.normal(0.4, 0.4, n), -1, 1)
    frame["w"] = np.clip(rng.beta(6, 2, n), 0.01, 1.0)
    frame["p_manipulated"] = 1 - frame["w"]
    frame["p_tabular"] = frame["p_manipulated"]
    frame["p_text"] = frame["p_manipulated"]
    return frame


@pytest.fixture
def scored() -> pd.DataFrame:
    return scored_frame()


class TestVerdict:
    def test_headline_numbers_agree_with_the_formulas(self, cfg, scored) -> None:
        v = analysis.verdict(cfg, scored)
        s, w = scored["s"].to_numpy(), scored["w"].to_numpy()
        assert v["naive"] == pytest.approx(s.mean())
        assert v["trust_weighted"] == pytest.approx((w * s).sum() / w.sum())
        assert v["manipulation_index"] == pytest.approx(v["naive"] - v["trust_weighted"])
        assert v["manipulation_exposure"] == pytest.approx((1 - w).mean())

    def test_the_interval_brackets_the_estimate(self, cfg, scored) -> None:
        v = analysis.verdict(cfg, scored)
        lo, hi = v["delta_ci"]
        assert lo <= v["manipulation_index"] <= hi
        assert v["bootstrap_iterations"] > 0

    def test_sample_confidence_is_separate_from_the_capability_tier(self, cfg) -> None:
        v = analysis.verdict(cfg, scored_frame(3))
        assert v["sample_confidence"] == "low"
        assert "3 reviews" in (v["note"] or "")


class TestStripAndDrivers:
    def test_every_review_is_a_tick_until_the_cap(self, scored) -> None:
        assert len(analysis.strip(scored["w"].to_numpy())) == len(scored)
        many = np.random.default_rng(1).random(analysis.MAX_STRIP_TICKS * 2)
        assert len(analysis.strip(many)) == analysis.MAX_STRIP_TICKS

    def test_contributions_sum_to_delta_exactly(self, cfg, scored) -> None:
        """The claim the drivers table makes about itself."""
        delta = analysis.verdict(cfg, scored)["manipulation_index"]
        assert analysis.contributions(scored).sum() == pytest.approx(delta, abs=1e-12)

    def test_drivers_lead_with_the_reviews_pulling_delta(self, scored) -> None:
        drivers = analysis.drivers(scored, k=5)
        contributions = [r["contribution"] for r in drivers["reviews"]]
        sign = 1 if drivers["delta"] >= 0 else -1
        assert contributions == sorted(contributions, key=lambda c: -sign * c)
        assert len(drivers["products"]) <= 4

    def test_a_corpus_with_no_credible_review_does_not_divide_by_zero(self, scored) -> None:
        flattened = scored.assign(w=0.0)
        assert analysis.contributions(flattened).abs().sum() == 0.0


class TestConditionalViews:
    def test_timeline_explains_itself_when_there_are_no_dates(self) -> None:
        payload = analysis.timeline(scored_frame(dateless=True), pd.DataFrame())
        assert payload["available"] is False
        assert "no review dates" in payload["reason"]

    def test_timeline_reports_periods_and_both_series(self, scored) -> None:
        payload = analysis.timeline(scored, pd.DataFrame())
        assert payload["available"] is True
        assert payload["points"]
        assert {"naive", "trust", "mean_w", "in_burst"} <= set(payload["points"][0])

    def test_network_explains_itself_without_reviewer_ids(self, cfg) -> None:
        payload = analysis.network(cfg, scored_frame(reviewerless=True))
        assert payload["available"] is False
        assert "reviewer id" in payload["reason"]
        assert "relational" in payload["reason"]

    def test_network_draws_accounts_and_products(self, cfg, scored) -> None:
        payload = analysis.network(cfg, scored)
        assert payload["available"] is True
        kinds = {node["kind"] for node in payload["nodes"]}
        assert kinds == {"reviewer", "product"}
        assert all(node["label"].startswith("acct-") for node in payload["nodes"] if node["kind"] == "reviewer")

    def test_network_says_so_when_nobody_reviewed_twice(self, cfg) -> None:
        once = scored_frame(6)
        once["reviewer_id"] = [f"u{i}" for i in range(6)]
        payload = analysis.network(cfg, once)
        assert payload["available"] is False
        assert "more than once" in payload["reason"]


class TestReviewPage:
    def test_sorting_and_paging(self, scored) -> None:
        page = analysis.review_page(scored, page=2, size=10, sort="w", descending=False, max_weight=None)
        assert page["page"] == 2 and len(page["items"]) == 10
        assert page["pages"] == 4
        weights = [item["w"] for item in page["items"]]
        assert weights == sorted(weights)

    def test_filtering_by_weight(self, scored) -> None:
        page = analysis.review_page(scored, page=1, size=50, sort="w", descending=False, max_weight=0.5)
        assert all(item["w"] <= 0.5 for item in page["items"])

    def test_an_unsortable_column_falls_back_rather_than_failing(self, scored) -> None:
        page = analysis.review_page(scored, page=1, size=5, sort="nonsense", descending=True, max_weight=None)
        assert page["sort"] == "w"

    def test_reviewer_ids_never_leave_as_themselves(self, scored) -> None:
        page = analysis.review_page(scored, page=1, size=50, sort="w", descending=False, max_weight=None)
        assert all(item["reviewer_ref"].startswith("acct-") for item in page["items"])
        assert not any(item["reviewer_ref"] in set(scored["reviewer_id"]) for item in page["items"])


def test_the_store_lives_inside_the_configured_runs_path(tmp_cfg, tmp_path):
    """Redirecting `paths.runs` must move the database with it.

    The run records and the per-run directories they point at are one store;
    configuring them separately let a test write into the real database and
    lock a running audit out of it.
    """
    store = RunStore.for_config(tmp_cfg)
    # Compare the database path itself, not the rendered URL: newer SQLAlchemy
    # percent-encodes a Windows drive colon (`C%3A`), so a substring check on
    # the URL passed on Linux and failed on Windows for the same, correct store.
    database = Path(store.engine.url.database).resolve()
    assert database.is_relative_to(tmp_path.resolve())
    assert "data/runs/trustlens.db" not in database.as_posix()


def test_a_postgres_url_is_left_alone(tmp_cfg):
    """BUILD_SPEC §3: swapping to Postgres stays a connection-string change."""
    tmp_cfg.api.db_url = "postgresql+psycopg://user@localhost/trustlens"
    assert tmp_cfg.api.resolved_db_url(tmp_cfg.paths.runs) == tmp_cfg.api.db_url

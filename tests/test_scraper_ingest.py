"""Scraped pages becoming auditable reviews.

Driven entirely through the offline snapshots of the testingurl.dev sandbox, so
the suite still never touches the network. What is under test is the join: that
scraped markup lands on the §5 contract, that absent fields stay absent so the
capability system can refuse a family rather than compute it on zeros, and that
robots.txt is obeyed before a page is read.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.scraping.http import HttpClient
from src.scraping.ingest import scrape_reviews, to_contract
from src.scraping.robots import RobotsPolicy
from tests import testingurl

pytestmark = pytest.mark.skipif(
    not testingurl.available(),
    reason="testingurl fixtures missing; run `python -m scripts.refresh_fixtures`",
)


def _client() -> HttpClient:
    return HttpClient(transport=testingurl.ReplayTransport(), sleep=lambda _s: None)


def _no_wait(_seconds: float) -> None:
    """Politeness delays are real; waiting for them in a test is not."""


class TestTheContract:
    def test_reviews_reach_the_contract(self) -> None:
        frame, report = scrape_reviews(
            testingurl.url("/scraping/structured-data/reviews"),
            client=_client(), sleep=_no_wait, max_pages=1,
        )
        assert report.reviews_found == len(frame) > 0
        for column in ("review_id", "product_id", "body", "rating", "source"):
            assert column in frame.columns
        assert frame["body"].str.len().gt(0).all(), "an empty body is not a review"
        assert frame["source"].eq("scraped").all()

    def test_what_the_page_lacks_stays_absent(self) -> None:
        """Review markup carries no date: the column must be null, not zero."""
        frame, _ = scrape_reviews(
            testingurl.url("/scraping/structured-data/reviews"),
            client=_client(), sleep=_no_wait, max_pages=1,
        )
        assert frame["timestamp"].isna().all()
        assert frame["helpful_votes"].isna().all()
        assert frame["verified_purchase"].isna().all()

    def test_review_ids_are_stable_and_unique(self) -> None:
        first, _ = scrape_reviews(
            testingurl.url("/scraping/structured-data/reviews"),
            client=_client(), sleep=_no_wait, max_pages=1,
        )
        again, _ = scrape_reviews(
            testingurl.url("/scraping/structured-data/reviews"),
            client=_client(), sleep=_no_wait, max_pages=1,
        )
        assert first["review_id"].is_unique
        assert list(first["review_id"]) == list(again["review_id"]), "ids must survive a re-scrape"

    def test_a_ten_point_score_is_rescaled(self) -> None:
        from src.scraping.extract import ScrapedReview

        out = to_contract([("http://x/p", ScrapedReview(author="A", rating=10.0, body="Loved it", best_rating=10.0))])
        assert out["rating"].iloc[0] == pytest.approx(5.0)

    def test_a_blank_body_is_dropped_not_kept(self) -> None:
        from src.scraping.extract import ScrapedReview

        out = to_contract([
            ("http://x/p", ScrapedReview(author="A", rating=5.0, body="   ")),
            ("http://x/p", ScrapedReview(author="B", rating=4.0, body="A real review body")),
        ])
        assert len(out) == 1


class TestPoliteness:
    def test_a_disallowed_page_is_not_read(self) -> None:
        """robots.txt is consulted before the markup is parsed."""

        class Refuses(RobotsPolicy):
            def allowed(self, url: str) -> bool:
                return False

            def crawl_delay(self, url: str, default: float) -> float:
                return 0.0

        frame, report = scrape_reviews(
            testingurl.url("/scraping/structured-data/reviews"),
            client=_client(), sleep=_no_wait, max_pages=1,
            robots=Refuses(_client()),
        )
        assert frame.empty
        assert report.pages_blocked >= 1
        assert any("robots.txt" in note for note in report.notes)

    def test_the_site_can_ask_for_a_longer_delay(self) -> None:
        class Slow(RobotsPolicy):
            def allowed(self, url: str) -> bool:
                return True

            def crawl_delay(self, url: str, default: float) -> float:
                return max(default, 5.0)

        waited: list[float] = []
        scrape_reviews(
            testingurl.url("/scraping/structured-data/reviews"),
            client=_client(), sleep=waited.append, max_pages=1, robots=Slow(_client()),
        )
        assert waited and max(waited) >= 5.0, "the site's own crawl delay was ignored"


def test_a_scrape_produces_a_frame_the_schema_accepts() -> None:
    """The point of the whole exercise: it can go straight into the pipeline."""
    from src.data import schema

    frame, _ = scrape_reviews(
        testingurl.url("/scraping/structured-data/reviews"),
        client=_client(), sleep=_no_wait, max_pages=1,
    )
    coerced = schema.coerce(frame)
    assert isinstance(coerced, pd.DataFrame)
    assert len(coerced) == len(frame)


class TestDefaultClient:
    """The path every real caller takes.

    Both the CLI command and the API's job worker call `scrape_to_dataset`
    without injecting a client, so the default must build a working one. Every
    other test in this file injects a replay transport, which is precisely why
    a broken default could sit here unnoticed.
    """

    def test_the_default_client_is_built_and_usable(self) -> None:
        """Constructed, not sent through: this test stays offline."""
        from src.scraping.ingest import default_client

        client = default_client()
        assert client.transport is not None
        assert client.timeout > 0

    def test_it_identifies_itself_as_the_agent_robots_is_checked_against(self) -> None:
        """Otherwise robots.txt is evaluated against a name we do not send,
        and a site's rules for us are read from somebody else's stanza."""
        from src.scraping.ingest import default_client
        from src.scraping.robots import USER_AGENT

        sent = default_client().transport.session.headers["User-Agent"]
        assert USER_AGENT in sent, f"sends {sent!r}, robots checked as {USER_AGENT!r}"

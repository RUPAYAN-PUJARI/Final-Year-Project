"""Pagination and crawl safety (task §4, §7).

Every test here is really the same test: **does the loop stop?** An unbounded
pager or a crawler without a visited set will walk a link graph forever, and the
way you find out is a rate-limit ban on somebody else's server.

So each walk is asserted three ways: it collected everything, it collected
nothing twice, and it terminated for the *right reason*. That last one matters —
`StopReason.EXHAUSTED` and `StopReason.MAX_PAGES` both look like "it finished"
from the outside, and only one of them means the data is complete.
"""

from __future__ import annotations

import pytest

from src.scraping.crawl import (
    DEFAULT_MAX_PAGES,
    LinkCrawler,
    Paginator,
    StopReason,
    json_items,
    json_offset_next,
    offset_next,
    rel_next,
)
from src.scraping.extract import extract_products
from src.scraping.http import HttpClient, RedirectLoop, TooManyRedirects
from tests import testingurl

pytestmark = pytest.mark.skipif(
    not testingurl.available(),
    reason="testingurl fixtures missing; run `python -m scripts.refresh_fixtures`",
)

#: The sandbox serves 60 products across 6 pages of 10.
TOTAL_ITEMS = 60
TOTAL_PAGES = 6


@pytest.fixture
def transport() -> testingurl.ReplayTransport:
    return testingurl.ReplayTransport()


@pytest.fixture
def client(transport: testingurl.ReplayTransport) -> HttpClient:
    return HttpClient(transport, sleep=lambda _: None)


# ---------------------------------------------------------------------------
# §4 — pagination
# ---------------------------------------------------------------------------


class TestNumberedPagination:
    def test_walks_every_page_and_terminates(self, client: HttpClient) -> None:
        pager = Paginator(client, key=lambda p: p.product_id)
        result = pager.walk(
            testingurl.url("/scraping/pagination/page/1"),
            extract=lambda html, _url: extract_products(html),
            next_url=rel_next,
        )
        assert result.pages_fetched == TOTAL_PAGES
        assert result.stop_reason == StopReason.EXHAUSTED
        assert result.complete

    def test_collects_every_item_exactly_once(self, client: HttpClient) -> None:
        pager = Paginator(client, key=lambda p: p.product_id)
        result = pager.walk(
            testingurl.url("/scraping/pagination/page/1"),
            extract=lambda html, _url: extract_products(html),
            next_url=rel_next,
        )
        ids = [p.product_id for p in result.items]
        assert len(ids) == TOTAL_ITEMS
        assert len(set(ids)) == TOTAL_ITEMS, "duplicate items across pages"

    def test_no_page_is_fetched_twice(self, client: HttpClient, transport) -> None:
        pager = Paginator(client, key=lambda p: p.product_id)
        pager.walk(
            testingurl.url("/scraping/pagination/page/1"),
            extract=lambda html, _url: extract_products(html),
            next_url=rel_next,
        )
        assert len(transport.requested) == len(set(transport.requested))


class TestOffsetPagination:
    def test_walks_to_the_end(self, client: HttpClient) -> None:
        pager = Paginator(client, key=lambda p: p.product_id)
        result = pager.walk(
            testingurl.url("/scraping/pagination/offset?start=0&limit=10"),
            extract=lambda html, _url: extract_products(html),
            next_url=offset_next(step=10),
        )
        assert len(result.items) == TOTAL_ITEMS
        assert result.stop_reason in {StopReason.EXHAUSTED, StopReason.NO_PROGRESS}

    def test_stops_when_a_page_adds_nothing(self, client: HttpClient) -> None:
        """Offset pagination has no `hasMore`; running past the end must stop."""
        pager = Paginator(client, key=lambda p: p.product_id)
        result = pager.walk(
            testingurl.url("/scraping/pagination/offset?start=0&limit=10"),
            extract=lambda html, _url: extract_products(html),
            next_url=offset_next(step=10),
        )
        assert result.pages_fetched <= TOTAL_PAGES + 1


class TestJsonApiPagination:
    """load-more and infinite-scroll, tested at the JSON API rather than in a browser."""

    @pytest.mark.parametrize(
        "path", ["/scraping/load-more/api", "/scraping/infinite-scroll/api"]
    )
    def test_collects_all_sixty_items(self, client: HttpClient, path: str) -> None:
        pager = Paginator(client, key=lambda item: item["id"])
        result = pager.walk(
            testingurl.url(f"{path}?offset=0"),
            extract=json_items("items"),
            next_url=json_offset_next(step=10),
            json_mode=True,
        )
        ids = [item["id"] for item in result.items]
        assert ids == list(range(1, TOTAL_ITEMS + 1))
        assert result.stop_reason == StopReason.EXHAUSTED

    def test_stops_on_has_more_false(self, client: HttpClient) -> None:
        pager = Paginator(client, key=lambda item: item["id"])
        result = pager.walk(
            testingurl.url("/scraping/load-more/api?offset=0"),
            extract=json_items("items"),
            next_url=json_offset_next(step=10),
            json_mode=True,
        )
        # hasMore flips false on the 6th call, so the 7th is never made.
        assert result.pages_fetched == 6

    def test_a_wrong_step_silently_loses_items(self, client: HttpClient) -> None:
        """Documents a real trap: the API returns 10 per call regardless of the
        offset you ask for, so a step of 12 skips items and still 'succeeds'."""
        pager = Paginator(client, key=lambda item: item["id"])
        result = pager.walk(
            testingurl.url("/scraping/load-more/api?offset=0"),
            extract=json_items("items"),
            next_url=json_offset_next(step=12),
            json_mode=True,
        )
        assert len(result.items) < TOTAL_ITEMS


class TestPaginationCaps:
    def test_max_pages_trips_and_is_reported(self, client: HttpClient) -> None:
        """The cap must be visible in the result, not a silent truncation."""
        pager = Paginator(client, max_pages=3, key=lambda p: p.product_id)
        result = pager.walk(
            testingurl.url("/scraping/pagination/page/1"),
            extract=lambda html, _url: extract_products(html),
            next_url=rel_next,
        )
        assert result.pages_fetched == 3
        assert result.stop_reason == StopReason.MAX_PAGES
        assert not result.complete, "a capped walk must not claim to be complete"
        assert len(result.items) == 30

    def test_cap_bounds_a_next_link_that_points_at_itself(self, client: HttpClient) -> None:
        """A self-referential `rel="next"` is an infinite loop by construction."""
        pager = Paginator(client, max_pages=5, key=lambda p: p.product_id)
        result = pager.walk(
            testingurl.url("/scraping/pagination/page/1"),
            extract=lambda html, _url: extract_products(html),
            next_url=lambda _payload, url, _page: url,  # always "next" is here
        )
        assert result.pages_fetched == 1
        assert result.stop_reason == StopReason.NO_PROGRESS

    def test_cap_bounds_an_api_that_always_claims_more(self, client: HttpClient) -> None:
        pager = Paginator(client, max_pages=4, key=lambda item: item["id"])
        result = pager.walk(
            testingurl.url("/scraping/load-more/api?offset=0"),
            extract=json_items("items"),
            next_url=lambda _p, url, page: testingurl.url(
                f"/scraping/load-more/api?offset={page * 10}"
            ),
            json_mode=True,
        )
        assert result.pages_fetched == 4
        assert result.stop_reason == StopReason.MAX_PAGES

    def test_there_is_a_default_cap_at_all(self) -> None:
        assert DEFAULT_MAX_PAGES > 0


# ---------------------------------------------------------------------------
# §7 — crawl safety
# ---------------------------------------------------------------------------


class TestRedirectSafety:
    def test_redirect_loop_is_detected_and_aborted(self, client: HttpClient) -> None:
        """loop/a -> loop/b -> loop/a. Without detection this never returns."""
        with pytest.raises(RedirectLoop):
            client.get(testingurl.url("/scraping/redirect-mechanisms/loop/a"))

    def test_loop_detection_names_the_cycle(self, client: HttpClient) -> None:
        with pytest.raises(RedirectLoop, match="loop"):
            client.get(testingurl.url("/scraping/redirect-mechanisms/loop/b"))

    def test_loop_aborts_quickly_rather_than_exhausting_the_cap(
        self, client: HttpClient, transport
    ) -> None:
        with pytest.raises(RedirectLoop):
            client.get(testingurl.url("/scraping/redirect-mechanisms/loop/a"))
        # Two hops is enough to prove a cycle; anything more is wasted requests.
        assert len(transport.requested) <= 3

    def test_redirect_chain_is_followed_to_its_destination(self, client: HttpClient) -> None:
        response = client.get(testingurl.url("/scraping/links/redirect-chain/5"))
        assert response.status == 200
        assert response.url.endswith("/redirect-chain/0")

    def test_a_chain_longer_than_the_cap_raises(self, transport) -> None:
        tight = HttpClient(transport, max_redirects=2, sleep=lambda _: None)
        with pytest.raises(TooManyRedirects):
            tight.get(testingurl.url("/scraping/links/redirect-chain/5"))

    def test_loop_is_distinguishable_from_a_long_chain(self) -> None:
        """A longer cap fixes a long chain; it never fixes a loop."""
        assert issubclass(RedirectLoop, TooManyRedirects)


class TestLinkCrawling:
    def test_circular_links_do_not_cause_an_infinite_crawl(self, client: HttpClient) -> None:
        """circular -> b -> c -> circular. The visited set is the only thing
        standing between this and an unbounded walk."""
        crawler = LinkCrawler(client, max_pages=20)
        result = crawler.crawl(
            testingurl.url("/scraping/links/circular"),
            link_filter=lambda href: "/scraping/links/circular" in href,
        )
        assert result.stop_reason == StopReason.EXHAUSTED
        assert result.pages_fetched == 3
        assert len(result.visited) == len(set(result.visited))

    def test_broken_links_are_logged_and_stepped_over(self, client: HttpClient) -> None:
        """One 404 in a link graph must not end the crawl."""
        crawler = LinkCrawler(client, max_pages=25)
        result = crawler.crawl(
            testingurl.url("/scraping/links/broken"),
            link_filter=lambda href: "/scraping/links/" in href,
        )
        assert result.pages_fetched >= 1
        assert result.stop_reason != StopReason.ERROR
        assert any("NotFound" in e for e in result.errors), (
            "the broken-links page should have produced at least one 404"
        )

    def test_crawler_respects_its_page_cap(self, client: HttpClient) -> None:
        crawler = LinkCrawler(client, max_pages=2)
        result = crawler.crawl(testingurl.url("/scraping/links/circular"))
        assert result.pages_fetched == 2
        assert result.stop_reason == StopReason.MAX_PAGES

    def test_crawler_stays_on_the_same_host(self, client: HttpClient) -> None:
        crawler = LinkCrawler(client, max_pages=5, same_host_only=True)
        result = crawler.crawl(testingurl.url("/scraping/links/circular"))
        assert all("testingurl.dev" in url for url in result.visited)

    def test_a_page_visited_once_is_never_refetched(self, client: HttpClient, transport) -> None:
        crawler = LinkCrawler(client, max_pages=20)
        crawler.crawl(
            testingurl.url("/scraping/links/circular"),
            link_filter=lambda href: "/scraping/links/circular" in href,
        )
        fetched = [u for u in transport.requested if not u.startswith("POST")]
        assert len(fetched) == len(set(fetched))

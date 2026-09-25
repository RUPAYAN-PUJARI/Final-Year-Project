"""The scraping endpoints.

A scrape is dispatched to a worker and polled, so the tests drive it the way
the browser does: start, then poll until it settles. The scrape itself is
stubbed — what is under test is the endpoint contract and the job lifecycle,
not the HTML parsing, which `test_scraper_ingest.py` covers against snapshots.
"""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from src.api import deps
from src.api.main import app
from src.api.routes import scrape as scrape_route


@pytest.fixture
def client(tmp_cfg, monkeypatch):
    """The app wired to tmp paths, with a fresh scrape manager each test."""
    from src.scraping.jobs import ScrapeManager

    app.dependency_overrides[deps.get_settings] = lambda: tmp_cfg
    monkeypatch.setattr(scrape_route, "_manager", ScrapeManager(tmp_cfg))
    monkeypatch.setattr(scrape_route, "manager", lambda cfg: scrape_route._manager)
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _settle(client, job_id: str, tries: int = 50) -> dict:
    for _ in range(tries):
        body = client.get(f"/api/v1/scrape/{job_id}").json()
        if body["status"] in {"done", "failed"}:
            return body
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never settled")


class TestTargets:
    def test_configured_targets_are_listed_with_their_state(self, client) -> None:
        body = client.get("/api/v1/scrape/targets").json()
        assert "max_pages" in body and "delay" in body
        for target in body["targets"]:
            assert set(target) == {"name", "url", "licence", "licence_source", "is_placeholder"}

    def test_the_shipped_target_is_marked_a_placeholder(self, client) -> None:
        """It stays obvious that a real link has not been set yet."""
        body = client.get("/api/v1/scrape/targets").json()
        if body["targets"]:
            assert any(t["is_placeholder"] for t in body["targets"])


class TestStarting:
    BODY = {
        "url": "https://example.com/reviews",
        "display_name": "Example reviews",
        "licence": "site terms permit research use",
        "licence_source": "their terms page",
    }

    def test_a_placeholder_url_is_refused(self, client) -> None:
        response = client.post(
            "/api/v1/scrape", json={**self.BODY, "url": "https://example.invalid/product/reviews"}
        )
        assert response.status_code == 422
        assert "placeholder" in response.json()["detail"].lower()

    def test_a_url_without_a_scheme_is_refused(self, client) -> None:
        response = client.post("/api/v1/scrape", json={**self.BODY, "url": "example.com/reviews"})
        assert response.status_code == 422

    def test_terms_are_required(self, client) -> None:
        """Scraped text is somebody else's words; the terms travel with it."""
        response = client.post(
            "/api/v1/scrape", json={**self.BODY, "licence": "", "licence_source": ""}
        )
        assert response.status_code == 422

    def test_a_started_scrape_is_polled_to_completion(self, client, monkeypatch) -> None:
        import src.scraping.ingest as ingest
        from src.scraping.ingest import ScrapeReport

        class Entry:
            id = "upload_example_reviews_abc123"

        def fake(cfg, url, **kwargs):
            report = ScrapeReport(start_url=url, pages_fetched=2, reviews_found=7)
            return Entry(), report

        monkeypatch.setattr(ingest, "scrape_to_dataset", fake)

        started = client.post("/api/v1/scrape", json=self.BODY)
        assert started.status_code == 202
        job_id = started.json()["job_id"]

        final = _settle(client, job_id)
        assert final["status"] == "done"
        assert final["dataset_id"] == Entry.id
        assert final["report"]["reviews_found"] == 7
        assert final["finished_at"]

    def test_a_failing_scrape_reports_why_and_stores_nothing(self, client, monkeypatch) -> None:
        import src.scraping.ingest as ingest

        def boom(cfg, url, **kwargs):
            raise ValueError("no reviews found at that page")

        monkeypatch.setattr(ingest, "scrape_to_dataset", boom)

        job_id = client.post("/api/v1/scrape", json=self.BODY).json()["job_id"]
        final = _settle(client, job_id)
        assert final["status"] == "failed"
        assert "no reviews found" in final["error"]
        assert final["dataset_id"] is None

    def test_an_unknown_job_is_a_404(self, client) -> None:
        assert client.get("/api/v1/scrape/scrape-nope").status_code == 404


class TestTheWorkerCallsTheRealSignature:
    """A stub accepts anything, so the tests above cannot catch a call that
    does not match `scrape_to_dataset`. This checks the real one, and would
    have caught the missing-transport bug the live check found."""

    def test_the_arguments_the_worker_passes_are_accepted(self) -> None:
        import inspect

        from src.scraping.ingest import scrape_to_dataset

        inspect.signature(scrape_to_dataset).bind(
            object(),  # cfg
            "https://example.com/reviews",
            display_name="n",
            licence="l",
            licence_source="s",
            max_pages=5,
            delay=1.0,
        )

    def test_scraping_without_an_injected_client_is_a_supported_call(self) -> None:
        """Every caller in the app omits `client`; only tests pass one."""
        import inspect

        from src.scraping.ingest import scrape_to_dataset

        assert inspect.signature(scrape_to_dataset).parameters["client"].default is None


class TestStorefronts:
    def test_the_configured_storefronts_are_listed(self, client) -> None:
        body = client.get("/api/v1/scrape/storefronts").json()
        assert body["max_reviews_per_product"] > 0
        for store in body["storefronts"]:
            assert set(store) == {"id", "name", "url", "dialect", "licence", "licence_source"}

    def test_every_shipped_storefront_names_a_dialect_that_exists(self, client) -> None:
        """A typo here would only surface as a failed search against the network."""
        from src.scraping.storefronts import DIALECTS

        for store in client.get("/api/v1/scrape/storefronts").json()["storefronts"]:
            assert store["dialect"] in DIALECTS, store

    def test_every_shipped_storefront_records_its_terms(self, client) -> None:
        """Scraped text is somebody else's words wherever it came from."""
        for store in client.get("/api/v1/scrape/storefronts").json()["storefronts"]:
            assert store["licence"].strip(), store["id"]
            assert store["licence_source"].strip(), store["id"]


class TestProductSearch:
    def test_a_search_runs_as_a_job_and_returns_its_hits(self, client, monkeypatch) -> None:
        from src.scraping import storefronts as sf

        hit = sf.SearchHit(
            product=sf.StoreProduct(
                site_id="novacart", site_name="NovaCart", product_id="p1",
                name="Corevolt PowerBank 20K", review_count=411,
            ),
            score=0.92,
        )
        result = sf.SearchResult(
            query="powerbank", hits=[hit],
            sites=[sf.SiteOutcome(site_id="novacart", site_name="NovaCart", products_seen=20, matches=1)],
        )
        monkeypatch.setattr(sf, "search", lambda cfg, q, **kw: result)

        started = client.post("/api/v1/scrape/search", json={"query": "powerbank"})
        assert started.status_code == 202
        final = _settle(client, started.json()["job_id"])
        assert final["status"] == "done"
        assert final["kind"] == "search"
        assert final["dataset_id"] is None, "a search stores nothing by itself"
        assert final["report"]["hits"][0]["name"] == "Corevolt PowerBank 20K"

    def test_a_search_that_matches_nothing_succeeds_and_says_so(self, client, monkeypatch) -> None:
        """No match is an answer, not a failure."""
        from src.scraping import storefronts as sf

        empty = sf.SearchResult(
            query="lawnmower", hits=[],
            sites=[sf.SiteOutcome(site_id="novacart", site_name="NovaCart", products_seen=20)],
        )
        monkeypatch.setattr(sf, "search", lambda cfg, q, **kw: empty)

        job_id = client.post("/api/v1/scrape/search", json={"query": "lawnmower"}).json()["job_id"]
        final = _settle(client, job_id)
        assert final["status"] == "done"
        assert final["report"]["hits"] == []
        assert "no product" in final["message"].lower()

    def test_every_storefront_being_down_is_a_failure_not_an_empty_result(self, client, monkeypatch) -> None:
        """Otherwise three dead hosts look exactly like a product nobody stocks."""
        from src.scraping import storefronts as sf

        down = sf.SearchResult(
            query="powerbank", hits=[],
            sites=[sf.SiteOutcome(site_id="a", site_name="A", error="Timeout: too slow")],
        )
        monkeypatch.setattr(sf, "search", lambda cfg, q, **kw: down)

        job_id = client.post("/api/v1/scrape/search", json={"query": "powerbank"}).json()["job_id"]
        final = _settle(client, job_id)
        assert final["status"] == "failed"
        assert "reached" in final["error"].lower()

    def test_a_one_character_query_is_refused(self, client) -> None:
        assert client.post("/api/v1/scrape/search", json={"query": "x"}).status_code == 422


class TestProductScrape:
    SEL = {"selections": [{"site_id": "novacart", "product_id": "p1"}], "query": "powerbank"}

    def test_an_unknown_storefront_is_refused_before_any_work(self, client) -> None:
        response = client.post(
            "/api/v1/scrape/product",
            json={**self.SEL, "selections": [{"site_id": "nope", "product_id": "p1"}]},
        )
        assert response.status_code == 422
        assert "nope" in response.json()["detail"]

    def test_an_empty_selection_is_refused(self, client) -> None:
        assert client.post("/api/v1/scrape/product", json={"selections": []}).status_code == 422

    def test_a_product_scrape_registers_a_corpus_ready_to_analyse(self, client, monkeypatch) -> None:
        import src.scraping.ingest as ingest

        class Entry:
            id = "upload_powerbank_abc123"

        report = ingest.ProductScrapeReport(query="powerbank", reviews_found=1011)
        report.products = [
            {"site_id": "novacart", "site_name": "NovaCart", "product_id": "p1",
             "name": "Ampera 20K PowerBank", "reviews": 411, "error": None},
            {"site_id": "circuitloop", "site_name": "Circuitloop", "product_id": "P0002",
             "name": "Corevolt PowerBank 20K", "reviews": 600, "error": None},
        ]
        monkeypatch.setattr(ingest, "product_to_dataset", lambda cfg, sel, **kw: (Entry(), report))

        started = client.post("/api/v1/scrape/product", json=self.SEL)
        assert started.status_code == 202
        final = _settle(client, started.json()["job_id"])
        assert final["status"] == "done"
        assert final["kind"] == "product"
        assert final["dataset_id"] == Entry.id
        assert final["report"]["reviews_found"] == 1011
        assert "2 storefront" in final["message"]

    def test_a_product_with_no_reviews_fails_with_a_reason(self, client, monkeypatch) -> None:
        import src.scraping.ingest as ingest

        def empty(cfg, selections, **kw):
            raise ValueError("no reviews found for 'powerbank'.")

        monkeypatch.setattr(ingest, "product_to_dataset", empty)
        job_id = client.post("/api/v1/scrape/product", json=self.SEL).json()["job_id"]
        final = _settle(client, job_id)
        assert final["status"] == "failed"
        assert "no reviews found" in final["error"]
        assert final["dataset_id"] is None


class TestTheWorkersCallTheRealSignatures:
    """As above: the stubs accept anything, so the real signatures are checked."""

    def test_the_product_worker_matches_product_to_dataset(self) -> None:
        import inspect

        from src.scraping.ingest import product_to_dataset

        inspect.signature(product_to_dataset).bind(
            object(),
            [{"site_id": "s", "product_id": "p"}],
            query="q",
            display_name="",
            max_reviews=100,
            on_progress=lambda label, n: None,
        )

    def test_the_search_worker_matches_the_search_signature(self) -> None:
        import inspect

        from src.scraping.storefronts import search

        inspect.signature(search).bind(
            object(), "powerbank", refresh=False, on_site=lambda name: None,
        )

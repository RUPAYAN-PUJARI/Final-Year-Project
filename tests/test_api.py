"""API tests (BUILD_SPEC §7.7, §9).

The store is built from a small scored corpus written into a tmp directory, so
these run in seconds and never read the real `data/` tree or the project's
SQLite file. Endpoints that need a trained model are covered by their own
module's tests; here we check the contract, the pagination, the error paths and
the pseudonymisation guarantee.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import artifacts
from src.api.deps import get_store
from src.api.main import app
from src.api.store import AnalysisStore
from src.pipeline import SCORED_COLUMNS

PREFIX = "/api/v1"


@pytest.fixture
def scored_corpus(split_corpus: pd.DataFrame) -> pd.DataFrame:
    """Fixture corpus with plausible s and w attached.

    Manipulated rows get low weights and strongly positive sentiment, so the
    aggregation actually has something to find and Δ is non-trivial.
    """
    rng = np.random.default_rng(11)
    df = split_corpus.copy()
    manipulated = (df["label_weak"] == 1).to_numpy()

    df["w"] = np.where(
        manipulated,
        rng.uniform(0.02, 0.35, len(df)),
        rng.uniform(0.55, 0.99, len(df)),
    )
    df["s"] = np.where(
        manipulated,
        rng.uniform(0.75, 1.0, len(df)),
        np.clip((df["rating"].to_numpy() - 3.0) / 2.0 + rng.normal(0, 0.15, len(df)), -1, 1),
    )
    df["p_manipulated"] = 1.0 - df["w"]
    df["p_tabular"] = df["p_manipulated"]
    df["p_text"] = df["p_manipulated"]
    return df[SCORED_COLUMNS]


@pytest.fixture
def client(tmp_cfg, tmp_path, scored_corpus) -> TestClient:
    tmp_cfg.api.db_url = f"sqlite:///{(tmp_path / 'api.db').as_posix()}"
    path = artifacts.scored(tmp_cfg, "full")
    path.parent.mkdir(parents=True, exist_ok=True)
    scored_corpus.to_parquet(path, index=False)

    store = AnalysisStore(tmp_cfg)
    store.load()
    assert store.ready, store.load_error

    app.dependency_overrides[get_store] = lambda: store
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture
def product_id(client: TestClient) -> str:
    response = client.get(f"{PREFIX}/products", params={"page_size": 1, "sort": "review_count"})
    return response.json()["items"][0]["product_id"]


# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------


class TestSystem:
    def test_health_reports_a_loaded_corpus(self, client: TestClient) -> None:
        body = client.get(f"{PREFIX}/health").json()
        assert body["status"] == "ok"
        assert body["corpus_loaded"] is True
        assert body["reviews"] == 200

    def test_overview(self, client: TestClient) -> None:
        body = client.get(f"{PREFIX}/overview").json()
        assert body["reviews"] == 200
        assert body["products"] > 0
        assert 0.0 <= body["low_credibility_share"] <= 1.0

    def test_root_and_docs_are_reachable(self, client: TestClient) -> None:
        assert client.get("/").status_code == 200
        assert client.get("/openapi.json").status_code == 200


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------


class TestProducts:
    def test_listing_is_paginated(self, client: TestClient) -> None:
        body = client.get(f"{PREFIX}/products", params={"page_size": 2}).json()
        assert len(body["items"]) <= 2
        assert body["page"] == 1
        assert body["total"] >= len(body["items"])

    def test_listing_carries_review_counts(self, client: TestClient) -> None:
        items = client.get(f"{PREFIX}/products").json()["items"]
        assert all(item["review_count"] > 0 for item in items)
        assert sum(item["review_count"] for item in items) == 200

    def test_sorting_by_manipulation_index(self, client: TestClient) -> None:
        items = client.get(
            f"{PREFIX}/products", params={"sort": "manipulation_index", "descending": True}
        ).json()["items"]
        deltas = [i["manipulation_index"] for i in items if i["manipulation_index"] is not None]
        assert deltas == sorted(deltas, reverse=True)

    def test_search_filters(self, client: TestClient) -> None:
        first = client.get(f"{PREFIX}/products").json()["items"][0]["product_id"]
        body = client.get(f"{PREFIX}/products", params={"search": first}).json()
        assert all(first.lower() in i["product_id"].lower() for i in body["items"])


# ---------------------------------------------------------------------------
# The main endpoint
# ---------------------------------------------------------------------------


class TestReport:
    def test_report_returns_valid_json(self, client: TestClient, product_id: str) -> None:
        response = client.get(f"{PREFIX}/products/{product_id}/report")
        assert response.status_code == 200
        body = response.json()

        assert body["product_id"] == product_id
        assert body["review_count"] > 0
        for key in ("naive", "trust_weighted", "manipulation_index", "manipulation_exposure"):
            assert key in body["sentiment"]
        assert len(body["sentiment"]["ci_95"]) == 2
        assert body["sentiment"]["confidence"] in {"high", "medium", "low", "none"}
        assert body["computed_at"]

    def test_delta_equals_naive_minus_trust(self, client: TestClient, product_id: str) -> None:
        s = client.get(f"{PREFIX}/products/{product_id}/report").json()["sentiment"]
        assert s["manipulation_index"] == pytest.approx(s["naive"] - s["trust_weighted"], abs=1e-9)

    def test_confidence_interval_brackets_delta(self, client: TestClient, product_id: str) -> None:
        s = client.get(f"{PREFIX}/products/{product_id}/report").json()["sentiment"]
        lo, hi = s["ci_95"]
        assert lo <= s["manipulation_index"] <= hi

    def test_weights_are_in_the_unit_interval(self, client: TestClient, product_id: str) -> None:
        body = client.get(f"{PREFIX}/products/{product_id}/report").json()
        assert body["weights"]
        assert all(0.0 <= w <= 1.0 for w in body["weights"])
        assert sum(b["count"] for b in body["weight_histogram"]) == body["review_count"]

    def test_report_is_cached_then_refreshable(self, client: TestClient, product_id: str) -> None:
        first = client.get(f"{PREFIX}/products/{product_id}/report").json()
        cached = client.get(f"{PREFIX}/products/{product_id}/report").json()
        assert cached["computed_at"] == first["computed_at"]

        refreshed = client.get(
            f"{PREFIX}/products/{product_id}/report", params={"refresh": True}
        ).json()
        assert refreshed["review_count"] == first["review_count"]

    def test_unknown_product_is_404(self, client: TestClient) -> None:
        response = client.get(f"{PREFIX}/products/NOT_A_PRODUCT/report")
        assert response.status_code == 404
        assert "NOT_A_PRODUCT" in response.json()["detail"]


# ---------------------------------------------------------------------------
# Reviews, network, timeline
# ---------------------------------------------------------------------------


class TestReviews:
    def test_listing_is_paginated_and_scored(self, client: TestClient, product_id: str) -> None:
        body = client.get(f"{PREFIX}/products/{product_id}/reviews", params={"page_size": 5}).json()
        assert len(body["items"]) <= 5
        for item in body["items"]:
            assert 0.0 <= item["w"] <= 1.0
            assert -1.0 <= item["s"] <= 1.0
            assert item["band"] in {"credible", "uncertain", "doubtful", "low"}

    def test_reviewer_ids_are_pseudonymised(self, client: TestClient, product_id: str, scored_corpus) -> None:
        """Guardrail §12.6 — no real reviewer identifier may leave the API."""
        body = client.get(f"{PREFIX}/products/{product_id}/reviews", params={"page_size": 50}).json()
        real_ids = set(scored_corpus["reviewer_id"].astype(str))
        for item in body["items"]:
            assert item["reviewer_ref"].startswith("acct-")
            assert item["reviewer_ref"] not in real_ids

    def test_max_weight_filter(self, client: TestClient, product_id: str) -> None:
        body = client.get(
            f"{PREFIX}/products/{product_id}/reviews", params={"max_weight": 0.4, "page_size": 100}
        ).json()
        assert all(item["w"] <= 0.4 for item in body["items"])

    def test_sorting_by_weight(self, client: TestClient, product_id: str) -> None:
        body = client.get(
            f"{PREFIX}/products/{product_id}/reviews",
            params={"sort": "w", "descending": False, "page_size": 100},
        ).json()
        weights = [item["w"] for item in body["items"]]
        assert weights == sorted(weights)

    def test_unknown_product_is_404(self, client: TestClient) -> None:
        assert client.get(f"{PREFIX}/products/NOPE/reviews").status_code == 404


class TestNetwork:
    def test_returns_nodes_and_edges(self, client: TestClient, product_id: str) -> None:
        body = client.get(f"{PREFIX}/products/{product_id}/network").json()
        assert body["product_id"] == product_id
        assert body["nodes"]

        node_ids = {n["id"] for n in body["nodes"]}
        for edge in body["edges"]:
            assert edge["source"] in node_ids
            assert edge["target"] in node_ids

    def test_focus_product_is_marked(self, client: TestClient, product_id: str) -> None:
        body = client.get(f"{PREFIX}/products/{product_id}/network").json()
        focused = [n for n in body["nodes"] if n["focus"]]
        assert len(focused) == 1
        assert focused[0]["id"] == f"p:{product_id}"

    def test_reviewer_labels_are_pseudonymised(self, client: TestClient, product_id: str) -> None:
        body = client.get(f"{PREFIX}/products/{product_id}/network").json()
        for node in body["nodes"]:
            if node["kind"] == "reviewer":
                assert node["label"].startswith("acct-")


class TestTimeline:
    def test_returns_a_daily_series(self, client: TestClient, product_id: str) -> None:
        body = client.get(f"{PREFIX}/products/{product_id}/timeline").json()
        assert body["points"]
        assert sum(p["review_count"] for p in body["points"]) > 0
        for point in body["points"]:
            assert point["date"]
            assert isinstance(point["in_burst"], bool)

    def test_burst_windows_are_consistent_with_points(self, client: TestClient, product_id: str) -> None:
        body = client.get(f"{PREFIX}/products/{product_id}/timeline").json()
        burst_dates = {b["start"] for b in body["burst_windows"]}
        flagged = {p["date"] for p in body["points"] if p["in_burst"]}
        assert burst_dates == flagged


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


class TestIngest:
    def test_rejects_a_non_csv(self, client: TestClient) -> None:
        response = client.post(
            f"{PREFIX}/ingest", files={"file": ("notes.txt", b"hello", "text/plain")}
        )
        assert response.status_code == 415

    def test_unknown_job_is_404(self, client: TestClient) -> None:
        assert client.get(f"{PREFIX}/ingest/deadbeef").status_code == 404


# ---------------------------------------------------------------------------
# Degraded mode
# ---------------------------------------------------------------------------


def test_endpoints_report_503_without_a_corpus(tmp_cfg, tmp_path) -> None:
    """A missing corpus must say what to run, not return an empty 200."""
    tmp_cfg.api.db_url = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    store = AnalysisStore(tmp_cfg)
    store.load()
    assert not store.ready

    app.dependency_overrides[get_store] = lambda: store
    try:
        with TestClient(app) as client:
            health = client.get(f"{PREFIX}/health").json()
            assert health["status"] == "degraded"
            assert "pipeline" in (health["message"] or "")

            response = client.get(f"{PREFIX}/products")
            assert response.status_code == 503
            assert "pipeline" in response.json()["detail"]
    finally:
        app.dependency_overrides.clear()

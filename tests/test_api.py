"""API and run orchestration (SPEC_v3 §4, §6.4).

The instrument is stubbed. What is under test here is the machinery around it:
stages and persistence, the licence guard on the way in, the shapes the
dashboard reads, comparability enforcement, export provenance, and the promise
that a run survives a server restart. The instrument's own behaviour is tested
in `test_instrument.py`, and the models' in the feature and aggregation suites.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import artifacts
from src.features.assemble import runtime_tokens
from src.features.plan import plan_features
from src.runs.executor import RunManager, execute
from src.runs.store import RunStore


class StubInstrument:
    """Scores deterministically from the text, with no models involved."""

    id = "inst-test-0001"

    def __init__(self, cfg, fields=None, excluded=frozenset()):
        self.cfg = cfg
        self._fields = fields
        self._excluded = excluded
        self.meta = {
            "id": self.id,
            "trained_at": "2026-09-20T00:00:00+00:00",
            "reference": {
                "display_name": "Stub reference",
                "dataset_id": "stub_reference",
                "sample_size": 1000,
                "licence": "CC0-1.0",
            },
        }

    def exclusions(self, dataset_id: str) -> frozenset[str]:
        return self._excluded

    def plan(self, fields, families=None):
        return plan_features(
            self._fields if self._fields is not None else fields,
            runtime=runtime_tokens(self.cfg) - {"perplexity_model"},
            families_enabled=families or ("linguistic", "behavioural", "temporal", "relational"),
        )

    def plan_metrics(self, plan) -> dict:
        return {"roc_auc": 0.9, "pr_auc": 0.8, "f1": 0.7, "ece": 0.02, "n_test": 500}

    def score(self, frame, plan, *, embedding_cache=None, progress=None):
        frame = frame.reset_index(drop=True)
        if progress:
            progress(0.5, "embedding review text")
            progress(1.0, "credibility model")
        # Deterministic pseudo-scores: long reviews are trusted, short ones are not.
        lengths = frame["body"].str.len().to_numpy(dtype="float64")
        # Bounded away from both ends, like a calibrated bundle: no finite
        # sample supports a weight of exactly 0 or exactly 1.
        w = np.clip(lengths / max(lengths.max(), 1.0), 0.02, 0.98)
        scored = frame.assign(
            s=(frame["rating"].to_numpy() - 3.0) / 2.0,
            p_tabular=1 - w,
            p_text=1 - w,
            p_manipulated=1 - w,
            w=w,
        )
        features = pd.DataFrame(
            {name: np.linspace(0, 1, len(frame)) for name in plan.active},
            index=pd.Index(frame["review_id"].to_numpy(), name="review_id"),
        )
        return scored, features, {"imputation": [], "timings": [{"family": "linguistic", "seconds": 0.1}]}


UPLOAD_CSV = """review_id,product_id,user_id,stars,review_text,date
r1,p1,u1,5,This blender is quiet and the jug seals properly every time,2024-01-02 10:15:00
r2,p1,u2,1,Broke on day two,2024-01-05 18:40:00
r3,p1,u3,4,Solid value for the price and it was easy to set up at home,2024-01-06 09:00:00
r4,p2,u1,2,Instructions were missing and the support line never replied to me,2024-02-12 21:30:00
r5,p2,u4,5,Excellent little machine that has survived a year of daily use,2024-02-14 08:20:00
r6,p2,u5,3,It is fine but the lid rattles when the motor is at full speed,2024-02-15 11:05:00
"""


@pytest.fixture
def dataset(tmp_cfg, tmp_path):
    """An uploaded corpus, so the tests never touch a download."""
    from src.datasets.adapters import user_upload

    source = tmp_path / "corpus.csv"
    source.write_text(UPLOAD_CSV, encoding="utf-8")
    return user_upload.register(
        tmp_cfg, source, display_name="Test corpus", licence="CC0-1.0",
        licence_source="the test suite", citation="Test corpus, 2026.",
    )


@pytest.fixture
def store(tmp_cfg) -> RunStore:
    return RunStore.for_config(tmp_cfg)


@pytest.fixture
def client(tmp_cfg, monkeypatch):
    """The app, wired to tmp paths and the stub instrument.

    Dependencies declared with `Depends` are replaced through
    `app.dependency_overrides`, which keys on the original function object.
    Helpers the route bodies call directly are patched where they are looked
    up, which is the route module's own namespace.
    """
    from src.api import deps
    from src.api.main import app

    for cached in (deps.get_settings, deps.get_store, deps.get_manager):
        cached.cache_clear()

    manager = RunManager(tmp_cfg, RunStore.for_config(tmp_cfg))
    manager.instrument = lambda: StubInstrument(tmp_cfg)  # type: ignore[method-assign]
    for module in ("datasets", "runs", "system"):
        monkeypatch.setattr(f"src.api.routes.{module}.get_manager", lambda: manager, raising=False)
        monkeypatch.setattr(f"src.api.routes.{module}.get_store", lambda: manager.store, raising=False)
    monkeypatch.setattr("src.api.main.get_manager", lambda: manager)

    app.dependency_overrides[deps.get_settings] = lambda: tmp_cfg
    app.dependency_overrides[deps.get_store] = lambda: manager.store
    app.dependency_overrides[deps.get_instrument] = lambda: manager.instrument()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    manager.shutdown()


def wait_for(client: TestClient, run_id: str, timeout: float = 30.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        payload = client.get(f"/api/v1/runs/{run_id}").json()
        if payload["status"] in ("done", "failed"):
            return payload
        time.sleep(0.05)
    raise AssertionError(f"run {run_id} did not finish within {timeout}s")


# ---------------------------------------------------------------------------
# Catalogue and guards
# ---------------------------------------------------------------------------


class TestCatalogue:
    def test_health_reports_the_instrument(self, client) -> None:
        payload = client.get("/api/v1/health").json()
        assert payload["status"] == "ok"
        assert payload["instrument"]["built"] is True

    def test_catalogue_shows_families_and_withholds_unlicensed_corpora(self, client, dataset) -> None:
        payload = client.get("/api/v1/datasets").json()
        ids = [d["id"] for d in payload["datasets"]]
        assert dataset.id in ids
        withheld = {w["id"] for w in payload["withheld"]}
        assert "amazon_reviews_2023" in withheld, "an unverified licence must withhold the corpus"
        card = next(d for d in payload["datasets"] if d["id"] == dataset.id)
        assert {f["family"] for f in card["families"]} == {"linguistic", "behavioural", "temporal", "relational"}
        assert card["tier"]["level"] in ("high", "moderate", "low")

    def test_a_withheld_corpus_cannot_be_analysed(self, client) -> None:
        response = client.post(
            "/api/v1/runs", json={"dataset_id": "amazon_reviews_2023", "slice_id": "All_Beauty", "sample_size": "all"}
        )
        assert response.status_code == 403
        assert "licence" in response.json()["detail"].lower()

    def test_unknown_dataset_is_a_404(self, client) -> None:
        response = client.post("/api/v1/runs", json={"dataset_id": "nope", "slice_id": "all", "sample_size": "all"})
        assert response.status_code == 404

    def test_unknown_family_is_rejected(self, client, dataset) -> None:
        response = client.post(
            "/api/v1/runs",
            json={"dataset_id": dataset.id, "slice_id": "all", "sample_size": "all", "families": ["astrology"]},
        )
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# A run, end to end
# ---------------------------------------------------------------------------


class TestRunLifecycle:
    def start(self, client, dataset, **body) -> str:
        response = client.post(
            "/api/v1/runs",
            json={"dataset_id": dataset.id, "slice_id": "all", "sample_size": "all", **body},
        )
        assert response.status_code == 202
        return response.json()["run_id"]

    def test_run_completes_and_reports(self, client, dataset) -> None:
        run_id = self.start(client, dataset)
        assert wait_for(client, run_id)["status"] == "done"

        report = client.get(f"/api/v1/runs/{run_id}/report").json()
        assert report["verdict"]["n"] == 6
        assert report["dataset"]["licence"] == "CC0-1.0"
        assert len(report["strip"]) == 6
        assert report["plan"]["tier"]["level"] in ("high", "moderate", "low")
        assert report["instrument"]["id"] == StubInstrument.id
        assert pytest.approx(report["drivers"]["delta"], abs=1e-9) == report["verdict"]["manipulation_index"]
        # The domain-shift check travels with every report: a corpus the
        # sentiment model cannot read produces low weights that mean something
        # other than manipulation, and that has to reach the interface.
        assert set(report["domain"]) == {"rating_gap", "reference_gap", "ratio", "warning"}

    def test_no_review_is_scored_with_absolute_certainty(self, client, dataset) -> None:
        """A weight of exactly 0 or 1 claims more than any sample can support."""
        run_id = self.start(client, dataset)
        assert wait_for(client, run_id)["status"] == "done"
        rows = client.get(f"/api/v1/runs/{run_id}/reviews?size=200").json()["items"]
        assert rows
        for row in rows:
            assert row["w"] is None or 0.0 < row["w"] < 1.0, f"{row['review_id']} reported w={row['w']}"

    def test_stages_are_recorded(self, client, dataset, store) -> None:
        run_id = self.start(client, dataset)
        wait_for(client, run_id)
        record = store.get(run_id)
        assert record.stage == "done"
        assert record.progress == 1.0
        assert record.summary["plan_id"].startswith("fs-")

    def test_results_are_refused_until_the_run_finishes(self, client, dataset, store) -> None:
        record = store.create(dataset_id=dataset.id, slice_id="all", sample_size=None, seed=1)
        response = client.get(f"/api/v1/runs/{record.run_id}/report")
        assert response.status_code == 409

    def test_reviews_are_paginated_sorted_and_pseudonymised(self, client, dataset) -> None:
        run_id = self.start(client, dataset)
        wait_for(client, run_id)
        page = client.get(f"/api/v1/runs/{run_id}/reviews?size=3&sort=w&order=asc").json()
        assert page["total"] == 6 and page["pages"] == 2 and len(page["items"]) == 3
        weights = [item["w"] for item in page["items"]]
        assert weights == sorted(weights)
        assert all(item["reviewer_ref"].startswith("acct-") for item in page["items"])
        assert all("u1" not in str(item["reviewer_ref"]) for item in page["items"])

    def test_a_failed_run_keeps_its_reason(self, client, dataset, tmp_cfg) -> None:
        """A missing source is reported with what to do about it, not swallowed."""
        import shutil

        from src.datasets.cache import slice_path

        Path(dataset.options["file"]).unlink()
        shutil.rmtree(slice_path(tmp_cfg, dataset.id, "all").parent, ignore_errors=True)

        record = wait_for(client, self.start(client, dataset))
        assert record["status"] == "failed"
        assert "upload it again" in (record["error"] or "").lower()


class TestExports:
    def test_csv_carries_licence_citation_and_seed(self, client, dataset) -> None:
        run_id = client.post(
            "/api/v1/runs", json={"dataset_id": dataset.id, "slice_id": "all", "sample_size": "all"}
        ).json()["run_id"]
        wait_for(client, run_id)
        body = client.get(f"/api/v1/runs/{run_id}/export.csv").text
        assert "# Licence: CC0-1.0" in body
        assert "Test corpus, 2026." in body
        assert "seed" in body
        assert "reviewer_ref" in body and "u1" not in body

    def test_pdf_is_a_pdf(self, client, dataset) -> None:
        run_id = client.post(
            "/api/v1/runs", json={"dataset_id": dataset.id, "slice_id": "all", "sample_size": "all"}
        ).json()["run_id"]
        wait_for(client, run_id)
        response = client.get(f"/api/v1/runs/{run_id}/export.pdf")
        assert response.status_code == 200
        assert response.content[:4] == b"%PDF"


# ---------------------------------------------------------------------------
# Comparability (§6.4) — the warning must actually fire
# ---------------------------------------------------------------------------


class TestComparison:
    def run_with(self, tmp_cfg, store, dataset, instrument) -> str:
        record = store.create(dataset_id=dataset.id, slice_id="all", sample_size=None, seed=tmp_cfg.seed)
        execute(tmp_cfg, store, record.run_id, instrument=instrument)
        return record.run_id

    def test_same_evidence_compares_cleanly(self, client, tmp_cfg, store, dataset) -> None:
        a = self.run_with(tmp_cfg, store, dataset, StubInstrument(tmp_cfg))
        b = self.run_with(tmp_cfg, store, dataset, StubInstrument(tmp_cfg))
        payload = client.post("/api/v1/compare", json={"run_ids": [a, b]}).json()
        assert payload["comparable"] is True
        assert payload["warnings"] == []

    def test_different_families_raise_the_warning(self, client, tmp_cfg, store, dataset) -> None:
        """The V6 gate: a mismatched-family comparison must be refused, loudly."""
        full = self.run_with(tmp_cfg, store, dataset, StubInstrument(tmp_cfg))
        text_only = StubInstrument(tmp_cfg, fields=frozenset())  # no reviewer ids, no timestamps
        reduced = self.run_with(tmp_cfg, store, dataset, text_only)
        payload = client.post("/api/v1/compare", json={"run_ids": [full, reduced]}).json()

        assert payload["comparable"] is False
        assert payload["warnings"], "a mismatched comparison must carry a warning"
        assert "Different evidence" in payload["warnings"][0]
        assert [r["comparable"] for r in payload["runs"]] == [True, False]

    def test_a_different_instrument_is_not_comparable(self, client, tmp_cfg, store, dataset) -> None:
        a = self.run_with(tmp_cfg, store, dataset, StubInstrument(tmp_cfg))
        other = StubInstrument(tmp_cfg)
        other.id = "inst-test-0002"
        other.meta["id"] = other.id
        b = self.run_with(tmp_cfg, store, dataset, other)
        payload = client.post("/api/v1/compare", json={"run_ids": [a, b]}).json()
        assert payload["comparable"] is False
        assert "instrument" in payload["warnings"][0].lower()

    def test_one_run_cannot_be_compared_with_itself_alone(self, client, tmp_cfg, store, dataset) -> None:
        a = self.run_with(tmp_cfg, store, dataset, StubInstrument(tmp_cfg))
        assert client.post("/api/v1/compare", json={"run_ids": [a]}).status_code == 422


# ---------------------------------------------------------------------------
# Progress reporting (§4): the stage bar has to actually move
# ---------------------------------------------------------------------------


class TestProgressReporting:
    """A frozen bar reads as a hang, which is what SPEC_v3 §4 forbids."""

    def test_a_new_sub_step_is_written_even_inside_the_rate_limit(self, tmp_cfg, store, dataset) -> None:
        """Rate-limit fraction updates, never step transitions.

        With every cache warm, embedding, surprisal and the first feature
        family all start inside one second. When the limit applied to them the
        run sat on a stale message at 8% for the whole of extraction, and a
        user reasonably read that as a hang.
        """
        from src.runs.executor import Reporter

        record = store.create(dataset_id=dataset.id, slice_id="all", sample_size=None, seed=1)
        reporter = Reporter(store, record.run_id)
        reporter.stage("extracting", "Reading the reviews")

        # Three distinct steps in immediate succession, well inside one second.
        reporter(0.0, "embedding review text")
        reporter(0.0, "linguistic features")
        reporter(1.0, "relational features")

        latest = store.get(record.run_id)
        assert latest.message == "Relational features"
        assert latest.progress > 0.08, "the bar never left the start of extraction"

    def test_repeated_fractions_of_one_step_are_rate_limited(self, tmp_cfg, store, dataset) -> None:
        """The limit still has to do its job on fine-grained updates."""
        from src.runs.executor import Reporter

        record = store.create(dataset_id=dataset.id, slice_id="all", sample_size=None, seed=1)
        reporter = Reporter(store, record.run_id)
        reporter.stage("extracting", "Reading the reviews")

        writes = []
        original = store.update
        store.update = lambda run_id, **kw: (writes.append(kw), original(run_id, **kw))[1]
        try:
            for i in range(50):
                reporter(i / 50, "scoring token surprisal")
        finally:
            store.update = original
        assert len(writes) == 1, f"one message, one write inside the window, got {len(writes)}"


# ---------------------------------------------------------------------------
# Persistence (§7, V4): a run survives a restart
# ---------------------------------------------------------------------------


class TestPersistence:
    def test_finished_runs_outlive_the_process(self, tmp_cfg, store, dataset) -> None:
        record = store.create(dataset_id=dataset.id, slice_id="all", sample_size=None, seed=1)
        execute(tmp_cfg, store, record.run_id, instrument=StubInstrument(tmp_cfg))

        fresh = RunStore.for_config(tmp_cfg)  # a new process would do exactly this
        again = fresh.get(record.run_id)
        assert again.status == "done"
        assert again.summary["delta"] is not None
        assert (artifacts.run_dir(tmp_cfg, record.run_id) / "report.json").exists()

    def test_an_interrupted_run_is_resumed_at_startup(self, tmp_cfg, store, dataset, monkeypatch) -> None:
        """The V4 gate: a run left mid-flight by a stopped server finishes after restart."""
        record = store.create(dataset_id=dataset.id, slice_id="all", sample_size=None, seed=1)
        store.update(record.run_id, status="running", stage="extracting", progress=0.4)

        manager = RunManager(tmp_cfg, RunStore.for_config(tmp_cfg))
        monkeypatch.setattr(manager, "instrument", lambda: StubInstrument(tmp_cfg))
        assert manager.resume() == [record.run_id]

        deadline = time.time() + 30
        while time.time() < deadline and store.get(record.run_id).status not in ("done", "failed"):
            time.sleep(0.05)
        manager.shutdown()
        assert store.get(record.run_id).status == "done"


class TestCancelOverHttp:
    """The dashboard's view of stopping a run."""

    @pytest.fixture
    def slow(self, monkeypatch):
        from src import cancellation
        from src.runs import executor

        started = {}

        def slow_execute(cfg, store, run_id, instrument=None):
            store.start(run_id)
            started[run_id] = True
            for _ in range(3000):
                cancellation.check()
                time.sleep(0.01)
            store.finish(run_id, {})

        monkeypatch.setattr(executor, "execute", slow_execute)
        return started

    def start(self, client, dataset) -> str:
        response = client.post("/api/v1/runs", json={"dataset_id": dataset.id, "slice_id": "all", "sample_size": "all"})
        assert response.status_code == 202
        return response.json()["run_id"]

    def settle(self, client, run_id, status, timeout=5.0) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            body = client.get(f"/api/v1/runs/{run_id}").json()
            if body["status"] == status:
                return body
            time.sleep(0.05)
        raise AssertionError(f"{run_id} never reached {status}: {body}")

    def test_a_running_analysis_can_be_cancelled(self, client, dataset, slow) -> None:
        run_id = self.start(client, dataset)
        self.settle(client, run_id, "running")
        assert client.post(f"/api/v1/runs/{run_id}/cancel").status_code == 200
        assert self.settle(client, run_id, "cancelled")["message"].lower().startswith("cancelled")

    def test_a_waiting_run_reports_what_it_waits_for(self, client, dataset, slow) -> None:
        first = self.start(client, dataset)
        self.settle(client, first, "running")
        second = self.start(client, dataset)
        body = client.get(f"/api/v1/runs/{second}").json()
        assert body["status"] == "queued"
        assert body["queue"] == {"ahead": 1, "running": first}
        client.post(f"/api/v1/runs/{first}/cancel")

    def test_cancelling_a_finished_run_is_refused(self, client, dataset, store) -> None:
        record = store.create(dataset_id=dataset.id, slice_id="all", sample_size=None, seed=1)
        store.finish(record.run_id, {})
        response = client.post(f"/api/v1/runs/{record.run_id}/cancel")
        assert response.status_code == 409

    def test_an_unknown_run_is_a_404(self, client) -> None:
        assert client.post("/api/v1/runs/run-nope/cancel").status_code == 404

    def test_health_survives_a_cancelled_run(self, client, dataset, store) -> None:
        """It counted only the four original statuses and would have crashed
        on the fifth, taking the dashboard header with it."""
        record = store.create(dataset_id=dataset.id, slice_id="all", sample_size=None, seed=1)
        store.cancel(record.run_id)
        body = client.get("/api/v1/health").json()
        assert body["runs"]["cancelled"] >= 1

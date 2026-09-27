"""Stopping, cancelling and resuming a long analysis.

Found analysing 50,000 Amazon Fine Food reviews, which takes over an hour on a
CPU. The progress bar sat at 8% for half an hour because embedding reported
nothing until it finished and surprisal scoring reported every 20,000 texts.
Stopping the server stopped the web server but not the analysis: the worker
thread had no way to be told to stop, so the process lived on, invisible, until
the work finished. The restarted server resumed the run from scratch, because
embedding saved nothing until it was done, and a second request queued behind
it at 0% with nothing saying why. There was no way to cancel either.

Every long loop now checks in with `src.cancellation`, so a run can be
cancelled, and a shutdown interrupts it within seconds and leaves it to resume
from the work it saved.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd
import pytest

from src import cancellation
from src.runs import executor
from src.runs.executor import Reporter, RunManager
from src.runs.store import RunStore


# ---------------------------------------------------------------------------
# The cancellation token
# ---------------------------------------------------------------------------


class TestToken:
    def test_check_is_free_outside_a_run(self) -> None:
        """The CLI and the experiments have no token and must never be stopped."""
        cancellation.check()

    def test_a_cancelled_token_stops_the_next_check(self) -> None:
        token = cancellation.Token()
        with cancellation.bound(token):
            cancellation.check()
            token.cancel("user")
            with pytest.raises(cancellation.Cancelled) as caught:
                cancellation.check()
        assert caught.value.reason == "user"

    def test_the_token_is_unbound_afterwards(self) -> None:
        token = cancellation.Token()
        token.cancel("user")
        with pytest.raises(cancellation.Cancelled):
            with cancellation.bound(token):
                cancellation.check()
        cancellation.check()  # no longer bound: nothing raised

    def test_a_token_belongs_to_its_own_thread(self) -> None:
        """Another thread's work is not stopped by this one's token."""
        token = cancellation.Token()
        token.cancel("user")
        seen: list[BaseException | None] = []

        def elsewhere() -> None:
            try:
                cancellation.check()
                seen.append(None)
            except cancellation.Cancelled as exc:
                seen.append(exc)

        with cancellation.bound(token):
            worker = threading.Thread(target=elsewhere)
            worker.start()
            worker.join()
        assert seen == [None]


# ---------------------------------------------------------------------------
# The run manager
# ---------------------------------------------------------------------------


@pytest.fixture
def slow_manager(tmp_cfg, monkeypatch):
    """A manager whose runs take as long as the test lets them."""
    started: dict[str, threading.Event] = {}

    def slow_execute(cfg, store, run_id, instrument=None):
        store.start(run_id)
        started.setdefault(run_id, threading.Event()).set()
        for _ in range(3000):
            cancellation.check()
            time.sleep(0.01)
        store.finish(run_id, {})

    monkeypatch.setattr(executor, "execute", slow_execute)
    manager = RunManager(tmp_cfg, RunStore.for_config(tmp_cfg))
    monkeypatch.setattr(manager, "instrument", lambda: None)
    manager.started = started  # type: ignore[attr-defined]
    yield manager
    manager.shutdown(wait=10)


def new_run(manager: RunManager) -> str:
    return manager.store.create(dataset_id="d", slice_id="all", sample_size=None, seed=1).run_id


def until(condition, timeout: float = 5.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def worker_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("trustlens-run")]


class TestCancel:
    def test_a_running_analysis_stops_when_cancelled(self, slow_manager) -> None:
        run_id = new_run(slow_manager)
        slow_manager.submit(run_id)
        assert slow_manager.started.setdefault(run_id, threading.Event()).wait(5)

        slow_manager.cancel(run_id)
        assert until(lambda: slow_manager.store.get(run_id).status == "cancelled")
        assert "cancel" in slow_manager.store.get(run_id).message.lower()

    def test_a_queued_analysis_is_cancelled_without_ever_starting(self, slow_manager) -> None:
        first, second = new_run(slow_manager), new_run(slow_manager)
        slow_manager.submit(first)
        slow_manager.submit(second)
        assert slow_manager.started.setdefault(first, threading.Event()).wait(5)

        slow_manager.cancel(second)
        assert slow_manager.store.get(second).status == "cancelled"
        slow_manager.cancel(first)
        assert until(lambda: slow_manager.store.get(first).status == "cancelled")
        time.sleep(0.3)
        assert slow_manager.store.get(second).started_at is None, "a cancelled run must never start"

    def test_the_next_queued_run_starts_once_the_running_one_is_cancelled(self, slow_manager) -> None:
        first, second = new_run(slow_manager), new_run(slow_manager)
        slow_manager.submit(first)
        slow_manager.submit(second)
        assert slow_manager.started.setdefault(first, threading.Event()).wait(5)
        slow_manager.cancel(first)
        assert slow_manager.started.setdefault(second, threading.Event()).wait(5)

    def test_a_finished_run_cannot_be_cancelled(self, slow_manager) -> None:
        run_id = new_run(slow_manager)
        slow_manager.store.finish(run_id, {})
        with pytest.raises(ValueError, match="done"):
            slow_manager.cancel(run_id)


class TestShutdown:
    def test_shutdown_stops_the_analysis_and_lets_the_process_exit(self, slow_manager) -> None:
        """The failure that made the server unstoppable: the web server shut
        down, the analysis thread kept going, and the process lived on."""
        run_id = new_run(slow_manager)
        slow_manager.submit(run_id)
        assert slow_manager.started.setdefault(run_id, threading.Event()).wait(5)

        slow_manager.shutdown()
        assert until(lambda: not any(t.is_alive() for t in worker_threads())), "the worker is still running"

    def test_an_interrupted_run_waits_to_resume_rather_than_failing(self, slow_manager, tmp_cfg) -> None:
        run_id = new_run(slow_manager)
        slow_manager.submit(run_id)
        assert slow_manager.started.setdefault(run_id, threading.Event()).wait(5)
        slow_manager.shutdown()

        assert until(lambda: slow_manager.store.get(run_id).status == "queued")
        record = slow_manager.store.get(run_id)
        assert "interrupted" in record.message.lower()
        assert RunManager(tmp_cfg, RunStore.for_config(tmp_cfg)).store.unfinished()[0].run_id == run_id


class TestQueue:
    def test_a_waiting_run_says_what_it_is_waiting_for(self, slow_manager) -> None:
        first, second = new_run(slow_manager), new_run(slow_manager)
        slow_manager.submit(first)
        slow_manager.submit(second)
        assert slow_manager.started.setdefault(first, threading.Event()).wait(5)

        position = slow_manager.queue_position(second)
        assert position == {"ahead": 1, "running": first}
        assert slow_manager.queue_position(first) is None


# ---------------------------------------------------------------------------
# Progress that moves, with the time left
# ---------------------------------------------------------------------------


class RecordingStore:
    def __init__(self) -> None:
        self.messages: list[tuple[float, str]] = []

    def update(self, run_id, **fields) -> None:
        self.messages.append((fields["progress"], fields["message"]))


class TestReporter:
    def test_a_long_step_reports_the_time_left(self, monkeypatch) -> None:
        now = {"t": 0.0}
        monkeypatch.setattr(executor.time, "monotonic", lambda: now["t"])
        store = RecordingStore()
        reporter = Reporter(store, "r")  # type: ignore[arg-type]
        reporter.stage("extracting", "Reading the reviews")
        reporter(0.0, "scoring token surprisal (0 of 40,000 texts)")
        now["t"] = 60.0
        reporter(0.25, "scoring token surprisal (10,000 of 40,000 texts)")
        # A quarter done in a minute: three minutes left.
        assert "about 3 min left" in store.messages[-1][1]

    def test_the_bar_moves_through_the_step(self, monkeypatch) -> None:
        store = RecordingStore()
        reporter = Reporter(store, "r")  # type: ignore[arg-type]
        reporter.stage("extracting", "Reading the reviews")
        reporter(0.0, "embedding review text (0 of 1,000)")
        reporter(0.5, "embedding review text (500 of 1,000)")
        assert store.messages[-1][0] > store.messages[-2][0]

    def test_the_reporter_is_a_cancellation_point(self) -> None:
        token = cancellation.Token()
        token.cancel("user")
        reporter = Reporter(RecordingStore(), "r")  # type: ignore[arg-type]
        with cancellation.bound(token), pytest.raises(cancellation.Cancelled):
            reporter(0.5, "linguistic features")


# ---------------------------------------------------------------------------
# Long steps save as they go
# ---------------------------------------------------------------------------


class TestEmbeddingsSaveAsTheyGo:
    def frame(self, n: int) -> pd.DataFrame:
        return pd.DataFrame({"review_id": [f"r{i}" for i in range(n)], "title": [None] * n,
                             "body": [f"review number {i} with some words" for i in range(n)]})

    def test_progress_is_reported_per_chunk(self, tmp_cfg, tmp_path, monkeypatch) -> None:
        from src.features import embeddings as emb

        monkeypatch.setattr(emb, "CHUNK", 3)
        monkeypatch.setattr(emb, "_embed_sentence_transformers",
                            lambda cfg, texts, model: np.ones((len(texts), 4), dtype="float32"))
        calls: list[tuple[float, str]] = []
        emb.compute(tmp_cfg, self.frame(10), cache_path=tmp_path / "e.npz", backend="st-model",
                    progress=lambda f, m: calls.append((f, m)))
        assert len(calls) >= 4
        assert "of 10" in calls[-1][1]

    def test_work_done_before_a_cancel_is_kept(self, tmp_cfg, tmp_path, monkeypatch) -> None:
        """So a resumed run does not start its embeddings again from zero."""
        from src.features import embeddings as emb

        monkeypatch.setattr(emb, "CHUNK", 3)
        embedded: list[int] = []

        def fake(cfg, texts, model):
            embedded.append(len(texts))
            return np.ones((len(texts), 4), dtype="float32")

        monkeypatch.setattr(emb, "_embed_sentence_transformers", fake)
        token = cancellation.Token()

        def stop_after_two(fraction, message):
            if len(embedded) == 2:
                token.cancel("shutdown")

        cache = tmp_path / "e.npz"
        with cancellation.bound(token), pytest.raises(cancellation.Cancelled):
            emb.compute(tmp_cfg, self.frame(10), cache_path=cache, backend="st-model", progress=stop_after_two)
        assert sum(embedded) == 6

        embedded.clear()
        emb.compute(tmp_cfg, self.frame(10), cache_path=cache, backend="st-model")
        assert sum(embedded) == 4, "the six already embedded were embedded again"


    def test_a_stop_mid_chunk_is_prompt_and_keeps_what_finished(self, tmp_cfg, tmp_path, monkeypatch) -> None:
        """A stop used to wait for the rest of a 2,000-review chunk (about 22
        seconds on a CPU); now it waits for one step, and the steps already
        done in that chunk are saved rather than thrown away."""
        from src.features import embeddings as emb

        monkeypatch.setattr(emb, "CHUNK", 10)
        monkeypatch.setattr(emb, "STEP", 3)
        token = cancellation.Token()
        embedded: list[int] = []

        def fake(cfg, texts, model):
            embedded.append(len(texts))
            if len(embedded) == 2:
                token.cancel("shutdown")
            return np.ones((len(texts), 4), dtype="float32")

        monkeypatch.setattr(emb, "_embed_sentence_transformers", fake)
        cache = tmp_path / "e.npz"
        with cancellation.bound(token), pytest.raises(cancellation.Cancelled):
            emb.compute(tmp_cfg, self.frame(10), cache_path=cache, backend="st-model")
        assert embedded == [3, 3], "it should stop at the next step, not finish the chunk"

        embedded.clear()
        emb.compute(tmp_cfg, self.frame(10), cache_path=cache, backend="st-model")
        assert sum(embedded) == 4, "the six finished before the stop were not kept"


class TestSurprisalSavesAsItGoes:
    def test_progress_arrives_often_and_saved_work_survives_a_cancel(self, tmp_cfg, monkeypatch) -> None:
        from src.features import perplexity as pp

        class FakeScorer:
            def __init__(self, *args, **kwargs) -> None:
                pass

            def score(self, texts, batch_size=8):
                cancellation.check()
                return np.full(len(texts), 3.0), np.full(len(texts), 1.0)

        monkeypatch.setattr(pp, "PerplexityScorer", FakeScorer)
        monkeypatch.setattr(pp, "SAVE_EVERY", 4)
        df = pd.DataFrame({"body": [f"a distinct text number {i}" for i in range(12)]})

        token = cancellation.Token()
        calls: list[str] = []

        def cancel_on_third(fraction, message):
            calls.append(message)
            if len(calls) == 3:
                token.cancel("shutdown")

        with cancellation.bound(token), pytest.raises(cancellation.Cancelled):
            pp.build_cache(tmp_cfg, df, progress=cancel_on_third)
        assert len(pp.load_cache(tmp_cfg)) == 8, "two chunks were scored and should have been saved"


class TestTheSuiteLeavesRealRunsAlone:
    """Found running the suite with a real analysis queued: two test files
    started the app, whose startup resumed that analysis in the test process."""

    def test_the_app_resumes_from_a_temporary_store_under_test(self, tmp_path) -> None:
        from pathlib import Path

        from fastapi.testclient import TestClient

        from src.api import main

        with TestClient(main.app):
            store = main.get_manager().store
            database = Path(store.engine.url.database).resolve()
            assert database.is_relative_to(tmp_path.resolve()), f"the app opened {database}"

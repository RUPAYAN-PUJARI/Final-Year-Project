"""Running an analysis (SPEC_v3 §4).

``loading → extracting → scoring → aggregating → done``, each stage reporting
real progress to the run record, so the interface can say what is happening
instead of spinning (§6.5).

Runs execute one at a time on a single worker thread. Every stage is CPU-bound
and the models are shared, so running two at once would only make both slower.
A run that was queued or running when the server stopped is picked up again
at startup: the user asked for it, and a restart should not lose that.
Completed runs are never re-run implicitly; re-running a slice is always a new,
explicit request.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pandas as pd

from src import artifacts, cancellation
from src.config import Config
from src.datasets import cache, sampling
from src.datasets.base import DatasetUnavailable
from src.datasets.registry import registry_for
from src.instrument import Instrument
from src.logging_conf import get_logger
from src.models.fusion import LABEL_CAPTION
from src.runs import analysis
from src.runs.store import RunRecord, RunStore, STAGES

log = get_logger(__name__)

#: Where each stage sits on the overall progress bar.
STAGE_SPAN = {
    "loading": (0.00, 0.08),
    "extracting": (0.08, 0.88),
    "scoring": (0.88, 0.93),
    "aggregating": (0.93, 1.00),
}
# The spans must cover every stage the store knows about except its two
# terminals, or a stage would run with no place on the progress bar.
assert set(STAGE_SPAN) | {"queued", "done"} == set(STAGES), "STAGE_SPAN is out of step with STAGES"

#: Within extraction: embeddings, surprisal, then the families.
EXTRACT_STEPS = (("embedding", 0.00, 0.15), ("scoring token surprisal", 0.15, 0.80), ("features", 0.80, 1.00))
#: Steps long and steady enough to estimate the time left for.
TIMED_STEPS = ("embedding", "scoring token surprisal")


def _duration(seconds: float) -> str:
    if seconds < 60:
        return "under a minute"
    minutes = round(seconds / 60)
    if minutes < 90:
        return f"about {minutes} min"
    return f"about {minutes / 60:.1f} h"

SCORED_COLUMNS = [
    "review_id", "product_id", "reviewer_id", "rating", "title", "body", "timestamp",
    "verified_purchase", "helpful_votes", "product_category", "s", "p_tabular", "p_text",
    "p_manipulated", "w", "sentence_reuse",
]


class Reporter:
    """Turns sub-step progress into the stage bar, persisting at most once a second."""

    def __init__(self, store: RunStore, run_id: str) -> None:
        self.store, self.run_id = store, run_id
        self.current = "loading"
        self._last = 0.0
        self._message: str | None = None
        self._step: str | None = None
        self._step_started = 0.0

    def stage(self, name: str, message: str) -> None:
        cancellation.check()
        self.current = name
        self._write(STAGE_SPAN[name][0], message, force=True)

    def __call__(self, fraction: float, message: str) -> None:
        # Every progress report is also a place the run can be stopped.
        cancellation.check()
        if message == "credibility model":
            self.stage("scoring", "Scoring credibility")
            return
        lo, hi = STAGE_SPAN[self.current]
        step = None
        if self.current == "extracting":
            for key, a, b in EXTRACT_STEPS:
                if key in message:
                    lo, hi = lo + (hi - lo) * a, lo + (hi - lo) * b
                    step = key
                    break
        fraction = max(0.0, min(fraction, 1.0))
        text = message[:1].upper() + message[1:]
        if step in TIMED_STEPS:
            text += self._time_left(step, fraction)
        self._write(lo + (hi - lo) * fraction, text)

    def _time_left(self, step: str, fraction: float) -> str:
        """An estimate from the step's own pace, once there is enough to go on.

        Embedding and surprisal scoring dominate a large run and proceed at a
        steady rate, so elapsed / done is a fair guide. Without it a correct
        but slow run is indistinguishable from a stuck one.
        """
        now = time.monotonic()
        if step != self._step:
            self._step, self._step_started = step, now
            return ""
        elapsed = now - self._step_started
        if fraction < 0.02 or elapsed < 5:
            return ""
        return f" — {_duration(elapsed * (1 - fraction) / fraction)} left"

    def _write(self, progress: float, message: str, force: bool = False) -> None:
        now = time.monotonic()
        # The rate limit exists to stop fine-grained fraction updates hammering
        # the store. A *new* sub-step is news, so it is written immediately:
        # otherwise a burst of quick steps (everything cached) is swallowed and
        # the bar shows a stale message for the length of the slowest one.
        if force or message != self._message or now - self._last >= 1.0:
            self.store.update(self.run_id, stage=self.current, progress=round(progress, 4), message=message)
            self._last = now
            self._message = message


def execute(cfg: Config, store: RunStore, run_id: str, instrument: Instrument | None = None) -> dict:
    """Run one analysis to completion. Returns its report."""
    run = store.get(run_id)
    store.start(run_id)
    reporter = Reporter(store, run_id)
    registry = registry_for(cfg)
    entry = registry.get(run.dataset_id)
    adapter = registry.adapter(run.dataset_id)
    instrument = instrument or Instrument.load(cfg)

    reporter.stage("loading", f"Loading {entry.display_name}")
    limit = cfg.datasets.stream_pool_rows if entry.source == "huggingface" else None
    materialised = cache.materialise(cfg, adapter, run.slice_id, limit=limit)
    pool = materialised.read()
    excluded = instrument.exclusions(run.dataset_id)
    held_out = pool["product_id"].isin(excluded)
    pool = pool[~held_out]
    sample = sampling.sample(pool, run.sample_size, seed=run.seed)
    if sample.empty:
        raise ValueError("the slice has no reviews left to analyse")
    load = {
        "rows_read": materialised.meta["rows_read_from_source"],
        "rows_kept": materialised.rows,
        "pool_complete": materialised.complete,
        "drop_reasons": {k: v for k, v in materialised.meta["drop_reasons"].items() if v},
        "notes": materialised.meta["notes"],
        "excluded_for_instrument": {"reviews": int(held_out.sum()), "products": int(len(excluded))},
        "pool_rows": int(len(pool)),
        "sample_size_requested": run.sample_size,
        "sample_size": int(len(sample)),
    }

    plan = instrument.plan(entry.capabilities.fields(), families=run.families)
    reporter.stage("extracting", "Reading the reviews")
    scored, features, feature_report = instrument.score(
        sample, plan, embedding_cache=artifacts.embedding_cache(cfg, f"{run.dataset_id}__{run.slice_id}"),
        progress=reporter,
    )

    reporter.stage("aggregating", "Aggregating")
    scored = scored.assign(sentence_reuse=analysis.sentence_reuse(scored["body"]))
    report = build_report(cfg, run, entry, instrument, plan, load, scored, features, feature_report)
    directory = artifacts.run_dir(cfg, run_id)
    directory.mkdir(parents=True, exist_ok=True)
    scored[SCORED_COLUMNS].to_parquet(directory / "scored.parquet", index=False)
    features.to_parquet(directory / "features.parquet")
    (directory / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    store.finish(run_id, summarise(report))
    return report


def build_report(
    cfg: Config, run: RunRecord, entry, instrument: Instrument, plan, load: dict,
    scored: pd.DataFrame, features: pd.DataFrame, feature_report: dict,
) -> dict:
    metrics = instrument.plan_metrics(plan)
    return {
        "run": {
            "run_id": run.run_id,
            "dataset_id": run.dataset_id,
            "slice_id": run.slice_id,
            "seed": run.seed,
            "sample_size_requested": run.sample_size,
            "families_requested": run.families,
            "created_at": run.created_at.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
        "dataset": {
            "display_name": entry.display_name,
            "slice_label": entry.slice(run.slice_id).label,
            "source": entry.source,
            "licence": entry.licence,
            "licence_source": entry.licence_source,
            "citation": entry.citation,
            "homepage": entry.homepage,
            "notes": list(entry.notes),
            "capabilities": entry.capabilities.as_dict(),
        },
        "load": load,
        "plan": plan.as_dict(),
        "instrument": {
            "id": instrument.id,
            "trained_at": instrument.meta["trained_at"],
            "reference": {k: instrument.meta["reference"][k] for k in ("display_name", "dataset_id", "sample_size", "licence")},
            "plan_metrics": {k: metrics[k] for k in ("roc_auc", "pr_auc", "f1", "ece", "n_test")},
        },
        "verdict": analysis.verdict(cfg, scored),
        "strip": analysis.strip(scored["w"].to_numpy()),
        "histograms": analysis.histograms(scored),
        "domain": analysis.domain_shift(cfg, scored),
        "template": analysis.template_reuse(scored),
        "drivers": analysis.drivers(scored),
        "timeline": analysis.timeline(scored, features),
        "network": analysis.network(cfg, scored),
        "features": {
            "imputed": [r for r in feature_report["imputation"] if r["rows_imputed"]],
            "timings": feature_report["timings"],
        },
        "caption": LABEL_CAPTION,
    }


def summarise(report: dict) -> dict:
    """The headline a run list or the comparison view needs, without the heavy parts."""
    verdict, plan = report["verdict"], report["plan"]
    return {
        "dataset": report["dataset"]["display_name"],
        "slice": report["dataset"]["slice_label"],
        "licence": report["dataset"]["licence"],
        "n": verdict["n"],
        "sample_size_requested": report["load"]["sample_size_requested"],
        "pool_rows": report["load"]["pool_rows"],
        "naive": verdict["naive"],
        "trust_weighted": verdict["trust_weighted"],
        "delta": verdict["manipulation_index"],
        "delta_ci": verdict["delta_ci"],
        "exposure": verdict["manipulation_exposure"],
        "low_credibility_share": verdict["low_credibility_share"],
        "tier": plan["tier"],
        "plan_id": plan["id"],
        "active": plan["active"],
        "features_total": plan.get("total", 37),
        "families": {k: v["status"] for k, v in plan["families"].items()},
        "instrument_id": report["instrument"]["id"],
    }


class RunManager:
    """Owns the worker thread, the one loaded instrument, and the stop requests.

    One analysis runs at a time; the rest wait in submission order. Each run
    gets a cancellation token that the long loops poll, which is what makes a
    run stoppable at all: a cancel ends it, a shutdown interrupts it and leaves
    it queued to resume, and either takes effect within seconds.
    """

    def __init__(self, cfg: Config, store: RunStore) -> None:
        self.cfg, self.store = cfg, store
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trustlens-run")
        self._instrument: Instrument | None = None
        self._lock = threading.Lock()
        self._tokens: dict[str, cancellation.Token] = {}
        self._order: list[str] = []
        self._running: str | None = None
        self._closing = False

    def instrument(self) -> Instrument:
        with self._lock:
            latest = Instrument.load(self.cfg)
            if self._instrument is None or self._instrument.id != latest.id:
                self._instrument = latest
            return self._instrument

    def submit(self, run_id: str) -> None:
        with self._lock:
            self._tokens[run_id] = cancellation.Token()
            self._order.append(run_id)
        self._pool.submit(self._run, run_id)

    def _run(self, run_id: str) -> None:
        with self._lock:
            token = self._tokens.get(run_id) or cancellation.Token()
            if token.cancelled or self._closing:
                # Cancelled while it waited, or the server is going down: it
                # never starts, and a shutdown leaves it queued to resume.
                self._forget(run_id)
                return
            self._running = run_id
        try:
            with cancellation.bound(token):
                execute(self.cfg, self.store, run_id, instrument=self.instrument())
            log.info("run %s finished", run_id)
        except cancellation.Cancelled as stop:
            if stop.reason == cancellation.SHUTDOWN:
                self.store.interrupt(run_id)
                log.info("run %s interrupted by shutdown; it resumes on the next start", run_id)
            else:
                self.store.cancel(run_id, "Cancelled while running")
                log.info("run %s cancelled", run_id)
        except DatasetUnavailable as exc:
            self.store.fail(run_id, f"{exc}")
        except Exception as exc:  # the run records the failure; the worker lives on
            log.error("run %s failed: %s", run_id, traceback.format_exc())
            self.store.fail(run_id, f"{type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                self._running = None
                self._forget(run_id)

    def _forget(self, run_id: str) -> None:
        """Drop a run's bookkeeping. Call with the lock held."""
        self._tokens.pop(run_id, None)
        if run_id in self._order:
            self._order.remove(run_id)

    def cancel(self, run_id: str) -> RunRecord:
        """Stop a queued or running analysis. A finished one cannot be cancelled."""
        record = self.store.get(run_id)
        if record.status not in ("queued", "running"):
            raise ValueError(f"run {run_id} is {record.status}; only a queued or running run can be cancelled")
        with self._lock:
            token = self._tokens.get(run_id)
            running = self._running == run_id
            if token is not None:
                token.cancel(cancellation.USER)
        if running:
            # The worker acknowledges at its next checkpoint, within seconds.
            self.store.update(run_id, message="Cancelling…")
        else:
            # Waiting, or left behind by an earlier process: nothing to stop.
            self.store.cancel(run_id, "Cancelled before it started")
        return self.store.get(run_id)

    def queue_position(self, run_id: str) -> dict | None:
        """For a waiting run: how many are ahead of it, and which is running."""
        with self._lock:
            if run_id not in self._order or run_id == self._running:
                return None
            ahead = self._order.index(run_id)
            return {"ahead": ahead, "running": self._running}

    def resume(self) -> list[str]:
        """Re-queue anything a previous server process left unfinished."""
        resumed = []
        for run in self.store.unfinished():
            self.store.update(run.run_id, status="queued", stage="queued", progress=0.0,
                              message="Resumed after a server restart. Cancel it if it is no longer wanted.")
            self.submit(run.run_id)
            resumed.append(run.run_id)
        if resumed:
            log.info("resumed %d unfinished run(s): %s", len(resumed), ", ".join(resumed))
        return resumed

    def shutdown(self, wait: float = 0.0) -> bool:
        """Stop promptly, leaving unfinished work to resume on the next start.

        Cancelling queued futures is not enough on its own: the running one
        keeps going, and Python joins the pool's thread before the process
        exits, so the server that "stopped" lived on until the analysis
        finished. The running analysis is interrupted at its next checkpoint
        instead, and returns to the queue with its saved work intact.

        `wait` bounds how long to wait for the worker to acknowledge, so the run
        is recorded as interrupted before the process goes. Returns whether the
        worker is idle.
        """
        with self._lock:
            self._closing = True
            for token in self._tokens.values():
                token.cancel(cancellation.SHUTDOWN)
        self._pool.shutdown(wait=False, cancel_futures=True)
        deadline = time.monotonic() + wait
        while self._running is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        return self._running is None

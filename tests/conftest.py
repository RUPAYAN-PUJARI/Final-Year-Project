"""Shared test fixtures.

The corpus fixture is a 200-review CSV checked into ``tests/fixtures/`` so the
suite runs in seconds and never touches a real dataset. Regenerate it with::

    python -m tests.make_fixture
"""

from __future__ import annotations

import sys

from pathlib import Path

import pandas as pd
import pytest

from src.config import Config, get_config
from src.data import schema

FIXTURE_DIR = Path(__file__).parent / "fixtures"
FIXTURE_CORPUS = FIXTURE_DIR / "mini_corpus.csv"


@pytest.fixture(scope="session")
def cfg() -> Config:
    """The real project config — tests must not diverge from what ships."""
    return get_config()


@pytest.fixture(scope="session")
def raw_fixture() -> pd.DataFrame:
    if not FIXTURE_CORPUS.exists():  # pragma: no cover
        pytest.skip(f"fixture corpus missing: {FIXTURE_CORPUS}. Run `python -m tests.make_fixture`.")
    df = pd.read_csv(FIXTURE_CORPUS)
    return schema.coerce(df)


@pytest.fixture
def corpus(raw_fixture: pd.DataFrame) -> pd.DataFrame:
    """A fresh copy per test, so a test that mutates cannot poison its neighbours."""
    return raw_fixture.copy(deep=True)


@pytest.fixture
def split_corpus(corpus: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    from src.data.splits import split_frame

    return split_frame(corpus, cfg)


@pytest.fixture(scope="session")
def fixture_embeddings(raw_fixture: pd.DataFrame, cfg: Config):
    """Deterministic embeddings for the fixture, via the offline TF-IDF+SVD path.

    Using the fallback rather than sentence-transformers keeps the suite at a
    few seconds and removes any dependency on a model cache. The
    sentence-transformers path is exercised by its own `slow` test.
    """
    import numpy as np

    from src.data.splits import split_frame
    from src.features.embeddings import _embed_tfidf_svd

    df = split_frame(raw_fixture.copy(deep=True), cfg)
    texts = (
        df["title"].astype("string").fillna("") + ". " + df["body"].astype("string").fillna("")
    ).str.strip(". ").tolist()
    mask = (df["split"] == "train").to_numpy()
    matrix = _embed_tfidf_svd(cfg, texts, mask)
    return matrix, pd.Index(df["review_id"].to_numpy(), name="review_id"), np.asarray(mask)


@pytest.fixture
def fixture_plan(raw_fixture: pd.DataFrame, offline_cfg: Config):
    """Every feature the fixture corpus can support, given what it actually contains."""
    from src.datasets.base import observed_fields
    from src.features.assemble import runtime_tokens
    from src.features.plan import plan_features

    return plan_features(observed_fields(raw_fixture), runtime=runtime_tokens(offline_cfg))


@pytest.fixture
def fixture_inputs(split_corpus: pd.DataFrame, fixture_embeddings):
    """Embeddings plus a rating-derived stand-in for sentiment scores."""
    from src.features.assemble import Inputs

    matrix, ids, _ = fixture_embeddings
    sentiment = pd.DataFrame(
        {"review_id": split_corpus["review_id"], "s": (split_corpus["rating"] - 3.0) / 2.0}
    )
    return Inputs(sentiment=sentiment, embeddings=matrix, embedding_ids=ids)


@pytest.fixture
def offline_cfg(tmp_cfg: Config) -> Config:
    """Config for feature tests: tmp paths, and no distilgpt2 scoring.

    Perplexity is a 30-minute corpus-wide job writing to a shared cache; a unit
    test must neither wait for it nor race the pipeline for that file. The two
    perplexity columns are exercised directly in `test_features_linguistic.py`.
    """
    tmp_cfg.features.use_perplexity = False
    return tmp_cfg


@pytest.fixture
def tmp_cfg(tmp_path: Path, cfg: Config) -> Config:
    """Config with every path redirected into a tmp dir, so tests never write to data/."""
    clone = cfg.model_copy(deep=True)
    clone.paths.raw = tmp_path / "raw"
    clone.paths.cache = tmp_path / "cache"
    clone.paths.uploads = tmp_path / "uploads"
    clone.paths.runs = tmp_path / "runs"
    clone.paths.processed = tmp_path / "processed"
    clone.paths.external = tmp_path / "external"
    clone.paths.models = tmp_path / "models"
    clone.paths.reports = tmp_path / "reports"
    clone.paths.ensure()
    # The run store used to be configured separately from paths.runs, so a
    # redirected config still opened — and locked — the real database. A
    # locked store fails a run in progress; that is how it was found.
    resolved = clone.api.resolved_db_url(clone.paths.runs)
    assert str(tmp_path.as_posix()) in resolved, f"test config would write to {resolved}"
    return clone


@pytest.fixture(autouse=True)
def _the_app_never_touches_the_real_run_store(request, monkeypatch):
    """Give every test that starts the app a private run manager on tmp paths.

    The app's startup resumes any run left unfinished, through a manager bound
    to the *real* config. A test that opened a `TestClient` without replacing
    that manager therefore resumed the user's own queued analysis inside the
    test process, on real data, and a later test then failed scheduling onto
    the manager the first had shut down. It went unnoticed in CI only because
    a fresh checkout has no queued runs.
    """
    if "src.api.main" not in sys.modules:
        yield
        return
    from src.runs.executor import RunManager
    from src.runs.store import RunStore

    cfg = request.getfixturevalue("tmp_cfg")
    manager = RunManager(cfg, RunStore.for_config(cfg))
    monkeypatch.setattr("src.api.main.get_manager", lambda: manager)
    for module in ("datasets", "runs", "system"):
        monkeypatch.setattr(f"src.api.routes.{module}.get_manager", lambda: manager, raising=False)
    yield
    manager.shutdown(wait=5)

"""Shared test fixtures.

The corpus fixture is a 200-review CSV checked into ``tests/fixtures/`` so the
suite runs in seconds and never touches a real dataset. Regenerate it with::

    python -m tests.make_fixture
"""

from __future__ import annotations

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
    clone.paths.interim = tmp_path / "interim"
    clone.paths.processed = tmp_path / "processed"
    clone.paths.external = tmp_path / "external"
    clone.paths.models = tmp_path / "models"
    clone.paths.reports = tmp_path / "reports"
    clone.paths.ensure()
    return clone

"""Review embeddings (BUILD_SPEC §7.2.4).

Used for near-duplicate detection (``rel_max_cosine``, ``rel_dup_cluster_size``)
and for ``beh_self_duplicate_ratio``. Vectors are L2-normalised on the way out,
so cosine similarity is a plain inner product and FAISS ``IndexFlatIP`` is
exact.

Backends
--------

``sentence-transformers`` (default)
    ``all-MiniLM-L6-v2``: 384 dimensions and no fitting, so an embedding is a
    pure function of the text. It is cached by a hash of the text, like
    perplexity, and a cache is only ever appended to.
TF-IDF + TruncatedSVD (fallback)
    Fitted on the frame being embedded (its training split when it has one,
    guardrail §12.2). Fitted vectors depend on the corpus, so they are never
    cached across corpora.

The backend is part of the instrument. A model trained on one embedding space
cannot read similarities from another, so a requested backend that fails
raises instead of quietly falling back.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src import cancellation
from src.compat import HAS_SENTENCE_TRANSFORMERS
from src.config import Config
from src.features.base import content_hash
from src.logging_conf import get_logger, timed

log = get_logger(__name__)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


#: Reviews embedded between saves. Each chunk is written to the cache and
#: reported, so a large run shows progress and an interrupted one resumes from
#: the last chunk rather than from nothing. About half a minute each on a CPU.
CHUNK = 2_000
#: Reviews embedded between stop checks, within a chunk: a stop or cancel
#: takes effect in seconds rather than after the rest of a chunk. What was
#: finished before the stop is still saved.
STEP = 256


@lru_cache(maxsize=2)
def _model(model_id: str):
    """Loaded once per process: embedding in chunks must not reload it per chunk."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id)


def _embed_sentence_transformers(cfg: Config, texts: list[str], model_id: str) -> np.ndarray:
    model = _model(model_id)
    vectors = model.encode(
        texts,
        batch_size=cfg.features.embedding_batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return vectors.astype("float32")


def _embed_tfidf_svd(cfg: Config, texts: list[str], fit_mask: np.ndarray) -> np.ndarray:
    """Deterministic offline fallback. SVD is fitted on the training split only."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    dim = min(cfg.relational.embedding_dim_fallback, max(len(texts) - 1, 2))
    vec = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2), min_df=2, max_features=120_000, sublinear_tf=True
    )
    fit_texts = [t for t, keep in zip(texts, fit_mask) if keep] or texts
    vec.fit(fit_texts)
    matrix = vec.transform(texts)

    svd = TruncatedSVD(n_components=min(dim, matrix.shape[1] - 1), random_state=cfg.seed)
    svd.fit(vec.transform(fit_texts))
    return _normalise(svd.transform(matrix).astype("float32"))


TFIDF_BACKEND = "tfidf+svd"


def default_backend(cfg: Config) -> str:
    return cfg.models.embedding_model if HAS_SENTENCE_TRANSFORMERS else TFIDF_BACKEND


def _texts(df: pd.DataFrame) -> list[str]:
    return (
        df["title"].astype("string").fillna("") + ". " + df["body"].astype("string").fillna("")
    ).str.strip(". ").tolist()


def text_keys(texts: list[str]) -> np.ndarray:
    """Cache keys for a list of bodies. The rule itself lives in `base`."""
    return np.array([content_hash(t) for t in texts])


def compute(
    cfg: Config,
    df: pd.DataFrame,
    *,
    cache_path: Path | None = None,
    backend: str | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> tuple[np.ndarray, pd.Index]:
    """Return (embeddings, review_id index) aligned to `df`'s row order.

    Uncached texts are embedded in chunks of :data:`CHUNK`. Before each one,
    progress is reported and the run is given the chance to stop; after each
    one, the cache is saved. A 50,000-review run used to embed in one silent
    call of nearly half an hour that saved nothing until it ended.
    """
    backend = backend or default_backend(cfg)
    ids = pd.Index(df["review_id"].to_numpy(), name="review_id")
    texts = _texts(df)

    if backend == TFIDF_BACKEND:
        with timed(log, "embeddings [tfidf+svd]") as meta:
            matrix = _embed_tfidf_svd(cfg, texts, _train_mask(df))
            meta["n"] = len(texts)
        return matrix, ids

    if not texts:
        return np.zeros((0, 0), dtype="float32"), ids
    keys = text_keys(texts)
    cached_keys, cached = _load_cache(cache_path)
    known = pd.Index(cached_keys)
    todo = pd.Index(keys).unique().difference(known)
    if len(todo):
        first_text = dict(zip(keys, texts))
        pending = [first_text[k] for k in todo]
        total = len(todo)
        with timed(log, f"embeddings [{backend}]") as meta:
            meta["n"] = total
            meta["cached"] = len(keys) - total
            for start in range(0, total, CHUNK):
                if progress:
                    progress(start / total, f"embedding review text ({start:,} of {total:,})")
                # After reporting: the report itself may be what asks us to stop.
                cancellation.check()
                end = min(start + CHUNK, total)
                pieces: list[np.ndarray] = []
                try:
                    for step in range(start, end, STEP):
                        if progress and step > start:
                            progress(step / total, f"embedding review text ({step:,} of {total:,})")
                        cancellation.check()
                        pieces.append(_embed_sentence_transformers(cfg, pending[step : min(step + STEP, end)], backend))
                finally:
                    # Save whatever finished, stopped or not.
                    if pieces:
                        fresh = np.vstack(pieces)
                        done = start + len(fresh)
                        cached_keys = np.concatenate([cached_keys, todo[start:done].to_numpy()])
                        cached = fresh if cached is None else np.vstack([cached, fresh])
                        if cache_path is not None:
                            _save_cache(cache_path, cached_keys, cached)
        if progress:
            progress(1.0, f"embedding review text ({total:,} of {total:,})")
    else:
        log.info("embeddings: cache hit for all %d reviews", len(keys))

    positions = pd.Index(cached_keys).get_indexer(keys)
    return cached[positions], ids


def _train_mask(df: pd.DataFrame) -> np.ndarray:
    if "split" in df.columns:
        return (df["split"] == "train").to_numpy()
    # No split column means the caller is transforming a single split already.
    return np.ones(len(df), dtype=bool)


def _load_cache(path: Path | None) -> tuple[np.ndarray, np.ndarray | None]:
    if path is None or not path.exists():
        return np.array([], dtype=object), None
    with np.load(path, allow_pickle=False) as data:
        return data["keys"].astype(object), data["vectors"]


def _save_cache(path: Path, keys: np.ndarray, vectors: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, keys=keys.astype(str), vectors=vectors.astype("float32"))
    tmp.replace(path)
    log.info("embeddings: cached %s -> %s", vectors.shape, path)

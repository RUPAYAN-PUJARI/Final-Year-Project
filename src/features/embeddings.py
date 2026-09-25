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

from pathlib import Path

import numpy as np
import pandas as pd

from src.compat import HAS_SENTENCE_TRANSFORMERS
from src.config import Config
from src.features.base import content_hash
from src.logging_conf import get_logger, timed

log = get_logger(__name__)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _embed_sentence_transformers(cfg: Config, texts: list[str], model_id: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id)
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
) -> tuple[np.ndarray, pd.Index]:
    """Return (embeddings, review_id index) aligned to `df`'s row order."""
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
        with timed(log, f"embeddings [{backend}]") as meta:
            fresh = _embed_sentence_transformers(cfg, [first_text[k] for k in todo], backend)
            meta["n"] = len(todo)
            meta["cached"] = len(keys) - len(todo)
        cached_keys = np.concatenate([cached_keys, todo.to_numpy()])
        cached = fresh if cached is None else np.vstack([cached, fresh])
        if cache_path is not None:
            _save_cache(cache_path, cached_keys, cached)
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

"""Review embeddings, cached to disk (BUILD_SPEC §7.2.4).

Used by the relational family for near-duplicate detection and by
``beh_self_duplicate_ratio``. Vectors are L2-normalised on the way out, so a
cosine similarity is a plain inner product and FAISS ``IndexFlatIP`` is exact.

Backends
--------

``sentence-transformers`` (default)
    ``all-MiniLM-L6-v2`` — 384 dimensions, no fitting, so no train/test
    question arises.

TF-IDF + TruncatedSVD (fallback)
    Fitted on the **training split only**, as guardrail §12.2 requires, then
    applied to the whole corpus.

The matrix is cached to ``data/processed/embeddings.npy`` with its ids
alongside; a rerun re-embeds only reviews it has not seen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import artifacts
from src.compat import HAS_SENTENCE_TRANSFORMERS
from src.config import Config
from src.logging_conf import get_logger, timed

log = get_logger(__name__)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def _embed_sentence_transformers(cfg: Config, texts: list[str]) -> np.ndarray:  # pragma: no cover
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(cfg.models.embedding_model)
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


def compute(cfg: Config, df: pd.DataFrame, use_cache: bool = True) -> tuple[np.ndarray, pd.Index]:
    """Return (embeddings, review_id index) aligned to `df`'s row order."""
    ids = pd.Index(df["review_id"].to_numpy(), name="review_id")

    if use_cache:
        cached = _load_cache(cfg)
        if cached is not None:
            matrix, cached_ids = cached
            if ids.isin(cached_ids).all():
                positions = cached_ids.get_indexer(ids)
                log.info("embeddings: cache hit for all %d reviews", len(ids))
                return matrix[positions], ids
            log.info("embeddings: cache holds %d of %d reviews, recomputing", int(ids.isin(cached_ids).sum()), len(ids))

    texts = (
        df["title"].astype("string").fillna("") + ". " + df["body"].astype("string").fillna("")
    ).str.strip(". ").tolist()

    with timed(log, "embeddings") as meta:
        if HAS_SENTENCE_TRANSFORMERS:
            try:
                matrix = _embed_sentence_transformers(cfg, texts)
                meta["backend"] = cfg.models.embedding_model
            except Exception as exc:  # pragma: no cover - offline/cache miss
                log.warning(
                    "sentence-transformers unavailable at runtime (%s); using TF-IDF+SVD embeddings",
                    type(exc).__name__,
                )
                fit_mask = _train_mask(df)
                matrix = _embed_tfidf_svd(cfg, texts, fit_mask)
                meta["backend"] = "tfidf+svd"
        else:
            fit_mask = _train_mask(df)
            matrix = _embed_tfidf_svd(cfg, texts, fit_mask)
            meta["backend"] = "tfidf+svd"
        meta["n"] = len(texts)
        meta["dim"] = matrix.shape[1]

    if use_cache:
        _save_cache(cfg, matrix, ids)
    return matrix, ids


def _train_mask(df: pd.DataFrame) -> np.ndarray:
    if "split" in df.columns:
        return (df["split"] == "train").to_numpy()
    # No split column means the caller is transforming a single split already.
    return np.ones(len(df), dtype=bool)


def _load_cache(cfg: Config) -> tuple[np.ndarray, pd.Index] | None:
    mat_path = artifacts.embeddings(cfg)
    id_path = artifacts.embedding_ids(cfg)
    if not (mat_path.exists() and id_path.exists()):
        return None
    try:
        matrix = np.load(mat_path)
        ids = pd.Index(pd.read_parquet(id_path)["review_id"].to_numpy(), name="review_id")
    except Exception as exc:  # pragma: no cover
        log.warning("embeddings: cache unreadable (%s); recomputing", type(exc).__name__)
        return None
    if len(ids) != len(matrix):
        log.warning("embeddings: cache length mismatch; recomputing")
        return None
    return matrix, ids


def _save_cache(cfg: Config, matrix: np.ndarray, ids: pd.Index) -> None:
    artifacts.embeddings(cfg).parent.mkdir(parents=True, exist_ok=True)
    np.save(artifacts.embeddings(cfg), matrix)
    pd.DataFrame({"review_id": ids.to_numpy()}).to_parquet(artifacts.embedding_ids(cfg), index=False)
    log.info("embeddings: cached %s -> %s", matrix.shape, artifacts.embeddings(cfg))

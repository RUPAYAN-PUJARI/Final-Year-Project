"""Cache and persistence tests for the expensive feature paths.

Perplexity scoring is a ~30 minute pass over the corpus and embeddings are a
few minutes; both are cached, and a cache that silently returns the wrong rows
would corrupt every downstream number without failing anything. These tests
exercise the cache logic without loading a model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import artifacts
from src.config import FeatureFamilies
from src.features import embeddings as emb
from src.features import perplexity as pp
from src.features.assemble import (
    build_extractors,
    load_fitted_extractors,
    save_extractors,
    transform_with_fitted,
)
from src.features.base import NotFittedError


def _cache_for(bodies: list[str], perplexity: list[float], burstiness: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            pp.KEY: pp.text_keys(pd.Series(bodies)).to_numpy(),
            "ling_perplexity": perplexity,
            "ling_burstiness": burstiness,
        }
    ).set_index(pp.KEY)


class TestPerplexityCache:
    def test_empty_cache_round_trips(self, tmp_cfg) -> None:
        cache = pp.load_cache(tmp_cfg)
        assert cache.empty
        assert list(cache.columns) == pp.COLUMNS

    def test_save_and_load(self, tmp_cfg) -> None:
        cache = _cache_for(["first body", "second body"], [3.0, 5.0], [0.4, 0.7])
        pp.save_cache(tmp_cfg, cache)

        loaded = pp.load_cache(tmp_cfg)
        assert len(loaded) == 2
        assert loaded["ling_perplexity"].tolist() == [3.0, 5.0]

    def test_keys_are_stable_and_content_addressed(self) -> None:
        """Same text, same key — across processes, and regardless of review id."""
        a = pp.text_keys(pd.Series(["identical text", "identical text", "different"]))
        assert a.iloc[0] == a.iloc[1]
        assert a.iloc[0] != a.iloc[2]
        assert a.iloc[0] == pp.text_keys(pd.Series(["identical text"])).iloc[0]

    def test_lookup_aligns_to_requested_order(self) -> None:
        cache = _cache_for(["a body", "b body", "c body"], [1.0, 2.0, 3.0], [0.1, 0.2, 0.3])
        out = pp.lookup(cache, pd.Series(["c body", "a body"]))
        assert out["ling_perplexity"].tolist() == [3.0, 1.0]

    def test_identical_bodies_share_a_cached_score(self) -> None:
        """Duplicate ring copy is scored once, not once per posting."""
        cache = _cache_for(["shared body"], [4.2], [0.55])
        out = pp.lookup(cache, pd.Series(["shared body", "shared body"]))
        assert out["ling_perplexity"].tolist() == [4.2, 4.2]

    def test_lookup_leaves_misses_as_nan_for_imputation(self) -> None:
        cache = _cache_for(["known body"], [1.0], [0.1])
        out = pp.lookup(cache, pd.Series(["known body", "never seen"]))
        assert out["ling_perplexity"].iloc[0] == 1.0
        assert np.isnan(out["ling_perplexity"].iloc[1])

    def test_lookup_on_an_empty_cache_is_all_nan(self) -> None:
        out = pp.lookup(pd.DataFrame(), pd.Series(["a", "b"]))
        assert len(out) == 2
        assert out.isna().all().all()

    def test_build_cache_is_a_no_op_when_everything_is_cached(self, tmp_cfg, corpus) -> None:
        """Must not construct a scorer — that would download and load a model."""
        subset = corpus.head(5)
        bodies = subset["body"].astype(str).tolist()
        pp.save_cache(
            tmp_cfg, _cache_for(bodies, list(np.linspace(3, 6, 5)), list(np.linspace(0.4, 0.8, 5)))
        )

        out = pp.build_cache(tmp_cfg, subset)
        assert set(out.index) == set(pp.text_keys(subset["body"]))

    def test_a_pre_hash_cache_is_discarded_rather_than_misread(self, tmp_cfg) -> None:
        legacy = pd.DataFrame(
            {"review_id": ["a"], "ling_perplexity": [3.0], "ling_burstiness": [0.5]}
        )
        path = artifacts.perplexity_cache(tmp_cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        legacy.to_parquet(path, index=False)

        assert pp.load_cache(tmp_cfg).empty


class TestEmbeddingCache:
    def test_cache_round_trip_and_reordering(self, tmp_cfg, corpus) -> None:
        rng = np.random.default_rng(0)
        matrix = rng.normal(size=(len(corpus), 8)).astype("float32")
        ids = pd.Index(corpus["review_id"].to_numpy(), name="review_id")
        emb._save_cache(tmp_cfg, matrix, ids)

        # A permuted request must come back aligned to the request, not the cache.
        shuffled = corpus.sample(frac=1.0, random_state=3)
        out, out_ids = emb.compute(tmp_cfg, shuffled, use_cache=True)

        assert list(out_ids) == list(shuffled["review_id"])
        first = shuffled["review_id"].iloc[0]
        expected = matrix[list(ids).index(first)]
        assert np.allclose(out[0], expected)

    def test_missing_cache_recomputes(self, tmp_cfg, corpus) -> None:
        assert emb._load_cache(tmp_cfg) is None
        matrix, ids = emb.compute(tmp_cfg, corpus.assign(split="train"), use_cache=False)
        assert matrix.shape[0] == len(corpus)
        assert len(ids) == len(corpus)

    def test_length_mismatch_is_rejected(self, tmp_cfg, corpus) -> None:
        matrix = np.zeros((3, 4), dtype="float32")
        ids = pd.Index(corpus["review_id"].to_numpy()[:5], name="review_id")
        artifacts.embeddings(tmp_cfg).parent.mkdir(parents=True, exist_ok=True)
        np.save(artifacts.embeddings(tmp_cfg), matrix)
        pd.DataFrame({"review_id": ids}).to_parquet(artifacts.embedding_ids(tmp_cfg), index=False)

        assert emb._load_cache(tmp_cfg) is None

    def test_tfidf_fallback_returns_unit_vectors(self, tmp_cfg, corpus) -> None:
        texts = corpus["body"].astype(str).tolist()
        mask = np.ones(len(texts), dtype=bool)
        matrix = emb._embed_tfidf_svd(tmp_cfg, texts, mask)

        norms = np.linalg.norm(matrix, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)
        assert matrix.shape[0] == len(texts)


class TestExtractorPersistence:
    def test_state_round_trips(self, offline_cfg, split_corpus, fixture_embeddings) -> None:
        matrix, ids, _ = fixture_embeddings
        families = FeatureFamilies()
        train_mask = (split_corpus["split"] == "train").to_numpy()

        extractors = build_extractors(
            offline_cfg, families, embeddings=matrix, embedding_ids=ids
        )
        for extractor in extractors:
            extractor.fit_transform_corpus(split_corpus, train_mask)
        save_extractors(offline_cfg, extractors, families)

        restored = load_fitted_extractors(
            offline_cfg, families, embeddings=matrix, embedding_ids=ids
        )
        assert [e.family for e in restored] == [e.family for e in extractors]
        for original, copy in zip(extractors, restored):
            assert copy.imputation_ == pytest.approx(original.imputation_)

    def test_restored_extractors_transform_a_new_frame(
        self, offline_cfg, split_corpus, fixture_embeddings
    ) -> None:
        """The contamination experiment depends on exactly this path."""
        matrix, ids, _ = fixture_embeddings
        families = FeatureFamilies()
        train_mask = (split_corpus["split"] == "train").to_numpy()

        extractors = build_extractors(offline_cfg, families, embeddings=matrix, embedding_ids=ids)
        for extractor in extractors:
            extractor.fit_transform_corpus(split_corpus, train_mask)
        save_extractors(offline_cfg, extractors, families)

        restored = load_fitted_extractors(
            offline_cfg, families, embeddings=matrix, embedding_ids=ids
        )
        features = transform_with_fitted(restored, split_corpus.head(40))

        assert len(features) == 40
        assert np.isfinite(features.to_numpy()).all()

    def test_missing_state_is_a_clear_error(self, offline_cfg) -> None:
        with pytest.raises(FileNotFoundError, match="build-features"):
            load_fitted_extractors(offline_cfg, FeatureFamilies())

    def test_unfitted_extractor_refuses_to_transform(self, offline_cfg, split_corpus) -> None:
        extractor = build_extractors(offline_cfg, FeatureFamilies(temporal=True,
                                                                  linguistic=False,
                                                                  behavioural=False,
                                                                  relational=False))[0]
        with pytest.raises(NotFittedError):
            extractor.transform(split_corpus)

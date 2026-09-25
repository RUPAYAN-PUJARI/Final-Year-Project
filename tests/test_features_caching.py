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
from src.features import embeddings as emb
from src.features import perplexity as pp
from src.features.assemble import build_extractors, fit_matrix, transform_matrix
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
    """Keyed by text, so one cache serves every corpus and every run."""

    @pytest.fixture
    def fake_model(self, monkeypatch):
        calls: list[int] = []

        def encode(cfg, texts, model_id):
            calls.append(len(texts))
            return np.stack([np.full(4, float(len(t)), dtype="float32") for t in texts])

        monkeypatch.setattr(emb, "_embed_sentence_transformers", encode)
        return calls

    def test_permuted_request_comes_back_aligned(self, tmp_cfg, corpus, fake_model) -> None:
        path = tmp_cfg.paths.cache / "emb.npz"
        first, _ = emb.compute(tmp_cfg, corpus, cache_path=path, backend="stub-model")
        shuffled = corpus.sample(frac=1.0, random_state=3)
        again, ids = emb.compute(tmp_cfg, shuffled, cache_path=path, backend="stub-model")
        assert list(ids) == list(shuffled["review_id"])
        assert np.allclose(again[0], first[corpus.index.get_loc(shuffled.index[0])])

    def test_only_unseen_text_is_encoded(self, tmp_cfg, corpus, fake_model) -> None:
        path = tmp_cfg.paths.cache / "emb.npz"
        emb.compute(tmp_cfg, corpus.head(50), cache_path=path, backend="stub-model")
        emb.compute(tmp_cfg, corpus.head(80), cache_path=path, backend="stub-model")
        assert fake_model[1] <= 30, "the second call must reuse the first call's vectors"

    def test_a_second_corpus_extends_rather_than_replaces_the_cache(self, tmp_cfg, corpus, fake_model) -> None:
        path = tmp_cfg.paths.cache / "emb.npz"
        emb.compute(tmp_cfg, corpus.head(40), cache_path=path, backend="stub-model")
        emb.compute(tmp_cfg, corpus.tail(40), cache_path=path, backend="stub-model")
        emb.compute(tmp_cfg, corpus.head(40), cache_path=path, backend="stub-model")
        assert len(fake_model) == 2, "re-requesting the first corpus must be a cache hit"

    def test_tfidf_backend_is_never_cached(self, tmp_cfg, corpus) -> None:
        path = tmp_cfg.paths.cache / "emb.npz"
        frame = corpus.assign(split="train")
        matrix, _ = emb.compute(tmp_cfg, frame, cache_path=path, backend=emb.TFIDF_BACKEND)
        assert matrix.shape[0] == len(corpus)
        assert not path.exists(), "fitted vectors depend on the corpus and must not be reused"

    def test_tfidf_fallback_returns_unit_vectors(self, tmp_cfg, corpus) -> None:
        texts = corpus["body"].astype(str).tolist()
        matrix = emb._embed_tfidf_svd(tmp_cfg, texts, np.ones(len(texts), dtype=bool))
        assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-4)


class TestFittedParameters:
    """A run transforms with the instrument's parameters; it never refits."""

    @staticmethod
    def fit(cfg, plan, frame, inputs):
        mask = (frame["split"] == "train").to_numpy()
        return fit_matrix(cfg, plan, frame, inputs, fit_mask=mask)

    def test_transform_reproduces_the_fitted_matrix(self, offline_cfg, split_corpus, fixture_plan, fixture_inputs) -> None:
        fitted, report = self.fit(offline_cfg, fixture_plan, split_corpus, fixture_inputs)
        again, _ = transform_matrix(
            offline_cfg, fixture_plan, split_corpus, fixture_inputs, imputation=report["imputation_params"]
        )
        pd.testing.assert_frame_equal(fitted, again)

    def test_saved_parameters_transform_a_new_frame(self, offline_cfg, split_corpus, fixture_plan, fixture_inputs) -> None:
        """The contamination experiment and every run depend on exactly this path."""
        _, report = self.fit(offline_cfg, fixture_plan, split_corpus, fixture_inputs)
        features, _ = transform_matrix(
            offline_cfg, fixture_plan, split_corpus.head(40), fixture_inputs,
            imputation=report["imputation_params"],
        )
        assert len(features) == 40
        assert np.isfinite(features.to_numpy()).all()

    def test_missing_parameters_are_a_clear_error(self, offline_cfg, split_corpus, fixture_plan, fixture_inputs) -> None:
        with pytest.raises(KeyError, match="imputation parameters"):
            transform_matrix(offline_cfg, fixture_plan, split_corpus, fixture_inputs, imputation={})

    def test_unfitted_extractor_refuses_to_transform(self, offline_cfg, split_corpus, fixture_plan, fixture_inputs) -> None:
        extractor = build_extractors(offline_cfg, fixture_plan, fixture_inputs)[0]
        with pytest.raises(NotFittedError):
            extractor.transform(split_corpus)


class TestOneContentHashRule:
    """Both caches key on body text, and they must agree on how.

    The rule lived in two modules with the digest size written out twice; if
    one had ever changed, the two caches would have diverged silently.
    """

    def test_the_two_cache_key_helpers_agree(self) -> None:
        import pandas as pd

        from src.features.embeddings import text_keys as embed_keys
        from src.features.perplexity import text_keys as ppl_keys

        bodies = ["a short one", "Another, with punctuation!", ""]
        assert list(embed_keys(bodies)) == list(ppl_keys(pd.Series(bodies)))

    def test_both_use_the_shared_rule(self) -> None:
        from src.features.base import content_hash
        from src.features.embeddings import text_keys as embed_keys

        assert embed_keys(["x"])[0] == content_hash("x")

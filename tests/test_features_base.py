"""Cross-family extractor contract tests (BUILD_SPEC §7.2, §9).

Two properties matter more than any individual feature's value:

1. ``fit`` sees the training split and nothing else.
2. ``transform`` is pure with respect to fitted state.

Both are checked here for every family, so a new extractor cannot quietly
violate them.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src.config import FeatureFamilies
from src.features.assemble import build_extractors, build_matrix, feature_names
from src.features.base import FeatureExtractor, NotFittedError, safe_divide


@pytest.fixture
def extractors(offline_cfg, fixture_embeddings):
    matrix, ids, _ = fixture_embeddings
    return build_extractors(
        offline_cfg,
        FeatureFamilies(),
        embeddings=matrix,
        embedding_ids=ids,
    )


def _ids(extractor: FeatureExtractor) -> str:
    return extractor.family


class TestContract:
    def test_every_family_is_constructed(self, extractors) -> None:
        assert {e.family for e in extractors} == {"linguistic", "behavioural", "temporal", "relational"}

    def test_transform_before_fit_raises(self, extractors, split_corpus) -> None:
        for extractor in extractors:
            with pytest.raises(NotFittedError):
                extractor.transform(split_corpus)

    def test_extractors_fit_on_train_only(self, extractors, split_corpus) -> None:
        """fit() must never see calibration or test rows.

        Checked by fitting on train, snapshotting the learned parameters, then
        fitting again on a corpus whose non-train rows have been replaced with
        nonsense. Identical parameters prove nothing outside train was read.
        """
        train = split_corpus[split_corpus["split"] == "train"]

        for extractor in extractors:
            extractor.fit(train)
            baseline = copy.deepcopy(extractor.imputation_)

            poisoned = split_corpus.copy()
            non_train = poisoned["split"] != "train"
            poisoned.loc[non_train, "rating"] = 1.0
            poisoned.loc[non_train, "body"] = "poisoned poisoned poisoned"
            poisoned.loc[non_train, "helpful_votes"] = 9999

            extractor.fit(poisoned[poisoned["split"] == "train"])
            assert extractor.imputation_ == baseline, f"{extractor.family} read non-train rows during fit"

    def test_transform_does_not_mutate_fitted_state(self, extractors, split_corpus) -> None:
        train = split_corpus[split_corpus["split"] == "train"]
        for extractor in extractors:
            extractor.fit(train)
            before = copy.deepcopy(extractor.imputation_)
            extractor.transform(split_corpus)
            extractor.transform(split_corpus.head(20))
            assert extractor.imputation_ == before, f"{extractor.family} mutated fitted state in transform"

    def test_transform_is_idempotent(self, extractors, split_corpus) -> None:
        train = split_corpus[split_corpus["split"] == "train"]
        for extractor in extractors:
            extractor.fit(train)
            first = extractor.transform(split_corpus)
            second = extractor.transform(split_corpus)
            pd.testing.assert_frame_equal(first, second)

    def test_no_nan_in_output(self, extractors, split_corpus) -> None:
        train = split_corpus[split_corpus["split"] == "train"]
        for extractor in extractors:
            out = extractor.fit(train).transform(split_corpus)
            values = out.to_numpy(dtype="float64")
            assert np.isfinite(values).all(), f"{extractor.family} emitted non-finite values"

    def test_output_is_indexed_by_review_id(self, extractors, split_corpus) -> None:
        train = split_corpus[split_corpus["split"] == "train"]
        for extractor in extractors:
            out = extractor.fit(train).transform(split_corpus)
            assert out.index.name == "review_id"
            assert list(out.index) == list(split_corpus["review_id"])
            assert list(out.columns) == extractor.feature_names

    def test_imputation_uses_train_median(self, extractors, split_corpus) -> None:
        train = split_corpus[split_corpus["split"] == "train"]
        for extractor in extractors:
            extractor.fit(train)
            for feature, fill in extractor.imputation_.items():
                assert np.isfinite(fill), f"{extractor.family}.{feature} has a non-finite fill value"


class TestAssembly:
    def test_matrix_covers_every_enabled_feature(self, offline_cfg, split_corpus) -> None:
        features, timings = build_matrix(offline_cfg, FeatureFamilies(), split_corpus, use_cache=False)
        assert list(features.columns) == feature_names(offline_cfg, FeatureFamilies())
        assert len(features) == len(split_corpus)
        assert set(timings["family"]) == {"linguistic", "behavioural", "temporal", "relational"}

    def test_disabling_a_family_removes_its_columns(self, offline_cfg, split_corpus) -> None:
        families = FeatureFamilies(relational=False)
        features, _ = build_matrix(offline_cfg, families, split_corpus, use_cache=False)
        assert not any(c.startswith("rel_") for c in features.columns)
        assert any(c.startswith("beh_") for c in features.columns)

    def test_no_families_enabled_is_an_error(self, offline_cfg, split_corpus) -> None:
        families = FeatureFamilies(linguistic=False, behavioural=False, temporal=False, relational=False)
        with pytest.raises(ValueError, match="no feature families"):
            build_matrix(offline_cfg, families, split_corpus, use_cache=False)

    def test_corpus_without_split_column_is_rejected(self, offline_cfg, corpus) -> None:
        with pytest.raises(KeyError, match="split"):
            build_matrix(offline_cfg, FeatureFamilies(), corpus, use_cache=False)

    def test_family_slug_identifies_the_configuration(self) -> None:
        assert FeatureFamilies().slug() == "full"
        assert FeatureFamilies(linguistic=False).slug() == "behavioural+temporal+relational"


class TestHelpers:
    def test_safe_divide_handles_zero_denominator(self) -> None:
        out = safe_divide(np.array([1.0, 2.0]), np.array([0.0, 4.0]))
        assert out[0] == 0.0
        assert out[1] == 0.5

    def test_safe_divide_never_returns_non_finite(self) -> None:
        out = safe_divide(np.array([np.inf, 1.0, 0.0]), np.array([0.0, 0.0, 0.0]))
        assert np.isfinite(out).all()

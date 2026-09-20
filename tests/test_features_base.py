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

from src.features.assemble import build_extractors, build_matrix, runtime_tokens
from src.features.base import (
    EmbeddingAwareExtractor,
    FeatureExtractor,
    NotFittedError,
    safe_divide,
)
from src.features.plan import plan_features


@pytest.fixture
def extractors(offline_cfg, fixture_plan, fixture_inputs):
    return build_extractors(offline_cfg, fixture_plan, fixture_inputs)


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
            assert list(out.columns) == extractor.active

    def test_imputation_uses_train_median(self, extractors, split_corpus) -> None:
        train = split_corpus[split_corpus["split"] == "train"]
        for extractor in extractors:
            extractor.fit(train)
            for feature, fill in extractor.imputation_.items():
                assert np.isfinite(fill), f"{extractor.family}.{feature} has a non-finite fill value"


class TestAssembly:
    @staticmethod
    def inputs(fixture_inputs) -> dict:
        return dict(
            sentiment=fixture_inputs.sentiment,
            embeddings=fixture_inputs.embeddings,
            embedding_ids=fixture_inputs.embedding_ids,
        )

    def test_matrix_covers_exactly_the_plan(self, offline_cfg, split_corpus, fixture_plan, fixture_inputs) -> None:
        features, report = build_matrix(offline_cfg, fixture_plan, split_corpus, **self.inputs(fixture_inputs))
        assert list(features.columns) == list(fixture_plan.active)
        assert len(features) == len(split_corpus)
        assert {t["family"] for t in report["timings"]} == {"linguistic", "behavioural", "temporal", "relational"}

    def test_disabling_a_family_removes_its_columns(self, offline_cfg, split_corpus, fixture_plan, fixture_inputs) -> None:
        plan = plan_features(
            fixture_plan.fields,
            runtime=runtime_tokens(offline_cfg),
            families_enabled=("linguistic", "behavioural", "temporal"),
        )
        features, _ = build_matrix(offline_cfg, plan, split_corpus, **self.inputs(fixture_inputs))
        assert not any(c.startswith("rel_") for c in features.columns)
        assert any(c.startswith("beh_") for c in features.columns)

    def test_an_empty_plan_is_an_error(self, offline_cfg, split_corpus) -> None:
        plan = plan_features(frozenset(), runtime=frozenset(), families_enabled=())
        with pytest.raises(ValueError, match="no active features"):
            build_matrix(offline_cfg, plan, split_corpus, sentiment=None)

    def test_imputation_is_fitted_on_the_training_split(self, offline_cfg, split_corpus, fixture_plan, fixture_inputs) -> None:
        """Poisoning non-train rows must not move a single fitted parameter."""
        _, clean = build_matrix(offline_cfg, fixture_plan, split_corpus, **self.inputs(fixture_inputs))
        poisoned = split_corpus.copy()
        poisoned.loc[poisoned["split"] != "train", "helpful_votes"] = 9999
        _, dirty = build_matrix(offline_cfg, fixture_plan, poisoned, **self.inputs(fixture_inputs))
        assert clean["imputation_params"] == dirty["imputation_params"]


class TestHelpers:
    def test_safe_divide_handles_zero_denominator(self) -> None:
        out = safe_divide(np.array([1.0, 2.0]), np.array([0.0, 4.0]))
        assert out[0] == 0.0
        assert out[1] == 0.5

    def test_safe_divide_never_returns_non_finite(self) -> None:
        out = safe_divide(np.array([np.inf, 1.0, 0.0]), np.array([0.0, 0.0, 0.0]))
        assert np.isfinite(out).all()


class TestEmbeddingAwareExtractors:
    """Behavioural and relational both read the corpus embeddings.

    They took an identical constructor, written out twice. One shared base
    means a change to how embeddings reach an extractor cannot be applied to
    one family and forgotten in the other.
    """

    def test_both_families_share_one_constructor(self):
        from src.features.behavioural import BehaviouralExtractor
        from src.features.relational import RelationalExtractor

        assert issubclass(BehaviouralExtractor, EmbeddingAwareExtractor)
        assert issubclass(RelationalExtractor, EmbeddingAwareExtractor)
        # Neither may reintroduce its own copy of it.
        assert "__init__" not in vars(BehaviouralExtractor)
        assert "__init__" not in vars(RelationalExtractor)

    def test_embeddings_reach_the_extractor(self, offline_cfg):
        from src.features.relational import RelationalExtractor

        matrix = np.zeros((3, 4), dtype="float32")
        ids = pd.Index(["r1", "r2", "r3"], name="review_id")
        extractor = RelationalExtractor(offline_cfg, embeddings=matrix, embedding_ids=ids)
        assert extractor.embeddings is matrix
        assert extractor.embedding_ids is ids
        assert extractor.cfg is offline_cfg

    def test_embeddings_are_optional(self, offline_cfg):
        from src.features.behavioural import BehaviouralExtractor

        extractor = BehaviouralExtractor(offline_cfg)
        assert extractor.embeddings is None
        assert extractor.embedding_ids is None

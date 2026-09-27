"""Capability-aware feature planning (SPEC_v3 §2.1, phase V2).

The rule under test: a feature is computed only when every field it reads is
actually present. A missing field is never imputed across a whole column,
because a column of zeros is not a measurement. What gets skipped is recorded
with its reason, and the reason reaches the report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import FAMILIES
from src.features import plan as fp
from src.features.base import FeatureInputMissing
from src.features.behavioural import BehaviouralExtractor
from src.features.temporal import TemporalExtractor

FULL = frozenset(
    {"reviewer_id", "product_id", "timestamp", "time_of_day", "verified_flag", "helpful_votes", "category"}
)
RUNTIME = frozenset({"perplexity_model", "sentiment"})

#: Datafiniti-like: product timelines at day resolution, display names instead of ids.
NO_REVIEWER = frozenset({"product_id", "timestamp", "helpful_votes", "category"})
#: Women's Clothing-like: no reviewer id, no timestamps.
TEXT_AND_PRODUCT = frozenset({"product_id", "helpful_votes", "category"})


def make_plan(fields=FULL, runtime=RUNTIME, **kwargs) -> fp.FeaturePlan:
    return fp.plan_features(fields, runtime=runtime, **kwargs)


class TestRequirementTable:
    def test_every_feature_has_exactly_one_entry(self) -> None:
        table = fp.requirement_table()
        # 37 until the two sentence-reuse features joined the relational family.
        assert len(table) == 39
        for feature, (family, tokens) in table.items():
            assert family in FAMILIES
            assert tokens <= fp.KNOWN_TOKENS, f"{feature} requires unknown tokens {tokens - fp.KNOWN_TOKENS}"

    def test_features_come_out_in_family_order(self) -> None:
        plan = make_plan()
        families = [fp.requirement_table()[f][0] for f in plan.active]
        assert families == sorted(families, key=list(FAMILIES).index)


class TestFullCapability:
    def test_everything_is_active(self) -> None:
        plan = make_plan()
        assert len(plan.active) == 39
        assert plan.skipped == {}
        assert {f.status for f in plan.families.values()} == {"active"}

    def test_tier_is_high(self) -> None:
        assert make_plan().tier.level == "high"


class TestReducedCapability:
    def test_no_reviewer_id_skips_account_level_features_with_the_reason(self) -> None:
        plan = make_plan(NO_REVIEWER)
        assert "beh_reviewer_review_count" in plan.skipped
        assert "reviewer id" in plan.skipped["beh_reviewer_review_count"]
        assert "rel_coreview_group_size" in plan.skipped
        assert "tmp_reviewer_min_iat" in plan.skipped

    def test_text_similarity_survives_without_reviewer_ids(self) -> None:
        plan = make_plan(NO_REVIEWER)
        assert "rel_max_cosine" in plan.active
        assert plan.families["relational"].status == "partial"

    def test_day_resolution_skips_hour_of_day(self) -> None:
        plan = make_plan(FULL - {"time_of_day"})
        assert "tmp_hour" in plan.skipped
        assert "day" in plan.skipped["tmp_hour"]
        assert "tmp_dow" in plan.active

    def test_missing_verified_flag_is_skipped_not_read_as_unverified(self) -> None:
        plan = make_plan(FULL - {"verified_flag"})
        assert "beh_verified_purchase" in plan.skipped

    def test_missing_vote_counts_are_skipped_not_read_as_zero(self) -> None:
        plan = make_plan(FULL - {"helpful_votes"})
        assert "beh_helpful_votes_norm" in plan.skipped

    def test_text_and_product_only_leaves_a_low_tier(self) -> None:
        plan = make_plan(TEXT_AND_PRODUCT)
        assert plan.tier.level == "low"
        assert plan.families["linguistic"].status == "active"
        assert "tmp_rating_entropy" in plan.active, "rating shape needs only a product id"
        assert "tmp_arrival_zscore" in plan.skipped

    def test_product_timelines_without_reviewers_is_moderate(self) -> None:
        assert make_plan(NO_REVIEWER).tier.level == "moderate"


class TestRuntimeAndConfiguration:
    def test_perplexity_without_its_model_is_skipped(self) -> None:
        plan = make_plan(runtime=frozenset({"sentiment"}))
        assert "ling_perplexity" in plan.skipped and "ling_burstiness" in plan.skipped
        assert "perplexity" in plan.skipped["ling_perplexity"]

    def test_disabled_family_is_reported_as_disabled(self) -> None:
        plan = make_plan(families_enabled=("linguistic", "behavioural", "temporal"))
        assert plan.families["relational"].status == "disabled"
        assert "features.yaml" in plan.skipped["rel_max_cosine"]

    def test_reference_corpus_limits_what_can_be_learned(self) -> None:
        plan = make_plan(FULL, reference_fields=FULL - {"verified_flag"})
        assert "beh_verified_purchase" in plan.skipped
        assert "reference corpus" in plan.skipped["beh_verified_purchase"]


class TestIdentity:
    def test_id_is_stable_and_tracks_the_active_set(self) -> None:
        assert make_plan().id == make_plan().id
        assert make_plan().id != make_plan(NO_REVIEWER).id

    def test_comparability_is_equality_of_active_sets(self) -> None:
        assert make_plan().comparable_with(make_plan())
        assert not make_plan().comparable_with(make_plan(NO_REVIEWER))

    def test_round_trips_through_a_dict(self) -> None:
        plan = make_plan(NO_REVIEWER)
        again = fp.FeaturePlan.from_dict(plan.as_dict())
        assert again == plan
        assert again.id == plan.id


# ---------------------------------------------------------------------------
# Extractors honour the plan
# ---------------------------------------------------------------------------


def reviewerless(corpus: pd.DataFrame) -> pd.DataFrame:
    out = corpus.copy()
    out["reviewer_id"] = pd.NA
    out["reviewer_id"] = out["reviewer_id"].astype("string")
    out["verified_purchase"] = pd.NA
    out["verified_purchase"] = out["verified_purchase"].astype("boolean")
    return out


class TestExtractorsHonourThePlan:
    def test_computes_exactly_the_active_features(self, corpus, cfg) -> None:
        plan = make_plan(NO_REVIEWER)
        wanted = plan.for_family("behavioural")
        ext = BehaviouralExtractor(cfg, features=wanted)
        out = ext.fit_transform(reviewerless(corpus))
        assert list(out.columns) == wanted
        assert np.isfinite(out.to_numpy()).all()

    def test_refuses_to_compute_on_a_missing_field(self, corpus, cfg) -> None:
        ext = BehaviouralExtractor(cfg, features=["beh_verified_purchase"])
        with pytest.raises(FeatureInputMissing, match="verified"):
            ext.fit_transform(reviewerless(corpus))

    def test_refuses_reviewer_features_without_reviewer_ids(self, corpus, cfg) -> None:
        ext = TemporalExtractor(cfg, features=["tmp_reviewer_min_iat"])
        with pytest.raises(FeatureInputMissing, match="reviewer_id"):
            ext.fit_transform(reviewerless(corpus))

    def test_unknown_feature_names_are_rejected(self, cfg) -> None:
        with pytest.raises(ValueError, match="not a behavioural feature"):
            BehaviouralExtractor(cfg, features=["tmp_hour"])


class TestAssembly:
    def test_reduced_corpus_builds_exactly_the_plan(self, corpus, offline_cfg, fixture_embeddings) -> None:
        from src.data.splits import split_frame
        from src.features.assemble import build_matrix

        plan = fp.plan_features(NO_REVIEWER, runtime=frozenset({"sentiment"}))
        # No reviewer ids means no reviewer-disjoint split is possible; the
        # instrument is trained elsewhere and a run only transforms. Mark every
        # row as training so imputation parameters can be fitted here.
        frame = split_frame(corpus, offline_cfg).assign(split="train")
        frame = reviewerless(frame)
        features, report = build_matrix(
            offline_cfg, plan, frame, sentiment=frame[["review_id"]].assign(s=0.0),
            embeddings=fixture_embeddings[0], embedding_ids=fixture_embeddings[1],
        )
        assert list(features.columns) == list(plan.active)
        assert set(report["skipped"]) == set(plan.skipped)
        assert np.isfinite(features.to_numpy()).all()


class TestPlanRecordsItsTotal:
    def test_a_plan_says_how_many_features_existed(self) -> None:
        """So a run taken today still reads correctly after the set grows again."""
        assert make_plan().as_dict()["total"] == len(fp.requirement_table())

    def test_text_only_corpora_gain_the_sentence_features(self) -> None:
        """They lack the graph, but reuse needs only the text."""
        plan = make_plan(fields={"body", "rating", "product_id"})
        assert {"rel_sentence_reuse", "rel_sentence_spread"} <= set(plan.active)

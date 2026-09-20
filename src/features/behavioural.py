"""Behavioural features (BUILD_SPEC §7.2.2).

These describe the *account*, not the text, and they are what generalises when
an adversary improves their prose. Jindal & Liu (WSDM 2008) built their case on
exactly this: a reviewer who posts fourteen reviews in one day, all five stars,
none verified, is legible regardless of how well those reviews are written.

**Leakage note.** Every reviewer-aggregate here is computed over the reviewer's
whole history. That is safe *only* because splits are reviewer-disjoint
(§7.3.4) — a reviewer's history never straddles the boundary, so an aggregate
cannot carry test information into training. Switching to a random split would
make these features leak catastrophically, which is why
:mod:`src.config` refuses any other strategy.

Everything is a vectorised groupby. The one exception is
``beh_self_duplicate_ratio``, which needs pairwise similarity inside a
reviewer's own history; it is bounded by the reviewer's review count, not the
corpus size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.base import EmbeddingAwareExtractor, FeatureInputMissing, safe_divide
from src.logging_conf import get_logger

log = get_logger(__name__)

FEATURES = [
    "beh_reviewer_review_count",
    "beh_reviewer_max_per_day",
    "beh_is_singleton",
    "beh_reviewer_five_star_ratio",
    "beh_reviewer_rating_std",
    "beh_reviewer_avg_length",
    "beh_days_after_first_review",
    "beh_verified_purchase",
    "beh_category_breadth",
    "beh_self_duplicate_ratio",
    "beh_helpful_votes_norm",
]

SELF_DUPLICATE_THRESHOLD = 0.90
#: Above this many reviews, a reviewer's self-similarity is estimated from a
#: capped sample rather than the full pairwise matrix. Logged when it fires.
MAX_SELF_COMPARE = 400

REVIEWER = ("reviewer_id",)


class BehaviouralExtractor(EmbeddingAwareExtractor):
    family = "behavioural"
    feature_names = FEATURES
    requirements = {
        "beh_reviewer_review_count": REVIEWER,
        "beh_reviewer_max_per_day": ("reviewer_id", "timestamp"),
        "beh_is_singleton": REVIEWER,
        "beh_reviewer_five_star_ratio": REVIEWER,
        "beh_reviewer_rating_std": REVIEWER,
        "beh_reviewer_avg_length": REVIEWER,
        "beh_days_after_first_review": ("product_id", "timestamp"),
        "beh_verified_purchase": ("verified_flag",),
        "beh_category_breadth": ("reviewer_id", "category"),
        "beh_self_duplicate_ratio": REVIEWER,
        "beh_helpful_votes_norm": ("helpful_votes", "timestamp"),
    }

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.reset_index(drop=True)
        out = pd.DataFrame(index=range(len(work)))

        if self.wants_any(*[f for f, needs in self.requirements.items() if "reviewer_id" in needs]):
            by_reviewer = work.groupby("reviewer_id", sort=False)
            review_count = by_reviewer["review_id"].transform("size").astype("float64")
            if self.wants("beh_reviewer_review_count"):
                out["beh_reviewer_review_count"] = review_count.to_numpy()
            if self.wants("beh_reviewer_max_per_day"):
                # Max reviews posted by this reviewer on any single calendar day.
                day = work["timestamp"].dt.floor("D")
                per_day = work.groupby([work["reviewer_id"], day], sort=False)["review_id"].transform("size")
                out["beh_reviewer_max_per_day"] = (
                    per_day.groupby(work["reviewer_id"]).transform("max").astype("float64").to_numpy()
                )
            if self.wants("beh_is_singleton"):
                out["beh_is_singleton"] = (review_count == 1).astype("float64").to_numpy()
            if self.wants("beh_reviewer_five_star_ratio"):
                out["beh_reviewer_five_star_ratio"] = (
                    (work["rating"] == 5).astype("float64").groupby(work["reviewer_id"]).transform("mean").to_numpy()
                )
            if self.wants("beh_reviewer_rating_std"):
                # A single-review reviewer has no rating variance to speak of.
                # Zero is the honest value and it coincides with the suspicious
                # case (a reviewer who never varies), so the model sees it
                # alongside beh_is_singleton.
                out["beh_reviewer_rating_std"] = by_reviewer["rating"].transform("std").fillna(0.0).to_numpy()
            if self.wants("beh_reviewer_avg_length"):
                length = work["body"].astype("string").fillna("").str.len().astype("float64")
                out["beh_reviewer_avg_length"] = length.groupby(work["reviewer_id"]).transform("mean").to_numpy()

        if self.wants("beh_days_after_first_review"):
            first_review = work.groupby("product_id", sort=False)["timestamp"].transform("min")
            out["beh_days_after_first_review"] = (
                (work["timestamp"] - first_review).dt.total_seconds() / 86400.0
            ).to_numpy()
        if self.wants("beh_verified_purchase"):
            out["beh_verified_purchase"] = work["verified_purchase"].astype("float64").to_numpy()
        if self.wants("beh_category_breadth"):
            out["beh_category_breadth"] = (
                work.groupby("reviewer_id", sort=False)["product_category"]
                .transform("nunique")
                .astype("float64")
                .to_numpy()
            )
        if self.wants("beh_self_duplicate_ratio"):
            out["beh_self_duplicate_ratio"] = self._self_duplicate_ratio(work)
        if self.wants("beh_helpful_votes_norm"):
            age_days = np.maximum(
                (work["timestamp"].max() - work["timestamp"]).dt.total_seconds() / 86400.0, 1.0
            )
            out["beh_helpful_votes_norm"] = safe_divide(work["helpful_votes"].astype("float64"), age_days)
        return out[self.active]

    def _self_duplicate_ratio(self, work: pd.DataFrame) -> np.ndarray:
        """Fraction of a reviewer's own reviews near-duplicating another of their own.

        A reviewer who recycles their own copy across products is a strong
        signal, and unlike corpus-wide duplication it needs no index — the
        comparison set is one account's history.
        """
        n = len(work)
        out = np.zeros(n, dtype="float64")
        if self.embeddings is None or self.embedding_ids is None:
            raise FeatureInputMissing(
                "behavioural: beh_self_duplicate_ratio needs review embeddings and none were supplied"
            )

        positions = self.embedding_ids.get_indexer(pd.Index(work["review_id"].to_numpy()))
        if (positions < 0).any():
            log.warning("behavioural: %d reviews missing embeddings", int((positions < 0).sum()))

        capped = 0
        for _, rows in work.groupby("reviewer_id", sort=False).indices.items():
            if len(rows) < 2:
                continue
            sel = rows
            if len(sel) > MAX_SELF_COMPARE:
                capped += 1
                sel = sel[:MAX_SELF_COMPARE]
            pos = positions[sel]
            valid = pos >= 0
            if valid.sum() < 2:
                continue
            vectors = self.embeddings[pos[valid]]
            sim = vectors @ vectors.T
            np.fill_diagonal(sim, -1.0)
            has_dupe = (sim >= SELF_DUPLICATE_THRESHOLD).any(axis=1)
            out[np.asarray(sel)[valid]] = has_dupe.mean()

        if capped:
            log.info("behavioural: self-similarity capped at %d reviews for %d reviewers", MAX_SELF_COMPARE, capped)
        return out

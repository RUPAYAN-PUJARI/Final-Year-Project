"""Relational family tests (BUILD_SPEC §7.2.4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import schema
from src.features.base import FeatureInputMissing
from src.features.relational import (
    GRAPH_FEATURES,
    RelationalExtractor,
    build_bipartite,
    duplicate_clusters,
    top_k_neighbours,
)


def _frame(rows: list[dict]) -> pd.DataFrame:
    base = {
        "title": None,
        "body": "an ordinary review body of sufficient length",
        "rating": 5.0,
        "verified_purchase": True,
        "helpful_votes": 0,
        "product_category": "Electronics",
        "source": "fixture",
        "is_synthetic": False,
        "label_weak": 0,
        "timestamp": "2025-01-01",
    }
    out = pd.DataFrame([{**base, **r} for r in rows])
    out["review_id"] = [f"r{i}" for i in range(len(out))]
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return schema.coerce(out)


#: The co-review graph; needs reviewer and product ids but no embeddings.
GRAPH_ONLY = list(GRAPH_FEATURES)


def _unit(vectors: list[list[float]]) -> np.ndarray:
    m = np.array(vectors, dtype="float32")
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


class TestNeighbourSearch:
    def test_top_k_finds_the_identical_vector_first(self) -> None:
        matrix = _unit([[1, 0], [1, 0], [0, 1]])
        sims, idx = top_k_neighbours(matrix, k=2)
        # Row 0's nearest non-self neighbour is row 1, at cosine 1.
        neighbours = {int(i) for i in idx[0]}
        assert 1 in neighbours
        assert sims[0].max() == pytest.approx(1.0, abs=1e-5)

    def test_k_is_clamped_to_corpus_size(self) -> None:
        matrix = _unit([[1, 0], [0, 1]])
        sims, idx = top_k_neighbours(matrix, k=50)
        assert idx.shape[1] <= 2

    def test_orthogonal_vectors_have_zero_similarity(self) -> None:
        matrix = _unit([[1, 0], [0, 1]])
        sims, idx = top_k_neighbours(matrix, k=1)
        off_self = sims[idx != np.arange(2)[:, None]]
        assert np.allclose(off_self, 0.0, atol=1e-5)


class TestDuplicateClusters:
    def test_identical_texts_form_one_cluster(self) -> None:
        matrix = _unit([[1, 0], [1, 0], [1, 0], [0, 1]])
        sims, idx = top_k_neighbours(matrix, k=3)
        self_mask = idx == np.arange(4)[:, None]
        sizes = duplicate_clusters(np.where(self_mask, -1.0, sims), idx, threshold=0.9)
        assert sizes[:3].tolist() == [3.0, 3.0, 3.0]
        assert sizes[3] == 1.0

    def test_no_duplicates_gives_singleton_clusters(self) -> None:
        matrix = _unit([[1, 0], [0, 1]])
        sims, idx = top_k_neighbours(matrix, k=1)
        sizes = duplicate_clusters(sims, idx, threshold=0.9)
        assert sizes.tolist() == [1.0, 1.0]


class TestBipartite:
    def test_incidence_is_binary_even_with_repeat_reviews(self) -> None:
        df = _frame(
            [
                {"reviewer_id": "a", "product_id": "p1"},
                {"reviewer_id": "a", "product_id": "p1"},
                {"reviewer_id": "a", "product_id": "p2"},
                {"reviewer_id": "b", "product_id": "p1"},
            ]
        )
        incidence, reviewers, products = build_bipartite(df)
        assert incidence.shape == (2, 2)
        assert set(np.unique(incidence.data)) == {1.0}
        assert incidence[reviewers.get_loc("a")].sum() == 2


class TestGraphFeatures:
    @pytest.fixture
    def ring_corpus(self) -> pd.DataFrame:
        """Three ring members hitting the same four products, plus lone reviewers."""
        rows = []
        for member in ("ring1", "ring2", "ring3"):
            for product in ("t1", "t2", "t3", "t4"):
                rows.append({"reviewer_id": member, "product_id": product})
        for i in range(30):
            rows.append({"reviewer_id": f"solo{i}", "product_id": f"t{i % 4 + 1}"})
        return _frame(rows)

    def test_coreview_group_captures_the_ring(self, offline_cfg, ring_corpus) -> None:
        out = RelationalExtractor(offline_cfg, features=GRAPH_ONLY).fit_transform(ring_corpus)
        group = out["rel_coreview_group_size"].to_numpy()
        ring_rows = ring_corpus["reviewer_id"].str.startswith("ring").to_numpy()
        assert group[ring_rows].min() == 3.0
        assert group[~ring_rows].max() == 1.0

    def test_jaccard_is_one_for_identical_product_sets(self, offline_cfg, ring_corpus) -> None:
        out = RelationalExtractor(offline_cfg, features=GRAPH_ONLY).fit_transform(ring_corpus)
        ring_rows = ring_corpus["reviewer_id"].str.startswith("ring").to_numpy()
        assert out["rel_reviewer_jaccard_max"].to_numpy()[ring_rows].min() == pytest.approx(1.0)

    def test_clustering_coefficient_is_one_inside_a_triangle(self, offline_cfg, ring_corpus) -> None:
        out = RelationalExtractor(offline_cfg, features=GRAPH_ONLY).fit_transform(ring_corpus)
        ring_rows = ring_corpus["reviewer_id"].str.startswith("ring").to_numpy()
        assert out["rel_clustering_coef"].to_numpy()[ring_rows].min() == pytest.approx(1.0)

    def test_degrees(self, offline_cfg, ring_corpus) -> None:
        out = RelationalExtractor(offline_cfg, features=GRAPH_ONLY).fit_transform(ring_corpus)
        ring_rows = ring_corpus["reviewer_id"].str.startswith("ring").to_numpy()
        assert out["rel_reviewer_degree"].to_numpy()[ring_rows].min() == 4.0
        assert out["rel_product_degree"].min() >= 3.0

    def test_solo_reviewers_are_not_grouped(self, offline_cfg) -> None:
        """Sharing one popular product must not put strangers in a group."""
        rows = [{"reviewer_id": f"u{i}", "product_id": "popular"} for i in range(50)]
        out = RelationalExtractor(offline_cfg, features=GRAPH_ONLY).fit_transform(_frame(rows))
        assert out["rel_coreview_group_size"].max() == 1.0

    def test_projection_cap_is_respected(self, offline_cfg, ring_corpus) -> None:
        offline_cfg.relational.max_graph_nodes = 2
        out = RelationalExtractor(offline_cfg, features=GRAPH_ONLY).fit_transform(ring_corpus)
        assert np.isfinite(out.to_numpy()).all()

    def test_similarity_without_embeddings_is_refused(self, offline_cfg, ring_corpus) -> None:
        """It used to be imputed to a constant; a constant is not a measurement."""
        with pytest.raises(FeatureInputMissing, match="embeddings"):
            RelationalExtractor(offline_cfg, features=["rel_max_cosine"]).fit_transform(ring_corpus)

    def test_similarity_features_flag_near_duplicate_ring_text(self, offline_cfg) -> None:
        rows = [{"reviewer_id": f"ring{i}", "product_id": "t1"} for i in range(4)]
        rows += [{"reviewer_id": f"solo{i}", "product_id": "t1"} for i in range(4)]
        df = _frame(rows)
        # Four identical vectors, then four mutually distant ones. Keep the
        # distinct vectors well under the 0.9 threshold or they cluster too.
        embeddings = _unit([[1, 0]] * 4 + [[0, 1], [0.7, 0.7], [-1, 0], [-0.7, 0.7]])
        ids = pd.Index(df["review_id"].to_numpy(), name="review_id")

        out = RelationalExtractor(offline_cfg, embeddings=embeddings, embedding_ids=ids).fit_transform(df)
        assert out["rel_max_cosine"].iloc[:4].min() == pytest.approx(1.0, abs=1e-5)
        assert out["rel_dup_cluster_size"].iloc[:4].tolist() == [4.0, 4.0, 4.0, 4.0]
        assert out["rel_dup_cluster_size"].iloc[4] == 1.0


# ---------------------------------------------------------------------------
# Sentence reuse
# ---------------------------------------------------------------------------

SENTENCE_FEATURES = ["rel_sentence_reuse", "rel_sentence_spread"]

BANK = [
    "It integrated easily with the rest of my setup.",
    "Setup took only a few minutes and the app worked as expected.",
    "It connects reliably and hasn't dropped a connection so far.",
    "The device handles everyday use without any trouble.",
    "My household uses it almost every day.",
    "It exceeded my expectations for something in this price range.",
]


def _templated(n: int, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    return [" ".join(rng.choice(BANK, size=4, replace=False)) for _ in range(n)]


def _original(n: int) -> list[str]:
    return [
        f"Bought unit {i} for the spare room in March. "
        f"The hinge on mine squeaked after {i + 2} weeks, and support replaced it."
        for i in range(n)
    ]


class TestSentenceReuse:
    """Recombined boilerplate: the pattern whole-review similarity cannot see.

    A review assembled from four sentences of four other reviews is only about
    0.9 similar to each of them, which genuine reviews reach too, so
    `rel_max_cosine` scores the synthetic storefronts as ordinary. Counting
    reused sentences separates them outright.
    """

    def corpus(self, bodies: list[str]) -> pd.DataFrame:
        return _frame([{"reviewer_id": f"u{i}", "product_id": "p", "body": b} for i, b in enumerate(bodies)])

    def test_template_reviews_are_fully_reused_and_originals_are_not(self, offline_cfg) -> None:
        df = self.corpus(_templated(20) + _original(20))
        out = RelationalExtractor(offline_cfg, features=SENTENCE_FEATURES).fit_transform(df)
        assert out["rel_sentence_reuse"].iloc[:20].min() == 1.0
        assert out["rel_sentence_reuse"].iloc[20:].max() == 0.0

    def test_spread_grows_with_how_many_reviews_share_a_sentence(self, offline_cfg) -> None:
        """One shared sentence between two reviews is coincidence; the same
        sentence in forty is a template."""
        pair = [f"{BANK[0]} First is unique to the pair here.", f"{BANK[0]} Second is also its own line."]
        df = self.corpus(pair + _templated(40) + _original(10))
        out = RelationalExtractor(offline_cfg, features=SENTENCE_FEATURES).fit_transform(df)
        assert out["rel_sentence_spread"].iloc[2:42].min() > out["rel_sentence_spread"].iloc[:2].max()

    def test_needs_neither_embeddings_nor_reviewer_ids(self, offline_cfg) -> None:
        """So it serves text-only corpora, which lack the graph features."""
        from src.features.plan import requirement_table

        table = requirement_table()
        for feature in SENTENCE_FEATURES:
            family, fields = table[feature]
            assert family == "relational"
            assert fields <= {"body"}, f"{feature} demands {fields}"

        df = self.corpus(_templated(10) + _original(10)).drop(columns=["reviewer_id"])
        out = RelationalExtractor(offline_cfg, features=SENTENCE_FEATURES).fit_transform(df)
        assert out["rel_sentence_reuse"].notna().all()

    def test_stock_phrases_are_not_measured_and_are_imputed_openly(self, offline_cfg) -> None:
        """"Great product." is how thousands of genuine reviews read. A review
        of nothing but stock phrases is unmeasured, imputed with the training
        median, and the imputation is recorded — never silently zeroed."""
        df = self.corpus(["Great product.", "Love it!"] + _original(20))
        extractor = RelationalExtractor(offline_cfg, features=SENTENCE_FEATURES)
        out = extractor.fit_transform(df)
        assert out.notna().all().all()
        assert extractor.imputed_counts_["rel_sentence_reuse"] >= 2
        assert "rel_sentence_reuse" in extractor.imputation_

    def test_one_review_listed_twice_is_not_recombination(self, offline_cfg) -> None:
        """Found on the Datafiniti export, which lists a review once per product
        variant: 28% of its reviews are exact copies. Counted per review, every
        copy "reused" all its sentences and 28.5% of a genuine corpus was
        distrusted. Exact copying is what `rel_max_cosine` measures; this
        measures recombination, so it counts distinct texts."""
        twin = "Bought this for my daughter and she uses it daily. The battery easily lasts a whole weekend trip."
        df = self.corpus([twin, twin, twin] + _original(20))
        out = RelationalExtractor(offline_cfg, features=SENTENCE_FEATURES).fit_transform(df)
        assert out["rel_sentence_reuse"].iloc[:3].max() == 0.0
        assert out["rel_sentence_spread"].iloc[:3].max() == 0.0

    def test_a_template_review_with_a_twin_is_still_recombination(self, offline_cfg) -> None:
        bodies = _templated(20)
        df = self.corpus(bodies + [bodies[0]] + _original(10))
        out = RelationalExtractor(offline_cfg, features=SENTENCE_FEATURES).fit_transform(df)
        assert out["rel_sentence_reuse"].iloc[:21].min() == 1.0

    def test_case_and_spacing_do_not_make_a_copy_look_original(self, offline_cfg) -> None:
        """A copy re-cased is still a copy, so it collapses with its twin too."""
        twin = "Bought this for my daughter and she uses it daily. The battery easily lasts a whole weekend trip."
        df = self.corpus([twin, twin.upper().replace(" ", "  ")] + _original(10))
        out = RelationalExtractor(offline_cfg, features=["rel_sentence_reuse"]).fit_transform(df)
        assert out["rel_sentence_reuse"].iloc[:2].max() == 0.0

    def test_the_run_diagnostic_reads_the_same_measure(self, offline_cfg) -> None:
        """The feature the model learns from and the warning the verdict shows
        must agree, so they are one function."""
        from src.runs.analysis import sentence_reuse

        bodies = _templated(15) + _original(15)
        df = self.corpus(bodies)
        feature = RelationalExtractor(offline_cfg, features=["rel_sentence_reuse"]).fit_transform(df)
        assert np.allclose(feature["rel_sentence_reuse"].to_numpy(), sentence_reuse(pd.Series(bodies)).to_numpy())

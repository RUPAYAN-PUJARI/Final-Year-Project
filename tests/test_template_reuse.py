"""Template-assembled corpora must be named as such, not scored as genuine.

Found on the synthetic storefronts: 411 reviews built from 44 distinct
sentences, every review a recombination of sentences used elsewhere, and more
than half of them weighted w >= 0.99. The credibility model penalises
near-verbatim copies, but a review stitched from four sentences out of four
other reviews is only ~0.9 similar to any one of them, which is ordinary for
genuine reviews too. Whole-review similarity cannot see recombination; counting
reused sentences can.

Measured across the shipped corpora, genuine text keeps 92-99% of its
sentences distinct and 0-5% of multi-sentence reviews fully reused; the
templated ones sit at 1-3% and 100%. The thresholds here sit far from both.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.runs.analysis import TEMPLATE_MIN_REVIEWS, sentence_reuse, template_reuse

POOL = [
    "It integrated easily with the rest of my setup.",
    "Setup took only a few minutes and the app worked as expected.",
    "It connects reliably and hasn't dropped a connection so far.",
    "The device handles everyday use without any trouble.",
    "My household uses it almost every day.",
    "It exceeded my expectations for something in this price range.",
]


def templated(n: int, seed: int = 0) -> pd.Series:
    """Reviews built the way the storefronts build them: four pool sentences."""
    rng = np.random.default_rng(seed)
    return pd.Series([" ".join(rng.choice(POOL, size=4, replace=False)) for _ in range(n)])


def natural(n: int) -> pd.Series:
    """Reviews whose sentences are each written once."""
    return pd.Series(
        [
            f"Bought unit number {i} for the spare room in March. "
            f"The left hinge on mine squeaked after week {i % 7 + 2}, which support replaced."
            for i in range(n)
        ]
    )


class TestPerReview:
    def test_a_review_made_only_of_shared_sentences_scores_one(self) -> None:
        bodies = pd.Series([f"{POOL[0]} {POOL[1]}", f"{POOL[1]} {POOL[0]}"])
        assert list(sentence_reuse(bodies)) == [1.0, 1.0]

    def test_a_review_of_its_own_sentences_scores_zero(self) -> None:
        bodies = pd.Series([f"{POOL[0]} {POOL[1]}", "Nothing like the others at all here. Entirely separate words too."])
        assert sentence_reuse(bodies).iloc[1] == 0.0

    def test_partial_reuse_is_the_share_of_sentences_reused(self) -> None:
        bodies = pd.Series([
            f"{POOL[0]} {POOL[1]}",
            f"{POOL[0]} A sentence nobody else has written anywhere.",
        ])
        assert sentence_reuse(bodies).iloc[1] == pytest.approx(0.5)

    def test_a_sentence_repeated_inside_one_review_is_not_reuse(self) -> None:
        """Repeating yourself is not copying someone else."""
        bodies = pd.Series([f"{POOL[0]} {POOL[0]}", "Something else entirely, written once only."])
        assert sentence_reuse(bodies).iloc[0] == 0.0

    def test_stock_phrases_are_not_counted(self) -> None:
        """"Great product." is how thousands of genuine reviews start.

        A review made only of stock phrases is left unmeasured rather than
        called reused, so a corpus of short genuine reviews cannot trip it.
        """
        bodies = pd.Series(["Great product.", "Great product.", "Love it!"])
        assert sentence_reuse(bodies).isna().all()

    def test_case_and_spacing_do_not_hide_reuse(self) -> None:
        """Two different reviews sharing one sentence, written differently."""
        bodies = pd.Series([f"{POOL[0]} {POOL[1]}", f"{POOL[0].upper().replace(' ', '  ')} {POOL[2]}"])
        assert list(sentence_reuse(bodies)) == [0.5, 0.5]

    def test_an_exact_copy_is_not_template_reuse(self) -> None:
        """The same review listed twice is one text, not a recombination."""
        bodies = pd.Series([f"{POOL[0]} {POOL[1]}"] * 2 + ["Something else entirely, written only once here."])
        assert list(sentence_reuse(bodies)) == [0.0, 0.0, 0.0]

    def test_the_result_is_aligned_to_the_input(self) -> None:
        bodies = pd.Series([POOL[0], POOL[0]], index=["r9", "r3"])
        assert list(sentence_reuse(bodies).index) == ["r9", "r3"]


class TestCorpus:
    def test_a_templated_corpus_is_named(self) -> None:
        out = template_reuse(pd.DataFrame({"body": templated(200)}))
        assert out["warning"] is not None
        assert out["fully_reused_share"] == pytest.approx(1.0)
        assert out["distinct_sentences"] == len(POOL)

    def test_a_natural_corpus_raises_nothing(self) -> None:
        out = template_reuse(pd.DataFrame({"body": natural(200)}))
        assert out["warning"] is None
        assert out["fully_reused_share"] == pytest.approx(0.0)

    def test_a_little_contamination_does_not_condemn_a_corpus(self) -> None:
        """Ten templated reviews in two hundred genuine ones is a finding about
        ten reviews, not about the corpus."""
        bodies = pd.concat([natural(190), templated(10)], ignore_index=True)
        assert template_reuse(pd.DataFrame({"body": bodies}))["warning"] is None

    def test_too_few_reviews_to_judge_says_nothing(self) -> None:
        out = template_reuse(pd.DataFrame({"body": templated(TEMPLATE_MIN_REVIEWS - 1)}))
        assert out["warning"] is None
        assert out["reviews_measured"] == TEMPLATE_MIN_REVIEWS - 1

    def test_a_corpus_of_one_line_reviews_abstains(self) -> None:
        """Flipkart-style corpora have no multi-sentence reviews to measure."""
        out = template_reuse(pd.DataFrame({"body": ["Nice product, works well"] * 300}))
        assert out["fully_reused_share"] is None
        assert out["warning"] is None

    def test_the_most_reused_sentences_are_listed(self) -> None:
        out = template_reuse(pd.DataFrame({"body": templated(120)}))
        top = out["top"]
        assert 1 <= len(top) <= 5
        assert top[0]["reviews"] >= top[-1]["reviews"]
        assert top[0]["sentence"] in POOL

    def test_the_warning_says_what_it_means_for_the_weights(self) -> None:
        """A warning that only reports a statistic leaves the reader to guess
        whether the per-review weights still mean anything."""
        warning = template_reuse(pd.DataFrame({"body": templated(200)}))["warning"]
        assert "weights" in warning.lower()

    def test_an_empty_frame_is_not_an_error(self) -> None:
        out = template_reuse(pd.DataFrame({"body": pd.Series([], dtype=str)}))
        assert out["warning"] is None and out["reviews_measured"] == 0


class TestStoredRuns:
    """Runs taken before this existed must gain it without being re-scored."""

    def frame(self, bodies: pd.Series) -> pd.DataFrame:
        n = len(bodies)
        return pd.DataFrame({
            "review_id": [f"r{i}" for i in range(n)],
            "product_id": "p", "reviewer_id": [f"u{i}" for i in range(n)],
            "rating": 4.0, "title": None, "body": bodies,
            "timestamp": pd.NaT, "verified_purchase": None, "helpful_votes": None,
            "s": 0.5, "p_manipulated": 0.1, "w": np.linspace(0.1, 0.99, n),
        })

    def test_an_old_run_gains_the_column_and_the_finding(self) -> None:
        from src.runs.analysis import with_reuse

        report, scored = with_reuse({"verdict": {}}, self.frame(templated(60)))
        assert "sentence_reuse" in scored.columns
        assert report["template"]["warning"] is not None

    def test_a_run_that_already_has_it_is_left_alone(self) -> None:
        from src.runs.analysis import with_reuse

        stored = {"template": {"warning": None, "marker": True}}
        report, _ = with_reuse(stored, self.frame(templated(60)))
        assert report["template"].get("marker") is True

    def test_every_review_row_reports_its_reuse(self) -> None:
        from src.runs.analysis import review_page, with_reuse

        _, scored = with_reuse({}, self.frame(templated(60)))
        page = review_page(scored, page=1, size=10, sort="w", descending=False, max_weight=None)
        assert all(item["sentence_reuse"] == 1.0 for item in page["items"])

    def test_reviews_can_be_sorted_by_reuse(self) -> None:
        from src.runs.analysis import review_page, with_reuse

        bodies = pd.concat([natural(40), templated(40)], ignore_index=True)
        _, scored = with_reuse({}, self.frame(bodies))
        page = review_page(scored, page=1, size=5, sort="sentence_reuse", descending=True, max_weight=None)
        assert page["sort"] == "sentence_reuse"
        assert page["items"][0]["sentence_reuse"] == 1.0


class TestExports:
    """A warning shown only on screen is lost the moment the report is exported."""

    def report(self, template_warning: str | None, domain_warning: str | None = None) -> dict:
        return {
            "run": {"run_id": "run-x", "seed": 42},
            "dataset": {"display_name": "D", "slice_label": "All", "licence": "L",
                        "licence_source": "S", "citation": "C"},
            "load": {"sample_size": 3, "sample_size_requested": None},
            "instrument": {"id": "inst"},
            "plan": {"id": "p", "active": [], "tier": {"level": "high", "reason": "r"}, "families": {}},
            "verdict": {"naive": 0.5, "trust_weighted": 0.4, "manipulation_index": 0.1,
                        "manipulation_exposure": 0.2, "delta_ci": None, "n": 3},
            "caption": "caption",
            "domain": {"warning": domain_warning},
            "template": {"warning": template_warning},
        }

    def test_the_csv_carries_every_warning(self) -> None:
        from src.runs.export import to_csv

        scored = TestStoredRuns().frame(templated(3))
        text = to_csv(self.report("assembled from templates", "reading unfamiliar language"), scored)
        assert "# WARNING: assembled from templates" in text
        assert "# WARNING: reading unfamiliar language" in text

    def test_the_csv_has_a_reuse_column(self) -> None:
        from src.runs.export import to_csv

        text = to_csv(self.report(None), TestStoredRuns().frame(templated(3)))
        header = next(line for line in text.splitlines() if not line.startswith("#"))
        assert "sentence_reuse" in header.split(",")

    def test_no_warning_means_no_warning_line(self) -> None:
        from src.runs.export import to_csv

        assert "WARNING" not in to_csv(self.report(None), TestStoredRuns().frame(natural(3)))

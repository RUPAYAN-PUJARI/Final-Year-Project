"""Linguistic family tests (BUILD_SPEC §7.2.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import schema
from src.features.base import FeatureInputMissing
from src.features.linguistic import (
    FEATURES,
    LinguisticExtractor,
    count_syllables,
    flesch_reading_ease,
)


def _frame(bodies: list[str], ratings: list[float] | None = None) -> pd.DataFrame:
    n = len(bodies)
    return schema.coerce(
        pd.DataFrame(
            {
                "review_id": [f"r{i}" for i in range(n)],
                "product_id": ["p0"] * n,
                "reviewer_id": [f"u{i}" for i in range(n)],
                "rating": ratings or [4.0] * n,
                "body": bodies,
                "title": [None] * n,
                "timestamp": pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC"),
                "source": ["fixture"] * n,
                "is_synthetic": [False] * n,
                "helpful_votes": [0] * n,
            }
        )
    )


#: Features computed from the text and rating alone, with no model behind them.
SURFACE = [f for f in FEATURES if f not in {"ling_perplexity", "ling_burstiness", "ling_rating_text_mismatch"}]
MISMATCH = SURFACE + ["ling_rating_text_mismatch"]
PERPLEXITY = ["ling_perplexity", "ling_burstiness"]


@pytest.fixture
def extractor(offline_cfg) -> LinguisticExtractor:
    return LinguisticExtractor(offline_cfg, features=SURFACE)


class TestSurfaceFeatures:
    def test_length_and_type_token_ratio(self, extractor) -> None:
        df = _frame(["one two three four", "same same same same"])
        out = extractor.fit_transform(df)
        assert out["ling_length_tokens"].tolist() == [4.0, 4.0]
        assert out["ling_type_token_ratio"].iloc[0] == 1.0
        assert out["ling_type_token_ratio"].iloc[1] == pytest.approx(0.25)

    def test_first_person_ratio(self, extractor) -> None:
        out = extractor.fit_transform(_frame(["I bought my own unit", "The unit arrived broken"]))
        assert out["ling_first_person_ratio"].iloc[0] > out["ling_first_person_ratio"].iloc[1]
        assert out["ling_first_person_ratio"].iloc[1] == 0.0

    def test_caps_and_exclamations(self, extractor) -> None:
        out = extractor.fit_transform(_frame(["AMAZING PRODUCT wow!!!", "a quiet measured review."]))
        assert out["ling_caps_ratio"].iloc[0] > 0
        assert out["ling_caps_ratio"].iloc[1] == 0.0
        assert out["ling_exclamation_ratio"].iloc[0] > out["ling_exclamation_ratio"].iloc[1]

    def test_average_sentence_length(self, extractor) -> None:
        out = extractor.fit_transform(_frame(["One two. Three four. Five six.", "one two three four five six"]))
        assert out["ling_avg_sentence_len"].iloc[0] == pytest.approx(2.0)
        assert out["ling_avg_sentence_len"].iloc[1] == pytest.approx(6.0)

    def test_specificity_rewards_particulars(self, extractor) -> None:
        """The core Ott et al. premise: fabricated copy drifts to generic affect."""
        specific = "Ran 14 hours at 60 percent volume before the battery hit 20 percent."
        generic = "The quality is outstanding and the value is excellent overall."
        out = extractor.fit_transform(_frame([specific, generic]))
        assert out["ling_specificity"].iloc[0] > out["ling_specificity"].iloc[1]

    def test_superlative_density(self, extractor) -> None:
        out = extractor.fit_transform(
            _frame(["The best and finest and greatest purchase", "It arrived on a Tuesday and works"])
        )
        assert out["ling_superlative_density"].iloc[0] > out["ling_superlative_density"].iloc[1]

    def test_readability_is_finite_for_normal_text(self, extractor) -> None:
        out = extractor.fit_transform(_frame(["The cable is short but it works fine for my desk."]))
        assert np.isfinite(out["ling_readability"].iloc[0])


class TestRatingTextMismatch:
    def test_mismatch_is_zero_when_polarity_matches_rating(self, offline_cfg) -> None:
        df = _frame(["Loved it", "Hated it"], ratings=[5.0, 1.0])
        sentiment = pd.DataFrame({"review_id": ["r0", "r1"], "s": [1.0, -1.0]})
        out = LinguisticExtractor(offline_cfg, sentiment=sentiment, features=MISMATCH).fit_transform(df)
        assert out["ling_rating_text_mismatch"].tolist() == pytest.approx([0.0, 0.0])

    def test_mismatch_is_large_for_a_five_star_pan(self, offline_cfg) -> None:
        df = _frame(["This is genuinely terrible"], ratings=[5.0])
        sentiment = pd.DataFrame({"review_id": ["r0"], "s": [-1.0]})
        out = LinguisticExtractor(offline_cfg, sentiment=sentiment, features=MISMATCH).fit_transform(df)
        assert out["ling_rating_text_mismatch"].iloc[0] == pytest.approx(2.0)

    def test_missing_sentiment_is_refused(self, offline_cfg) -> None:
        """It used to be imputed to a constant; a constant is not a measurement."""
        ext = LinguisticExtractor(offline_cfg, features=MISMATCH)
        with pytest.raises(FeatureInputMissing, match="sentiment"):
            ext.fit_transform(_frame(["Some ordinary review text here"]))


class TestPerplexity:
    @staticmethod
    def _cache(bodies: list[str], perplexity: list[float], burstiness: list[float]) -> pd.DataFrame:
        from src.features.perplexity import KEY, text_keys

        return pd.DataFrame(
            {
                KEY: text_keys(pd.Series(bodies)).to_numpy(),
                "ling_perplexity": perplexity,
                "ling_burstiness": burstiness,
            }
        ).set_index(KEY)

    def test_cache_values_are_used_when_present(self, offline_cfg) -> None:
        bodies = ["First review body here", "Second review body here"]
        cache = self._cache(bodies, [3.5, 9.0], [0.2, 0.8])
        out = LinguisticExtractor(offline_cfg, perplexity_cache=cache, features=PERPLEXITY).fit_transform(_frame(bodies))
        assert out["ling_perplexity"].tolist() == [3.5, 9.0]
        assert out["ling_burstiness"].tolist() == [0.2, 0.8]

    def test_individual_cache_misses_are_imputed(self, offline_cfg) -> None:
        df = _frame(["First body text", "Second body text", "Third body text"])
        cache = self._cache(["First body text"], [4.0], [0.5])
        ext = LinguisticExtractor(offline_cfg, perplexity_cache=cache, features=PERPLEXITY)
        out = ext.fit_transform(df)
        assert np.isfinite(out.to_numpy()).all()
        assert ext.imputed_counts_["ling_perplexity"] == 2

    def test_an_empty_cache_is_refused_rather_than_imputed_wholesale(self, offline_cfg) -> None:
        ext = LinguisticExtractor(offline_cfg, perplexity_cache=self._cache([], [], []), features=PERPLEXITY)
        with pytest.raises(FeatureInputMissing, match="perplexity"):
            ext.fit_transform(_frame(["Any body text at all"]))


class TestHelpers:
    @pytest.mark.parametrize(
        "word,expected", [("cat", 1), ("running", 2), ("battery", 3), ("the", 1), ("", 0)]
    )
    def test_syllable_counting(self, word: str, expected: int) -> None:
        assert count_syllables(word) == expected

    def test_flesch_is_higher_for_simpler_text(self) -> None:
        simple = flesch_reading_ease(n_words=10, n_sentences=2, n_syllables=12)
        complex_ = flesch_reading_ease(n_words=40, n_sentences=1, n_syllables=100)
        assert simple > complex_

    def test_flesch_guards_division_by_zero(self) -> None:
        assert np.isnan(flesch_reading_ease(0, 0, 0))


def test_pos_backends_agree_on_direction(offline_cfg) -> None:
    """The heuristic fallback must rank superlative density the same way spaCy does."""
    df = _frame(["Simply the best and finest product", "It arrived Tuesday and fits the shelf"])

    spacy_ext = LinguisticExtractor(offline_cfg, features=SURFACE)
    heuristic = LinguisticExtractor(offline_cfg, features=SURFACE)
    heuristic.pos_backend = "heuristic"

    a = spacy_ext.fit_transform(df)["ling_superlative_density"]
    b = heuristic.fit_transform(df)["ling_superlative_density"]
    assert (a.iloc[0] > a.iloc[1]) == (b.iloc[0] > b.iloc[1])

"""Narration tests (BUILD_SPEC §7.6, §12.6).

The voice matters as much as the ranking here. A reason string that accuses
somebody is a legal exposure; a reason string that states an observation is an
audit trail. These tests hold that line.
"""

from __future__ import annotations

import pytest

from src.explain.narrate import AGAINST, FOR, Reason, _duration, disclaimer, narrate, summarise

#: Words that would turn an observation into an accusation.
FORBIDDEN = (
    "fake", "fraud", "fraudulent", "fraudster", "scam", "scammer", "liar", "lying",
    "dishonest", "paid shill", "guilty", "criminal", "bot account",
)


class TestVoice:
    def test_no_template_accuses_anyone(self) -> None:
        """Guardrail §12.6 — the system reports likelihood, never a finding."""
        samples: list[str] = []
        for table in (AGAINST, FOR):
            for renderer in table.values():
                for probe in (0.0, 0.001, 0.05, 0.4, 0.5, 0.9, 1.0, 3.0, 14.0, 100.0, 30000.0):
                    text = renderer(probe)
                    if text:
                        samples.append(text)

        assert samples, "no template rendered anything — the probes are wrong"
        for text in samples:
            lowered = text.lower()
            for word in FORBIDDEN:
                assert word not in lowered, f"accusatory language in template output: {text!r}"

    def test_reason_strings_are_sentences_not_debug_output(self) -> None:
        for table in (AGAINST, FOR):
            for feature, renderer in table.items():
                text = renderer(0.99) or renderer(0.0) or renderer(14.0)
                if not text:
                    continue
                # A leading numeral is fine — "99% of this reviewer's ratings…"
                # reads as prose. A leading lowercase word does not.
                assert text[0].isupper() or text[0].isdigit(), (
                    f"{feature}: reason should open like a sentence, got {text!r}"
                )
                assert "_" not in text, f"{feature}: raw feature name leaked into the reason"
                assert len(text.split()) >= 3, f"{feature}: reason is too terse to read"

    def test_disclaimer_states_the_limitation(self) -> None:
        text = disclaimer().lower()
        assert "not findings of fraud" in text
        assert "does not establish" in text


class TestNarration:
    def test_top_contributions_become_reasons(self) -> None:
        features = {
            "beh_reviewer_max_per_day": 14.0,
            "beh_verified_purchase": 0.0,
            "rel_max_cosine": 0.97,
            "ling_length_tokens": 60.0,
        }
        shap = {
            "beh_reviewer_max_per_day": 0.31,
            "rel_max_cosine": 0.22,
            "beh_verified_purchase": 0.15,
            "ling_length_tokens": 0.01,
        }
        reasons = narrate(features, shap, top_k=3, include_supporting=False)

        assert len(reasons) == 3
        assert "14 reviews in a single day" in reasons[0].text
        assert all(r.direction == "reduces credibility" for r in reasons)
        # Strongest contribution first.
        assert reasons[0].shap_value >= reasons[1].shap_value

    def test_negative_shap_produces_supporting_reasons(self) -> None:
        features = {"beh_verified_purchase": 1.0, "rel_max_cosine": 0.2}
        shap = {"beh_verified_purchase": -0.4, "rel_max_cosine": -0.2}
        reasons = narrate(features, shap, top_k=3)

        assert reasons
        assert all(r.direction == "supports credibility" for r in reasons)
        assert any("verified" in r.text.lower() for r in reasons)

    def test_a_feature_with_no_honest_statement_stays_silent(self) -> None:
        """A value that does not support a sentence must not get an invented one."""
        # Two reviews in a day is unremarkable; the template declines below 3.
        reasons = narrate(
            {"beh_reviewer_max_per_day": 2.0}, {"beh_reviewer_max_per_day": 0.9}, top_k=3
        )
        assert all("2 reviews in a single day" not in r.text for r in reasons)

    def test_features_absent_from_the_row_are_skipped(self) -> None:
        reasons = narrate({}, {"beh_reviewer_max_per_day": 0.9}, top_k=3)
        assert reasons == []

    def test_unknown_feature_names_do_not_crash(self) -> None:
        reasons = narrate({"brand_new_feature": 1.0}, {"brand_new_feature": 0.8}, top_k=3)
        assert reasons == []

    @pytest.mark.parametrize(
        "minutes,expected",
        [(5.0, "5 minutes"), (1.0, "1 minute"), (180.0, "3 hours"), (4320.0, "3 days")],
    )
    def test_durations_read_naturally(self, minutes: float, expected: str) -> None:
        """Singular/plural and unit choice, so no reason ever says "1 minutes"."""
        assert _duration(minutes) == expected

    def test_inter_arrival_reason_only_fires_for_short_gaps(self) -> None:
        assert "5 minutes" in (AGAINST["tmp_reviewer_min_iat"](5.0) or "")
        # Half a day between posts is ordinary; no observation to report.
        assert AGAINST["tmp_reviewer_min_iat"](4320.0) is None


class TestSummary:
    def test_summary_leads_with_the_strongest_signal(self) -> None:
        reasons = [
            Reason("beh_reviewer_max_per_day", 14.0, 0.3, "Reviewer posted 14 reviews in a single day", "reduces credibility"),
            Reason("rel_max_cosine", 0.97, 0.2, "Text is 97% similar to another review in the corpus", "reduces credibility"),
        ]
        text = summarise(reasons, 0.12)
        assert "0.12" in text
        assert "14 reviews" in text
        assert "1 other signal" in text

    def test_summary_when_nothing_stands_out(self) -> None:
        text = summarise([], 0.91)
        assert "0.91" in text
        assert "stands out" in text

    def test_single_reason_summary_has_no_trailing_count(self) -> None:
        reasons = [Reason("beh_verified_purchase", 0.0, 0.4, "Purchase was not verified", "reduces credibility")]
        text = summarise(reasons, 0.4)
        assert "other signal" not in text

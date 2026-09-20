"""Data contract and normalisation tests (BUILD_SPEC §5 as reshaped by SPEC_v3 §2.1)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data import schema
from src.data.normalise import clean_text, normalise, token_count


def test_fixture_satisfies_contract(corpus: pd.DataFrame) -> None:
    schema.validate(corpus)


def test_fixture_has_expected_shape(corpus: pd.DataFrame) -> None:
    assert len(corpus) == 200
    assert corpus["reviewer_id"].nunique() > 1
    assert corpus["product_id"].nunique() > 1
    # Both classes must be present or every model test below is vacuous.
    assert set(corpus["label_weak"].dropna().unique()) == {0, 1}


def test_dtypes_match_contract(corpus: pd.DataFrame) -> None:
    for col, dtype in schema.COLUMNS.items():
        assert str(corpus[col].dtype) == dtype, f"{col}: {corpus[col].dtype} != {dtype}"


def test_timestamp_is_timezone_aware_utc(corpus: pd.DataFrame) -> None:
    assert isinstance(corpus["timestamp"].dtype, pd.DatetimeTZDtype)
    assert str(corpus["timestamp"].dt.tz) == "UTC"


@pytest.mark.parametrize("column", schema.ALWAYS_REQUIRED)
def test_null_in_an_always_required_field_is_rejected(corpus: pd.DataFrame, column: str) -> None:
    broken = corpus.copy()
    broken.loc[broken.index[:3], column] = None
    with pytest.raises(schema.SchemaError) as exc:
        schema.validate(broken)
    assert column in str(exc.value)


@pytest.mark.parametrize("column", ["reviewer_id", "timestamp", "product_id"])
def test_a_partially_null_governed_field_is_rejected(corpus: pd.DataFrame, column: str) -> None:
    """Loaders must drop or declare, never leave a column half-filled."""
    broken = corpus.copy()
    broken.loc[broken.index[:3], column] = None
    with pytest.raises(schema.SchemaError, match="all-or-nothing"):
        schema.validate(broken)


def test_duplicate_review_id_is_rejected(corpus: pd.DataFrame) -> None:
    broken = pd.concat([corpus, corpus.head(1)], ignore_index=True)
    with pytest.raises(schema.SchemaError, match="review_id"):
        schema.validate(broken)


def test_rating_out_of_range_is_rejected(corpus: pd.DataFrame) -> None:
    broken = corpus.copy()
    broken.loc[broken.index[0], "rating"] = 9.0
    with pytest.raises(schema.SchemaError, match="rating"):
        schema.validate(broken)


def test_coerce_leaves_absent_fields_null_rather_than_defaulted() -> None:
    """v1 defaulted helpful_votes to 0, so a corpus without vote counts read as
    one where nobody ever found a review helpful."""
    minimal = pd.DataFrame(
        {
            "review_id": ["r1"],
            "product_id": ["p1"],
            "rating": [5],
            "body": ["A perfectly ordinary review body."],
            "source": ["fixture"],
        }
    )
    out = schema.coerce(minimal)
    assert pd.isna(out["helpful_votes"].iloc[0])
    assert pd.isna(out["reviewer_id"].iloc[0])
    assert pd.isna(out["timestamp"].iloc[0])
    assert bool(out["is_synthetic"].iloc[0]) is False
    schema.validate(out)


def test_coerce_normalises_second_resolution_timestamps() -> None:
    df = pd.DataFrame(
        {
            "review_id": ["r1"],
            "product_id": ["p1"],
            "reviewer_id": ["u1"],
            "rating": [4.0],
            "body": ["Three tokens here."],
            "timestamp": pd.to_datetime(["2025-01-01"], utc=True).as_unit("s"),
        }
    )
    assert str(schema.coerce(df)["timestamp"].dtype) == "datetime64[ns, UTC]"


class TestNormalisation:
    def test_strips_html_and_unescapes(self) -> None:
        assert clean_text("<p>Great &amp; cheap</p>") == "Great & cheap"

    def test_preserves_casing_and_punctuation(self) -> None:
        # Both carry stylometric signal; lowercasing belongs in the extractors.
        assert clean_text("REALLY great!!! Worth it.") == "REALLY great!!! Worth it."

    def test_collapses_whitespace(self) -> None:
        assert clean_text("too    many\t\tspaces") == "too many spaces"

    def test_emoji_become_shortcodes_not_deletions(self) -> None:
        out = clean_text("Love it \U0001f525")
        assert ":" in out and "Love it" in out
        assert "\U0001f525" not in out

    def test_short_bodies_are_dropped(self, corpus: pd.DataFrame) -> None:
        short = corpus.head(3).copy()
        short["body"] = "ok"
        mixed = pd.concat([short, corpus.tail(10)], ignore_index=True)
        # dedup off, so this exercises the length rule alone — the fixture's own
        # copy-paste ring reviews would otherwise change the surviving count.
        out, rep = normalise(mixed, min_body_tokens=3, dedup=False)
        assert rep.dropped_short_body == 3
        assert len(out) == 10

    def test_exact_duplicates_are_dropped_and_counted(self, corpus: pd.DataFrame) -> None:
        # The fixture already holds a few byte-identical ring reviews — copy-paste
        # shilling is exactly what this rule exists to catch — so measure the
        # increase caused by the planted duplicates rather than an absolute count.
        _, baseline = normalise(corpus)
        dupes = corpus.head(5).copy()
        dupes["review_id"] = dupes["review_id"] + "_dup"
        out, rep = normalise(pd.concat([corpus, dupes], ignore_index=True))

        assert rep.dropped_exact_duplicates - baseline.dropped_exact_duplicates == 5
        assert len(out) == baseline.rows_out
        assert not out.duplicated(subset=["reviewer_id", "product_id", "body"]).any()

    def test_duplicate_count_is_reported_not_silently_discarded(self, corpus: pd.DataFrame) -> None:
        dupes = corpus.head(2).copy()
        dupes["review_id"] = dupes["review_id"] + "_dup"
        _, rep = normalise(pd.concat([corpus, dupes], ignore_index=True))
        assert rep.drop_reasons["exact duplicate (reviewer, product, body)"] > 0
        assert any("manipulation signal" in n for n in rep.notes)

    def test_without_reviewer_ids_identical_texts_are_kept(self, corpus: pd.DataFrame) -> None:
        """Two strangers can both write "very good product"."""
        from src.datasets.base import DatasetCapabilities

        caps = DatasetCapabilities(False, False, False, False, True, "1-5", 10)
        frame = corpus.head(2).assign(body="very good product indeed", reviewer_id=pd.NA, timestamp=pd.NaT)
        out, rep = normalise(frame, capabilities=caps)
        assert len(out) == 2
        assert any("skipped" in n for n in rep.notes)

    def test_rows_are_dropped_only_for_fields_the_corpus_declares(self, corpus: pd.DataFrame) -> None:
        from src.datasets.base import DatasetCapabilities

        caps = DatasetCapabilities(False, False, False, False, True, "1-5", 10)
        frame = corpus.head(5).assign(reviewer_id=pd.NA, timestamp=pd.NaT)
        out, rep = normalise(frame, capabilities=caps)
        assert rep.dropped_missing_required == 0
        assert rep.dropped_bad_timestamp == 0
        assert len(out) == 5

    def test_token_count(self) -> None:
        assert token_count("one two three") == 3
        assert token_count("") == 0
        assert token_count(None) == 0

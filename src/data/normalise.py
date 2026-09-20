"""Text normalisation and corpus cleaning.

Rules, in order:

1. Strip HTML tags and unescape entities.
2. Unicode NFKC.
3. Convert emoji to ``:shortcode:`` text (never delete them: emoji density is
   itself a stylometric signal).
4. Collapse repeated whitespace.
5. **Preserve casing and punctuation.** Lowercasing happens inside the
   individual feature extractors that need it, never here.
6. Drop rows missing a field the corpus *declares* it has. A field it lacks is
   left null on every row. It is never grounds for dropping and never filled.
7. Drop reviews with fewer than ``data.min_body_tokens`` tokens.
8. Deduplicate exact ``(reviewer_id, product_id, body)`` triples, recording the
   count: repeat submission is a manipulation signal, not just noise. Without
   a reviewer id this step is skipped and the skip recorded. Two strangers can
   both write "very good product", and without an id there is no telling them
   apart from one person posting twice.

Everything is vectorised over pandas string columns; the regexes are compiled
once at import.
"""

from __future__ import annotations

import html
import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from src.compat import HAS_EMOJI
from src.logging_conf import get_logger

if TYPE_CHECKING:
    from src.datasets.base import DatasetCapabilities

log = get_logger(__name__)

#: Governed columns whose absence on a row makes the row unusable, when the
#: corpus declares it has them.
_ROW_REQUIRED = {
    "reviewer_id": "has_reviewer_id",
    "product_id": "has_product_id",
    "timestamp": "has_timestamp",
}

_TAG_RE = re.compile(r"<[^>]{1,200}>")
_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
_WS_RE = re.compile(r"[^\S\n]+")
_NEWLINE_RE = re.compile(r"\n{3,}")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")

#: Fallback shortcodes for the emoji that actually appear in review corpora.
#: Used only when the `emoji` package is unavailable.
_FALLBACK_EMOJI = {
    "\U0001f600": ":grinning_face:",
    "\U0001f601": ":beaming_face:",
    "\U0001f602": ":face_with_tears_of_joy:",
    "\U0001f603": ":grinning_face_with_big_eyes:",
    "\U0001f604": ":grinning_face_with_smiling_eyes:",
    "\U0001f605": ":grinning_face_with_sweat:",
    "\U0001f609": ":winking_face:",
    "\U0001f60a": ":smiling_face_with_smiling_eyes:",
    "\U0001f60d": ":smiling_face_with_heart_eyes:",
    "\U0001f612": ":unamused_face:",
    "\U0001f614": ":pensive_face:",
    "\U0001f621": ":enraged_face:",
    "\U0001f622": ":crying_face:",
    "\U0001f62d": ":loudly_crying_face:",
    "\U0001f631": ":face_screaming_in_fear:",
    "\U0001f44d": ":thumbs_up:",
    "\U0001f44e": ":thumbs_down:",
    "\U0001f44f": ":clapping_hands:",
    "\U0001f525": ":fire:",
    "\U0001f4af": ":hundred_points:",
    "❤": ":red_heart:",
    "\U0001f496": ":sparkling_heart:",
    "⭐": ":star:",
    "\U0001f31f": ":glowing_star:",
    "✅": ":check_mark_button:",
    "❌": ":cross_mark:",
    "⚠": ":warning:",
    "\U0001f4a9": ":pile_of_poo:",
    "\U0001f389": ":party_popper:",
    "\U0001f4b0": ":money_bag:",
    "\U0001f4e6": ":package:",
    "\U0001f680": ":rocket:",
}
_FALLBACK_EMOJI_RE = re.compile("|".join(map(re.escape, _FALLBACK_EMOJI)))


@dataclass
class NormalisationReport:
    """Counts every row this module removed and why (feeds §7.1)."""

    rows_in: int = 0
    rows_out: int = 0
    dropped_missing_required: int = 0
    dropped_short_body: int = 0
    dropped_exact_duplicates: int = 0
    dropped_invalid_rating: int = 0
    dropped_bad_timestamp: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def drop_reasons(self) -> dict[str, int]:
        return {
            "missing required field": self.dropped_missing_required,
            "body shorter than min_body_tokens": self.dropped_short_body,
            "exact duplicate (reviewer, product, body)": self.dropped_exact_duplicates,
            "rating outside 1-5": self.dropped_invalid_rating,
            "unparseable timestamp": self.dropped_bad_timestamp,
        }

    def merge(self, other: "NormalisationReport") -> "NormalisationReport":
        return NormalisationReport(
            rows_in=self.rows_in + other.rows_in,
            rows_out=self.rows_out + other.rows_out,
            dropped_missing_required=self.dropped_missing_required + other.dropped_missing_required,
            dropped_short_body=self.dropped_short_body + other.dropped_short_body,
            dropped_exact_duplicates=self.dropped_exact_duplicates + other.dropped_exact_duplicates,
            dropped_invalid_rating=self.dropped_invalid_rating + other.dropped_invalid_rating,
            dropped_bad_timestamp=self.dropped_bad_timestamp + other.dropped_bad_timestamp,
            notes=self.notes + other.notes,
        )


def demojize(text: str) -> str:
    """Replace emoji with ``:shortcode:`` text."""
    if not text:
        return text
    if HAS_EMOJI:
        import emoji as _emoji

        return _emoji.demojize(text, delimiters=(":", ":"))
    return _FALLBACK_EMOJI_RE.sub(lambda m: _FALLBACK_EMOJI[m.group(0)], text)


def clean_text(text: object) -> str:
    """Normalise a single string. Casing and punctuation are left intact."""
    if text is None or text is pd.NA:
        return ""
    s = str(text)
    if not s:
        return ""
    s = _BR_RE.sub("\n", s)
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    s = unicodedata.normalize("NFKC", s)
    s = demojize(s)
    s = _CTRL_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s)
    s = _NEWLINE_RE.sub("\n\n", s)
    return s.strip()


def token_count(text: object) -> int:
    """Word-ish token count. Cheap and deterministic; used for the length filter."""
    if not text:
        return 0
    return len(_TOKEN_RE.findall(str(text)))


def clean_series(s: pd.Series) -> pd.Series:
    """Vectorised :func:`clean_text` over a string column."""
    return s.astype("string").fillna("").map(clean_text).astype("string")


def normalise(
    df: pd.DataFrame,
    *,
    capabilities: "DatasetCapabilities | None" = None,
    min_body_tokens: int = 3,
    dedup: bool = True,
) -> tuple[pd.DataFrame, NormalisationReport]:
    """Apply every rule above. Returns the cleaned frame and a drop report.

    Without `capabilities`, a governed column counts as present if any row has
    it, which is the same all-or-nothing reading :mod:`src.data.schema` applies.
    """
    rep = NormalisationReport(rows_in=len(df))
    if df.empty:
        return df, rep

    out = df.copy()

    out["body"] = clean_series(out["body"])
    if "title" in out.columns:
        title = clean_series(out["title"])
        out["title"] = title.where(title.str.len() > 0, pd.NA)

    def declared(col: str) -> bool:
        if col not in out.columns:
            return False
        if capabilities is not None:
            return bool(getattr(capabilities, _ROW_REQUIRED[col]))
        return bool(out[col].notna().any())

    required = ["review_id"] + [c for c in ("reviewer_id", "product_id") if declared(c)]
    before = len(out)
    out = out.dropna(subset=required)
    rep.dropped_missing_required = before - len(out)

    if declared("timestamp"):
        before = len(out)
        out = out[out["timestamp"].notna()]
        rep.dropped_bad_timestamp += before - len(out)

    before = len(out)
    out = out[out["rating"].between(1.0, 5.0, inclusive="both")]
    rep.dropped_invalid_rating = before - len(out)

    before = len(out)
    n_tokens = out["body"].map(token_count)
    out = out[n_tokens >= min_body_tokens]
    rep.dropped_short_body = before - len(out)

    if dedup and len(out):
        if declared("reviewer_id"):
            key = ["reviewer_id", "body"] + (["product_id"] if declared("product_id") else [])
            before = len(out)
            out = out.drop_duplicates(subset=key, keep="first")
            rep.dropped_exact_duplicates = before - len(out)
            if rep.dropped_exact_duplicates:
                rep.notes.append(
                    f"{rep.dropped_exact_duplicates} exact (reviewer, product, body) duplicates "
                    "removed. Repeat submission is itself a manipulation signal and the count "
                    "is retained here rather than discarded."
                )
        else:
            rep.notes.append(
                "Duplicate-text removal skipped: without a reviewer id, identical short reviews "
                "from different people cannot be told apart from one person posting twice."
            )
        # review_id must stay a primary key even if the source repeats it.
        before = len(out)
        out = out.drop_duplicates(subset=["review_id"], keep="first")
        dup_ids = before - len(out)
        if dup_ids:
            rep.dropped_exact_duplicates += dup_ids
            rep.notes.append(f"{dup_ids} rows dropped for duplicate review_id (primary key).")

    rep.rows_out = len(out)
    log.info(
        "normalise: %d -> %d rows (short=%d, dup=%d, missing=%d, rating=%d)",
        rep.rows_in,
        rep.rows_out,
        rep.dropped_short_body,
        rep.dropped_exact_duplicates,
        rep.dropped_missing_required,
        rep.dropped_invalid_rating,
    )
    return out.reset_index(drop=True), rep

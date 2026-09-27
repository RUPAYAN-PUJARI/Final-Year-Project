"""Linguistic / stylometric features (BUILD_SPEC §7.2.1).

The premise, from Ott et al. (ACL 2011): deceptive reviews are *imagined* rather
than *recalled*, and imagination leaves traces. Fabricated text drifts toward
generic affect and away from particulars — it says "excellent quality" where a
real buyer says "still holding 40 dB at three metres after six weeks". These
features try to measure that drift.

Perplexity and burstiness come from :mod:`src.features.perplexity` (cached).
Part-of-speech tags come from spaCy when it is installed; a suffix-and-lexicon
heuristic stands in when it is not, and which path ran is recorded on the
extractor so the report can say so.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src import cancellation
from src.compat import HAS_SPACY
from src.config import Config
from src.features.base import FeatureExtractor, FeatureInputMissing, safe_divide
from src.logging_conf import get_logger, timed

log = get_logger(__name__)

FEATURES = [
    "ling_perplexity",
    "ling_burstiness",
    "ling_specificity",
    "ling_superlative_density",
    "ling_first_person_ratio",
    "ling_type_token_ratio",
    "ling_length_tokens",
    "ling_avg_sentence_len",
    "ling_exclamation_ratio",
    "ling_caps_ratio",
    "ling_readability",
    "ling_rating_text_mismatch",
]

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")
_SENT_RE = re.compile(r"[.!?]+(?:\s|$)")
_NUMERAL_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_CAPS_RE = re.compile(r"\b[A-Z]{2,}\b")
_VOWEL_GROUP_RE = re.compile(r"[aeiouy]+")

FIRST_PERSON = frozenset({"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"})

#: Measurement vocabulary. Presence of a unit is a strong specificity signal:
#: fabricated copy rarely commits to a number with a unit attached.
UNITS = frozenset(
    {
        "mm", "cm", "m", "km", "inch", "inches", "in", "ft", "feet", "yard", "yards",
        "g", "kg", "mg", "lb", "lbs", "oz", "ounce", "ounces", "gram", "grams",
        "ml", "l", "litre", "litres", "liter", "liters", "cup", "cups", "gallon", "pint",
        "hz", "khz", "mhz", "ghz", "db", "decibels", "w", "watt", "watts", "kw",
        "v", "volt", "volts", "amp", "amps", "mah", "wh", "kwh",
        "kb", "mb", "gb", "tb", "mbps", "gbps", "ms", "fps", "dpi", "ppi", "px",
        "sec", "secs", "second", "seconds", "min", "mins", "minute", "minutes",
        "hr", "hrs", "hour", "hours", "day", "days", "week", "weeks", "month", "months", "year", "years",
        "degree", "degrees", "celsius", "fahrenheit", "c", "f", "rpm", "psi", "mph", "kmh",
    }
)

#: Abstract nouns excluded from the specificity numerator — these are precisely
#: the words fabricated copy leans on ("outstanding quality", "great value").
ABSTRACT_NOUNS = frozenset(
    {
        "quality", "value", "experience", "performance", "product", "item", "purchase", "thing",
        "things", "stuff", "money", "price", "time", "way", "lot", "bit", "everything", "anything",
        "something", "nothing", "recommendation", "expectation", "expectations", "satisfaction",
        "disappointment", "problem", "problems", "issue", "issues", "service", "seller", "buyer",
        "customer", "review", "reviews", "star", "stars", "opinion", "choice", "option", "options",
        "difference", "improvement", "condition", "design", "feature", "features", "function",
        "functionality", "use", "usage", "job", "work", "deal", "buy", "amount", "level", "range",
    }
)

SUPERLATIVE_LEXICON = frozenset(
    {"best", "worst", "finest", "greatest", "cheapest", "fastest", "slowest", "highest", "lowest",
     "largest", "smallest", "easiest", "hardest", "nicest", "poorest", "strongest", "weakest",
     "biggest", "least", "most"}
)


def count_syllables(word: str) -> int:
    """Vowel-group heuristic, adequate for a corpus-level readability average."""
    w = word.lower().strip("'")
    if not w:
        return 0
    groups = _VOWEL_GROUP_RE.findall(w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee")) and n > 1:
        n -= 1
    return max(n, 1)


def flesch_reading_ease(n_words: int, n_sentences: int, n_syllables: int) -> float:
    if n_words == 0 or n_sentences == 0:
        return np.nan
    return 206.835 - 1.015 * (n_words / n_sentences) - 84.6 * (n_syllables / n_words)


class LinguisticExtractor(FeatureExtractor):
    family = "linguistic"
    feature_names = FEATURES
    # Everything else reads only the text and the rating, which every corpus has.
    requirements = {
        "ling_perplexity": ("perplexity_model",),
        "ling_burstiness": ("perplexity_model",),
        "ling_rating_text_mismatch": ("sentiment",),
    }

    def __init__(
        self,
        cfg: Config,
        perplexity_cache: pd.DataFrame | None = None,
        sentiment: pd.DataFrame | None = None,
        features: list[str] | None = None,
    ) -> None:
        super().__init__(features)
        self.cfg = cfg
        self.perplexity_cache = perplexity_cache
        #: review_id -> s, used by ling_rating_text_mismatch
        self.sentiment = (
            sentiment.set_index("review_id")["s"] if sentiment is not None and "s" in sentiment else None
        )
        self.pos_backend = "spacy" if HAS_SPACY else "heuristic"
        self._nlp = None

    # -- POS ---------------------------------------------------------------

    def _load_spacy(self):
        if self._nlp is None:  # pragma: no cover - depends on optional dep
            import spacy

            try:
                self._nlp = spacy.load(
                    "en_core_web_sm", disable=["parser", "ner", "lemmatizer", "senter"]
                )
            except OSError:
                log.warning(
                    "spacy is installed but en_core_web_sm is not. "
                    "Run `python -m spacy download en_core_web_sm`. Falling back to heuristics."
                )
                self.pos_backend = "heuristic"
        return self._nlp

    def _pos_counts(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Return (superlative count, concrete-noun count) per document."""
        if self.pos_backend == "spacy":
            nlp = self._load_spacy()
            if nlp is not None:  # pragma: no cover - depends on optional dep
                sup = np.zeros(len(texts))
                concrete = np.zeros(len(texts))
                for i, doc in enumerate(nlp.pipe(texts, batch_size=256)):
                    if i % 256 == 0:
                        # Tagging 50,000 reviews takes minutes; stay stoppable.
                        cancellation.check()
                    s = c = 0
                    for tok in doc:
                        if tok.tag_ in ("JJS", "RBS"):
                            s += 1
                        if tok.pos_ in ("NOUN", "PROPN") and tok.lower_ not in ABSTRACT_NOUNS:
                            c += 1
                    sup[i] = s
                    concrete[i] = c
                return sup, concrete
        return self._pos_counts_heuristic(texts)

    def _pos_counts_heuristic(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Suffix and lexicon rules: `-est` endings, `most/least X`, capitalised mid-sentence nouns."""
        sup = np.zeros(len(texts))
        concrete = np.zeros(len(texts))
        for i, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text)
            lower = [t.lower() for t in tokens]
            s = 0
            for j, tok in enumerate(lower):
                if tok in SUPERLATIVE_LEXICON:
                    s += 1
                elif len(tok) > 5 and tok.endswith("est"):
                    s += 1
                elif tok in ("most", "least") and j + 1 < len(lower):
                    s += 1
            # Without a tagger, a capitalised non-initial token or a token
            # adjacent to a numeral is the best available proxy for a concrete noun.
            c = sum(
                1
                for j, tok in enumerate(tokens)
                if (j > 0 and tok[:1].isupper() and not tok.isupper())
                or lower[j] in UNITS
            )
            sup[i] = s
            concrete[i] = c
        return sup, concrete

    # -- computation -------------------------------------------------------

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        texts = df["body"].astype("string").fillna("").tolist()
        n = len(texts)

        n_tokens = np.zeros(n)
        n_types = np.zeros(n)
        n_sentences = np.zeros(n)
        n_syllables = np.zeros(n)
        n_first_person = np.zeros(n)
        n_numerals = np.zeros(n)
        n_units = np.zeros(n)
        n_caps = np.zeros(n)
        n_exclaim = np.zeros(n)

        for i, text in enumerate(texts):
            tokens = _TOKEN_RE.findall(text)
            lower = [t.lower() for t in tokens]
            n_tokens[i] = len(tokens)
            n_types[i] = len(set(lower))
            n_sentences[i] = max(len(_SENT_RE.findall(text)), 1)
            n_syllables[i] = sum(count_syllables(t) for t in tokens)
            n_first_person[i] = sum(1 for t in lower if t in FIRST_PERSON)
            n_numerals[i] = len(_NUMERAL_RE.findall(text))
            n_units[i] = sum(1 for t in lower if t in UNITS)
            n_caps[i] = len(_CAPS_RE.findall(text))
            n_exclaim[i] = text.count("!")

        out = pd.DataFrame(index=range(n))
        if self.wants_any("ling_specificity", "ling_superlative_density"):
            with timed(log, f"linguistic POS [{self.pos_backend}]") as meta:
                superlatives, concrete = self._pos_counts(texts)
                meta["n"] = n
            if self.wants("ling_specificity"):
                out["ling_specificity"] = safe_divide(concrete + n_numerals + n_units, n_tokens)
            if self.wants("ling_superlative_density"):
                out["ling_superlative_density"] = safe_divide(superlatives, n_tokens)

        out["ling_length_tokens"] = n_tokens
        out["ling_type_token_ratio"] = safe_divide(n_types, n_tokens)
        out["ling_avg_sentence_len"] = safe_divide(n_tokens, n_sentences)
        out["ling_first_person_ratio"] = safe_divide(n_first_person, n_tokens)
        out["ling_exclamation_ratio"] = safe_divide(n_exclaim, n_sentences)
        out["ling_caps_ratio"] = safe_divide(n_caps, n_tokens)
        out["ling_readability"] = [
            flesch_reading_ease(int(w), int(s), int(y))
            for w, s, y in zip(n_tokens, n_sentences, n_syllables)
        ]
        if self.wants("ling_rating_text_mismatch"):
            out["ling_rating_text_mismatch"] = self._mismatch(df)
        if self.wants_any("ling_perplexity", "ling_burstiness"):
            perp = self._perplexity(df)
            out["ling_perplexity"] = perp["ling_perplexity"].to_numpy()
            out["ling_burstiness"] = perp["ling_burstiness"].to_numpy()
        return out[self.active]

    def _mismatch(self, df: pd.DataFrame) -> np.ndarray:
        """|rating mapped to [-1,1] − predicted polarity|.

        High values catch sarcasm and careless generation alike: a five-star
        rating attached to lukewarm prose, or a one-star rating on glowing copy.
        """
        rating_norm = (pd.to_numeric(df["rating"], errors="coerce").to_numpy() - 3.0) / 2.0
        if self.sentiment is None:
            raise FeatureInputMissing(
                "linguistic: ling_rating_text_mismatch needs sentiment scores and none were supplied"
            )
        polarity = self.sentiment.reindex(df["review_id"].to_numpy()).to_numpy(dtype="float64")
        return np.abs(rating_norm - polarity)

    def _perplexity(self, df: pd.DataFrame) -> pd.DataFrame:
        from src.features import perplexity as pp

        cache = self.perplexity_cache if self.perplexity_cache is not None else pp.load_cache(self.cfg)
        if cache.empty:
            raise FeatureInputMissing(
                "linguistic: ling_perplexity and ling_burstiness were requested but the perplexity "
                "cache is empty. Either warm it or let the feature plan skip them."
            )
        return pp.lookup(cache, df["body"])

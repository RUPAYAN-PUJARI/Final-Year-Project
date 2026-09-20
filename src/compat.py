"""Optional-dependency detection, in one place.

The pinned stack in BUILD_SPEC §3 includes wheels that are awkward on some
machines (faiss, torch, lightgbm). Rather than scattering try/except across the
codebase, every module asks this file what is available and takes the documented
fallback when it is not. `python -m src.cli doctor` prints the resulting table,
so a run's capabilities are always inspectable.

Fallbacks (each is documented in the README limitations section):

    lightgbm              -> sklearn.ensemble.HistGradientBoostingClassifier
    faiss                 -> sklearn.neighbors.NearestNeighbors (cosine)
    shap                  -> LightGBM native pred_contrib
    sentence-transformers -> TfidfVectorizer + TruncatedSVD
    torch/transformers    -> perplexity features imputed at train-split median
    vaderSentiment        -> nltk.sentiment.vader
    emoji                 -> built-in shortcode table for the common set
"""

from __future__ import annotations

import importlib
import importlib.util
from dataclasses import dataclass
from functools import lru_cache


@lru_cache(maxsize=64)
def has(module: str) -> bool:
    """True when `module` can be imported. Result cached."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


@lru_cache(maxsize=64)
def works(module: str) -> bool:
    """True when `module` actually imports (catches ABI breaks find_spec misses)."""
    try:
        importlib.import_module(module)
        return True
    except Exception:
        return False


HAS_LIGHTGBM = has("lightgbm")
HAS_FAISS = has("faiss")
HAS_SHAP = has("shap")
HAS_TORCH = has("torch")
HAS_TRANSFORMERS = has("transformers")
HAS_SENTENCE_TRANSFORMERS = has("sentence_transformers")
HAS_SPACY = has("spacy")
HAS_PANDERA = has("pandera")
HAS_VADER = has("vaderSentiment")
HAS_NLTK = has("nltk")
HAS_TEXTBLOB = has("textblob")
HAS_EMOJI = has("emoji")


@dataclass(frozen=True)
class Capability:
    name: str
    available: bool
    fallback: str


def capabilities() -> list[Capability]:
    return [
        Capability("lightgbm", HAS_LIGHTGBM, "sklearn HistGradientBoostingClassifier"),
        Capability("faiss-cpu", HAS_FAISS, "sklearn NearestNeighbors (cosine)"),
        Capability("shap", HAS_SHAP, "LightGBM native pred_contrib"),
        Capability("torch", HAS_TORCH, "perplexity features imputed at train median"),
        Capability("transformers", HAS_TRANSFORMERS, "perplexity + transformer backends disabled"),
        Capability("sentence-transformers", HAS_SENTENCE_TRANSFORMERS, "TF-IDF + TruncatedSVD embeddings"),
        Capability("spacy", HAS_SPACY, "regex/suffix POS heuristics"),
        Capability("pandera", HAS_PANDERA, "built-in schema validator"),
        Capability("vaderSentiment", HAS_VADER, "nltk vader lexicon"),
        Capability("textblob", HAS_TEXTBLOB, "baseline reported as unavailable"),
        Capability("emoji", HAS_EMOJI, "built-in shortcode table"),
    ]


def summary() -> str:
    rows = capabilities()
    width = max(len(r.name) for r in rows)
    lines = []
    for r in rows:
        mark = "ok     " if r.available else "missing"
        note = "" if r.available else f"  -> {r.fallback}"
        lines.append(f"  {r.name:<{width}}  {mark}{note}")
    return "\n".join(lines)

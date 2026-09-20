"""Lexicon sentiment baselines (BUILD_SPEC §7.4).

VADER and TextBlob exist here to be beaten, and the comparison table is what
justifies the architecture: a trained classifier that cannot outperform a
rule-based lexicon is not worth the training cost.

All systems are evaluated on the **same reviewer-disjoint test split** against
the same rating-derived weak labels, so the comparison is like-for-like.
``cardiffnlp/twitter-roberta-base-sentiment-latest`` is included as an
off-the-shelf transformer reference when its weights are available locally; it
is skipped with a note rather than silently omitted when they are not.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src import artifacts
from src.compat import HAS_NLTK, HAS_TEXTBLOB, HAS_TRANSFORMERS, HAS_VADER
from src.config import Config
from src.logging_conf import get_logger, timed
from src.models.sentiment import (
    LABEL_NAMES,
    WEAK_SUPERVISION_CAPTION,
    SentimentModel,
    _texts,
    weak_labels,
)

log = get_logger(__name__)

#: Standard VADER cut-offs. Applied to TextBlob polarity too, so neither method
#: is handicapped by a threshold chosen to favour the other.
POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05


def classify_continuous(scores: np.ndarray) -> np.ndarray:
    return np.where(scores >= POS_THRESHOLD, 2, np.where(scores <= NEG_THRESHOLD, 0, 1)).astype(int)


class Baseline(ABC):
    name: str
    available: bool = True
    note: str = ""

    @abstractmethod
    def polarity(self, texts: Sequence[str]) -> np.ndarray:
        """Continuous polarity in [-1, 1]."""

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return classify_continuous(self.polarity(texts))


class VaderBaseline(Baseline):
    name = "VADER"

    def __init__(self) -> None:
        self._analyzer = None
        if HAS_VADER:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

            self._analyzer = SentimentIntensityAnalyzer()
        elif HAS_NLTK:  # pragma: no cover - fallback path
            try:
                import nltk
                from nltk.sentiment.vader import SentimentIntensityAnalyzer

                try:
                    self._analyzer = SentimentIntensityAnalyzer()
                except LookupError:
                    nltk.download("vader_lexicon", quiet=True)
                    self._analyzer = SentimentIntensityAnalyzer()
                self.note = "via nltk vader_lexicon"
            except Exception as exc:
                self.note = f"unavailable: {exc}"
        if self._analyzer is None:
            self.available = False
            self.note = self.note or "vaderSentiment not installed"

    def polarity(self, texts: Sequence[str]) -> np.ndarray:
        return np.array([self._analyzer.polarity_scores(t)["compound"] for t in texts], dtype="float64")


class TextBlobBaseline(Baseline):
    name = "TextBlob"

    def __init__(self) -> None:
        self.available = HAS_TEXTBLOB
        if not self.available:
            self.note = "textblob not installed"

    def polarity(self, texts: Sequence[str]) -> np.ndarray:
        from textblob import TextBlob

        return np.array([TextBlob(t).sentiment.polarity for t in texts], dtype="float64")


class OffTheShelfTransformer(Baseline):
    """`cardiffnlp/twitter-roberta-base-sentiment-latest`, unmodified."""

    name = "twitter-roberta (off-the-shelf)"
    model_id = "cardiffnlp/twitter-roberta-base-sentiment-latest"

    def __init__(self) -> None:
        self._pipe = None
        self.available = False
        if not HAS_TRANSFORMERS:
            self.note = "transformers not installed"
            return
        try:  # pragma: no cover - depends on a local model cache
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_id)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id)
            self._model.eval()
            self.available = True
        except Exception as exc:
            self.note = f"weights unavailable locally ({type(exc).__name__})"

    def polarity(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover
        import torch

        out = np.zeros(len(texts), dtype="float64")
        with torch.no_grad():
            for start in range(0, len(texts), 64):
                chunk = list(texts[start : start + 64])
                enc = self._tok(chunk, truncation=True, max_length=128, padding=True, return_tensors="pt")
                probs = torch.softmax(self._model(**enc).logits, dim=-1).numpy()
                # Model label order is (negative, neutral, positive).
                out[start : start + len(chunk)] = probs[:, 2] - probs[:, 0]
        return out


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        **{
            f"f1_{LABEL_NAMES[i]}": float(v)
            for i, v in enumerate(f1_score(y_true, y_pred, average=None, labels=[0, 1, 2]))
        },
    }


#: The off-the-shelf transformer manages about seven reviews a second on CPU,
#: so the comparison is scored on a seeded subsample of the test split. Two
#: thousand reviews pin macro-F1 down to well under a point, which is far
#: finer than the gaps this table reports. Every system sees the same rows,
#: which is what makes the comparison fair; the table says how many.
MAX_COMPARISON_REVIEWS = 2000


def run_comparison(
    cfg: Config,
    model: SentimentModel,
    test_df: pd.DataFrame,
    *,
    include_off_the_shelf: bool = True,
    max_reviews: int = MAX_COMPARISON_REVIEWS,
) -> dict:
    """Score every system on the same held-out rows and write the comparison table."""
    subsampled = len(test_df) > max_reviews
    if subsampled:
        test_df = test_df.sample(n=max_reviews, random_state=cfg.seed)
    texts = _texts(test_df)
    y_true = weak_labels(test_df["rating"])

    rows: list[dict] = []
    notes: list[str] = []

    with timed(log, "trained sentiment inference"):
        y_pred = model.predict_proba(texts).argmax(axis=1)
    rows.append({"system": f"TrustLens ({model.backend})", **evaluate(y_true, y_pred)})

    baselines: list[Baseline] = [VaderBaseline(), TextBlobBaseline()]
    if include_off_the_shelf:
        baselines.append(OffTheShelfTransformer())

    for baseline in baselines:
        if not baseline.available:
            notes.append(f"{baseline.name}: skipped — {baseline.note}")
            log.warning("baseline %s unavailable: %s", baseline.name, baseline.note)
            continue
        with timed(log, f"baseline {baseline.name}"):
            preds = baseline.predict(texts)
        row = {"system": baseline.name, **evaluate(y_true, preds)}
        rows.append(row)
        if baseline.note:
            notes.append(f"{baseline.name}: {baseline.note}")

    table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)

    best_baseline = table[~table["system"].str.startswith("TrustLens")]["macro_f1"].max()
    ours = table[table["system"].str.startswith("TrustLens")]["macro_f1"].iloc[0]
    verdict = (
        f"The trained model beats every baseline by {ours - best_baseline:+.4f} macro-F1."
        if ours > best_baseline
        else f"WARNING: the trained model does NOT beat the best baseline ({ours:.4f} vs {best_baseline:.4f}). "
        "See BUILD_SPEC §13 — check convergence and the neutral class."
    )

    if subsampled:
        notes.append(
            f"Scored on a seeded {len(test_df):,}-review subsample of the test split: the "
            "off-the-shelf transformer takes minutes per thousand reviews on CPU. Every system "
            "saw the same rows."
        )
    _write_table(cfg, table, notes, verdict, n_test=len(test_df))
    log.info(verdict)
    return {"rows": table.to_dict(orient="records"), "verdict": verdict, "notes": notes, "beats_baselines": bool(ours > best_baseline)}


def _write_table(cfg: Config, table: pd.DataFrame, notes: list[str], verdict: str, n_test: int) -> None:
    lines = [
        "# Sentiment: trained model vs lexicon baselines",
        "",
        f"Held-out **test** split of the instrument's reference corpus, {n_test:,} reviews, "
        "reviewer-disjoint (BUILD_SPEC §7.3.4). Injected reviews are excluded: this measures "
        "sentiment on real review text.",
        "",
        "| System | Accuracy | Macro-F1 | Weighted-F1 | F1 neg | F1 neu | F1 pos |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"| {r['system']} | {r['accuracy']:.4f} | **{r['macro_f1']:.4f}** | {r['weighted_f1']:.4f} | "
            f"{r['f1_negative']:.4f} | {r['f1_neutral']:.4f} | {r['f1_positive']:.4f} |"
        )
    lines += ["", f"**{verdict}**", "", "## Caption", "", f"> {WEAK_SUPERVISION_CAPTION}", ""]
    if notes:
        lines += ["## Notes", ""] + [f"- {n}" for n in notes] + [""]

    artifacts.table(cfg, "sentiment_comparison.md").write_text("\n".join(lines), encoding="utf-8")
    artifacts.table(cfg, "sentiment_comparison.json").write_text(
        json.dumps({"rows": table.to_dict(orient="records"), "verdict": verdict, "notes": notes}, indent=2),
        encoding="utf-8",
    )

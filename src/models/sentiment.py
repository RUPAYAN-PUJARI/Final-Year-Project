"""Sentiment model (BUILD_SPEC §7.4).

Three-class polarity — negative / neutral / positive — with weak supervision
from the star rating (1-2 → negative, 3 → neutral, 4-5 → positive). Class
probabilities collapse to the scalar the aggregation layer consumes::

    s = P(positive) − P(negative)  ∈ [−1, 1]

Two interchangeable backends:

``linear`` (default)
    Word (1-2 gram) and character (3-5 gram) TF-IDF into multinomial logistic
    regression. Trains in seconds on CPU, and the character n-grams pick up the
    misspellings and elongations that lexicon methods miss entirely.

``transformer``
    Fine-tunes ``distilroberta-base`` with a 3-way head. Selected with
    ``models.sentiment_backend: transformer``; needs the model weights and
    realistically a GPU.

Both are fitted on the **training split only**. The weak labels are derived
from ratings, so this is rating reconstruction, not gold sentiment — every
table built on it says so, via :data:`WEAK_SUPERVISION_CAPTION`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import Pipeline

from src.models import text_backend
from src.models.text_backend import tfidf_logistic

from src.config import Config
from src.logging_conf import get_logger, timed

log = get_logger(__name__)

LABEL_NAMES = ("negative", "neutral", "positive")
NEGATIVE, NEUTRAL, POSITIVE = 0, 1, 2

WEAK_SUPERVISION_CAPTION = (
    "Sentiment labels are derived from the star rating (1-2 negative, 3 neutral, "
    "4-5 positive), not from human annotation. All three systems are scored "
    "against the same weak labels on the same reviewer-disjoint test split, so "
    "the comparison is fair, but the absolute numbers measure agreement with the "
    "rating rather than with ground-truth sentiment."
)


def weak_labels(ratings: pd.Series | np.ndarray) -> np.ndarray:
    """Map star ratings onto the three polarity classes."""
    r = np.asarray(ratings, dtype=float)
    return np.where(r <= 2, NEGATIVE, np.where(r <= 3, NEUTRAL, POSITIVE)).astype(int)


def polarity_from_proba(proba: np.ndarray) -> np.ndarray:
    """s = P(pos) − P(neg), in [−1, 1]."""
    return (proba[:, POSITIVE] - proba[:, NEGATIVE]).astype("float64")


def _texts(df: pd.DataFrame) -> list[str]:
    """Title and body together — the title often carries the sharpest polarity."""
    title = df["title"].astype("string").fillna("")
    body = df["body"].astype("string").fillna("")
    return (title + ". " + body).str.strip(". ").tolist()


# ---------------------------------------------------------------------------
# Linear backend
# ---------------------------------------------------------------------------


class SentimentModel:
    """Backend-agnostic wrapper. `predict_proba` always returns (n, 3)."""

    def __init__(self, backend: str = "linear", base_model: str = "distilroberta-base") -> None:
        self.backend = backend
        self.base_model = base_model
        self._pipeline: Pipeline | None = None
        self._torch_model = None
        self._tokenizer = None

    # -- training ----------------------------------------------------------

    def fit(self, texts: Sequence[str], y: np.ndarray, *, seed: int = 42) -> "SentimentModel":
        if self.backend == "linear":
            self._pipeline = tfidf_logistic(max_features=200_000, C=4.0)
            self._pipeline.set_params(clf__random_state=seed)
            self._pipeline.fit(list(texts), y)
        elif self.backend == "transformer":
            self._fit_transformer(list(texts), y, seed=seed)
        else:
            raise ValueError(f"unknown sentiment backend {self.backend!r}")
        return self

    def _fit_transformer(self, texts: list[str], y: np.ndarray, *, seed: int) -> None:  # pragma: no cover
        import torch

        

        torch.manual_seed(seed)
        device = text_backend.pick_device()
        log.info("fine-tuning %s for sentiment on %s (%d examples)", self.base_model, device, len(texts))

        self._tokenizer, self._torch_model = text_backend.load_backbone(self.base_model, 3, device)
        loader = text_backend.make_loader(self._tokenizer, texts, y)
        opt = text_backend.make_optimiser(self._torch_model)
        for epoch in range(3):
            log.info("epoch %d mean loss %.4f", epoch + 1, text_backend.train_epoch(self._torch_model, loader, opt, device))
        self._torch_model.eval()

    # -- inference ---------------------------------------------------------

    def predict_proba(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, 3))
        if self.backend == "linear":
            if self._pipeline is None:
                raise RuntimeError("SentimentModel is not fitted")
            # A model fitted without one of the classes (a small cross-fitting
            # fold, say) returns fewer columns; `polarity_from_proba` indexes by
            # class, so place each column under its class and leave the absent
            # one at zero rather than let `s` read the wrong column.
            raw = self._pipeline.predict_proba(texts)
            proba = np.zeros((len(texts), len(LABEL_NAMES)), dtype="float64")
            proba[:, self._pipeline.classes_.astype(int)] = raw
            return proba
        return self._predict_transformer(texts, batch_size)

    def _predict_transformer(self, texts: list[str], batch_size: int) -> np.ndarray:  # pragma: no cover
        import torch

        device = next(self._torch_model.parameters()).device
        out = np.zeros((len(texts), 3), dtype="float64")
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                chunk = texts[start : start + batch_size]
                enc = self._tokenizer(
                    chunk, truncation=True, max_length=256, padding=True, return_tensors="pt"
                ).to(device)
                logits = self._torch_model(**enc).logits
                out[start : start + len(chunk)] = torch.softmax(logits, dim=-1).cpu().numpy()
        return out

    def polarity(self, texts: Sequence[str]) -> np.ndarray:
        return polarity_from_proba(self.predict_proba(texts))

    # -- persistence -------------------------------------------------------

    def save(self, path: Path) -> None:
        text_backend.save_text_model(self, path)

    @classmethod
    def load(cls, path: Path) -> "SentimentModel":
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        model = cls(backend=meta["backend"], base_model=meta["base_model"])
        return text_backend.restore_backend(model, path)


# ---------------------------------------------------------------------------
# Entry points used by the instrument
# ---------------------------------------------------------------------------


def fit(cfg: Config, train: pd.DataFrame, test: pd.DataFrame, backend: str | None = None) -> tuple["SentimentModel", dict]:
    """Fit on `train`, report on `test`. Both are rating-labelled, weakly."""
    backend = backend or cfg.models.sentiment_backend
    model = SentimentModel(backend=backend, base_model=cfg.models.sentiment_base)
    with timed(log, f"sentiment fit [{backend}]") as meta:
        model.fit(_texts(train), weak_labels(train["rating"]), seed=cfg.seed)
        meta["n"] = len(train)

    y_test = weak_labels(test["rating"])
    y_pred = model.predict_proba(_texts(test)).argmax(axis=1)
    metrics = {
        "backend": backend,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "per_class_f1": {
            LABEL_NAMES[i]: float(v)
            for i, v in enumerate(f1_score(y_test, y_pred, average=None, labels=[0, 1, 2]))
        },
        "report": classification_report(y_test, y_pred, target_names=LABEL_NAMES, zero_division=0),
    }
    log.info("sentiment[%s]: macro-F1 %.4f accuracy %.4f", backend, metrics["macro_f1"], metrics["accuracy"])
    return model, metrics


def _frame_of(review_ids: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "review_id": review_ids,
            "p_negative": proba[:, NEGATIVE],
            "p_neutral": proba[:, NEUTRAL],
            "p_positive": proba[:, POSITIVE],
            "s": polarity_from_proba(proba),
        }
    )


def score(model: "SentimentModel", frame: pd.DataFrame) -> pd.DataFrame:
    """`s` and the class probabilities for every review in `frame`."""
    with timed(log, "sentiment scoring") as meta:
        proba = model.predict_proba(_texts(frame))
        meta["n"] = len(frame)
    return _frame_of(frame["review_id"].to_numpy(), proba)


#: Folds for cross-fitting sentiment on the rows the sentiment model trains on.
CROSS_FIT_FOLDS = 5


def out_of_fold_scores(cfg: Config, rows: pd.DataFrame, *, folds: int = CROSS_FIT_FOLDS) -> pd.DataFrame:
    """`s` for the sentiment model's own training rows, each from a model that never saw it.

    Scoring a training review with the model fitted on it leaks: the model has
    partly memorised its rating, so |rating − s| reads artificially low, and
    ``ling_rating_text_mismatch`` then means something different in training
    than in an audit. Folds are grouped by reviewer, because a reviewer's other
    reviews share enough wording to carry the same memorisation across.

    Returns one row per input row, in input order, shaped like :func:`score`.
    """
    from sklearn.model_selection import GroupKFold

    groups = rows["reviewer_id"].astype("string").to_numpy()
    k = min(folds, len(pd.unique(groups)))
    if k < 2:
        raise ValueError(
            "cross-fitting sentiment needs at least two distinct reviewers; scoring the training "
            "rows in-sample instead is exactly the leak this avoids"
        )
    texts = np.asarray(_texts(rows), dtype=object)
    labels = weak_labels(rows["rating"])
    proba = np.full((len(rows), len(LABEL_NAMES)), np.nan)
    with timed(log, f"sentiment cross-fit [{k} folds]") as meta:
        for fit_idx, held_idx in GroupKFold(n_splits=k).split(texts, labels, groups):
            model = SentimentModel(backend=cfg.models.sentiment_backend, base_model=cfg.models.sentiment_base)
            model.fit(texts[fit_idx].tolist(), labels[fit_idx], seed=cfg.seed)
            proba[held_idx] = model.predict_proba(texts[held_idx].tolist())
        meta["n"] = len(rows)
    return _frame_of(rows["review_id"].to_numpy(), proba)

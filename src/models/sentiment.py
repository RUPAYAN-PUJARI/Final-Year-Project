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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from src import artifacts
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


def _build_linear() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                analyzer="word",
                                ngram_range=(1, 2),
                                min_df=2,
                                max_features=200_000,
                                sublinear_tf=True,
                                strip_accents="unicode",
                                lowercase=True,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=3,
                                max_features=200_000,
                                sublinear_tf=True,
                                lowercase=False,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=4.0,
                    max_iter=2000,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )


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
            self._pipeline = _build_linear()
            self._pipeline.set_params(clf__random_state=seed)
            self._pipeline.fit(list(texts), y)
        elif self.backend == "transformer":
            self._fit_transformer(list(texts), y, seed=seed)
        else:
            raise ValueError(f"unknown sentiment backend {self.backend!r}")
        return self

    def _fit_transformer(self, texts: list[str], y: np.ndarray, *, seed: int) -> None:  # pragma: no cover
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.manual_seed(seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("fine-tuning %s for sentiment on %s (%d examples)", self.base_model, device, len(texts))

        self._tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        self._torch_model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model, num_labels=3
        ).to(device)

        enc = self._tokenizer(texts, truncation=True, max_length=256, padding="max_length", return_tensors="pt")
        ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(y, dtype=torch.long))
        loader = DataLoader(ds, batch_size=16, shuffle=True)

        opt = torch.optim.AdamW(self._torch_model.parameters(), lr=2e-5)
        self._torch_model.train()
        for epoch in range(3):
            total = 0.0
            for ids, mask, labels in loader:
                opt.zero_grad()
                out = self._torch_model(
                    input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)
                )
                out.loss.backward()
                opt.step()
                total += float(out.loss)
            log.info("epoch %d mean loss %.4f", epoch + 1, total / max(len(loader), 1))
        self._torch_model.eval()

    # -- inference ---------------------------------------------------------

    def predict_proba(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros((0, 3))
        if self.backend == "linear":
            if self._pipeline is None:
                raise RuntimeError("SentimentModel is not fitted")
            return self._pipeline.predict_proba(texts)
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
        path.mkdir(parents=True, exist_ok=True)
        (path / "meta.json").write_text(
            json.dumps({"backend": self.backend, "base_model": self.base_model}), encoding="utf-8"
        )
        if self.backend == "linear":
            import joblib

            joblib.dump(self._pipeline, path / "pipeline.joblib")
        else:  # pragma: no cover
            self._torch_model.save_pretrained(path / "hf")
            self._tokenizer.save_pretrained(path / "hf")

    @classmethod
    def load(cls, path: Path) -> "SentimentModel":
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        model = cls(backend=meta["backend"], base_model=meta["base_model"])
        if model.backend == "linear":
            import joblib

            model._pipeline = joblib.load(path / "pipeline.joblib")
        else:  # pragma: no cover
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            model._tokenizer = AutoTokenizer.from_pretrained(path / "hf")
            model._torch_model = AutoModelForSequenceClassification.from_pretrained(path / "hf")
            model._torch_model.eval()
            if torch.cuda.is_available():
                model._torch_model = model._torch_model.cuda()
        return model


# ---------------------------------------------------------------------------
# Pipeline entry points
# ---------------------------------------------------------------------------


def load_corpus(cfg: Config) -> pd.DataFrame:
    path = artifacts.corpus(cfg)
    if not path.exists():
        raise FileNotFoundError(f"No split corpus at {path}. Run `python -m src.cli split` first.")
    return pd.read_parquet(path)


def train(cfg: Config, backend: str | None = None) -> dict:
    """Fit on train, report on test, persist the model."""
    df = load_corpus(cfg)
    backend = backend or cfg.models.sentiment_backend

    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]
    y_train = weak_labels(train_df["rating"])
    y_test = weak_labels(test_df["rating"])

    model = SentimentModel(backend=backend, base_model=cfg.models.sentiment_base)
    with timed(log, f"sentiment fit [{backend}]") as meta:
        model.fit(_texts(train_df), y_train, seed=cfg.seed)
        meta["n"] = len(train_df)

    proba = model.predict_proba(_texts(test_df))
    y_pred = proba.argmax(axis=1)

    metrics = {
        "backend": backend,
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "per_class_f1": {
            LABEL_NAMES[i]: float(v)
            for i, v in enumerate(f1_score(y_test, y_pred, average=None, labels=[0, 1, 2]))
        },
        "report": classification_report(y_test, y_pred, target_names=LABEL_NAMES, zero_division=0),
    }

    out = artifacts.sentiment_model(cfg)
    model.save(out)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log.info("sentiment[%s]: macro-F1 %.4f accuracy %.4f", backend, metrics["macro_f1"], metrics["accuracy"])
    return metrics


def load_model(cfg: Config) -> SentimentModel:
    path = artifacts.sentiment_model(cfg)
    if not (path / "meta.json").exists():
        raise FileNotFoundError(
            f"No sentiment model at {path}. Run `python -m src.cli train-sentiment` first."
        )
    return SentimentModel.load(path)


def score_corpus(cfg: Config) -> int:
    """Score every review and cache `s` for the feature and aggregation stages."""
    df = load_corpus(cfg)
    model = load_model(cfg)

    with timed(log, "sentiment scoring") as meta:
        proba = model.predict_proba(_texts(df))
        meta["n"] = len(df)

    out = pd.DataFrame(
        {
            "review_id": df["review_id"].to_numpy(),
            "p_negative": proba[:, NEGATIVE],
            "p_neutral": proba[:, NEUTRAL],
            "p_positive": proba[:, POSITIVE],
            "s": polarity_from_proba(proba),
            "pred_class": proba.argmax(axis=1).astype("int8"),
        }
    )
    path = artifacts.sentiment_scores(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    log.info("sentiment scores -> %s", path)
    return len(out)


def load_scores(cfg: Config) -> pd.DataFrame:
    path = artifacts.sentiment_scores(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"No sentiment scores at {path}. Run `python -m src.cli score-sentiment` first."
        )
    return pd.read_parquet(path)

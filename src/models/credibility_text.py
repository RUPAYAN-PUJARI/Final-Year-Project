"""Text credibility branch (BUILD_SPEC §7.3.2).

A classifier over raw review text — human-written versus machine-generated or
platform-filtered. It sees only the words; every account-level and graph-level
signal stays in the tabular branch, and the two meet at the score level in
:mod:`src.models.fusion`, never at the feature level (§7.3.3, guardrail §12.3).

``linear`` (default)
    Word and character TF-IDF into logistic regression. Character n-grams are
    doing real work here: templated shill copy shares punctuation and casing
    habits that word features miss.

``transformer``
    ``distilroberta-base`` with a binary head, max length 256, up to 3 epochs
    with early stopping on validation AUC. Selected via
    ``models.credibility_text_backend``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.config import Config
from src.logging_conf import get_logger

log = get_logger(__name__)


def texts_from(df: pd.DataFrame) -> list[str]:
    title = df["title"].astype("string").fillna("")
    body = df["body"].astype("string").fillna("")
    return (title + ". " + body).str.strip(". ").tolist()


def _build_linear(seed: int) -> Pipeline:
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
                                max_features=150_000,
                                sublinear_tf=True,
                                strip_accents="unicode",
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=3,
                                max_features=150_000,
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
                    C=2.0, max_iter=2000, class_weight="balanced", random_state=seed, n_jobs=-1
                ),
            ),
        ]
    )


class TextCredibilityModel:
    """Binary classifier over review text: P(manipulated)."""

    def __init__(self, cfg: Config, backend: str | None = None) -> None:
        self.cfg = cfg
        self.backend = backend or cfg.models.credibility_text_backend
        self.base_model = cfg.models.credibility_text_base
        self._pipeline: Pipeline | None = None
        self._torch_model = None
        self._tokenizer = None

    def fit(
        self,
        texts: Sequence[str],
        y: np.ndarray,
        *,
        validation: tuple[Sequence[str], np.ndarray] | None = None,
    ) -> "TextCredibilityModel":
        y = np.asarray(y, dtype="int64")
        if len(np.unique(y)) < 2:
            raise ValueError("text branch needs both classes present in the training split")

        if self.backend == "linear":
            self._pipeline = _build_linear(self.cfg.seed)
            self._pipeline.fit(list(texts), y)
        elif self.backend == "transformer":
            self._fit_transformer(list(texts), y, validation)
        else:
            raise ValueError(f"unknown credibility text backend {self.backend!r}")
        return self

    def _fit_transformer(  # pragma: no cover - needs GPU/weights
        self,
        texts: list[str],
        y: np.ndarray,
        validation: tuple[Sequence[str], np.ndarray] | None,
    ) -> None:
        import torch
        from sklearn.metrics import roc_auc_score
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.manual_seed(self.cfg.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        log.info("fine-tuning %s for credibility on %s (%d examples)", self.base_model, device, len(texts))

        self._tokenizer = AutoTokenizer.from_pretrained(self.base_model)
        self._torch_model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model, num_labels=2
        ).to(device)

        enc = self._tokenizer(texts, truncation=True, max_length=256, padding="max_length", return_tensors="pt")
        loader = DataLoader(
            TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(y, dtype=torch.long)),
            batch_size=16,
            shuffle=True,
        )
        opt = torch.optim.AdamW(self._torch_model.parameters(), lr=2e-5)

        best_auc, best_state, patience = -1.0, None, 0
        for epoch in range(3):
            self._torch_model.train()
            for ids, mask, labels in loader:
                opt.zero_grad()
                out = self._torch_model(
                    input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)
                )
                out.loss.backward()
                opt.step()

            if validation is None:
                continue
            self._torch_model.eval()
            auc = roc_auc_score(validation[1], self.predict_proba(validation[0]))
            log.info("epoch %d validation AUC %.4f", epoch + 1, auc)
            if auc > best_auc + 1e-4:
                best_auc, patience = auc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self._torch_model.state_dict().items()}
            else:
                patience += 1
                if patience >= 1:
                    log.info("early stopping at epoch %d (best AUC %.4f)", epoch + 1, best_auc)
                    break
        if best_state is not None:
            self._torch_model.load_state_dict(best_state)
        self._torch_model.eval()

    def predict_proba(self, texts: Sequence[str], batch_size: int = 64) -> np.ndarray:
        texts = list(texts)
        if not texts:
            return np.zeros(0)
        if self.backend == "linear":
            if self._pipeline is None:
                raise RuntimeError("TextCredibilityModel is not fitted")
            return self._pipeline.predict_proba(texts)[:, 1].astype("float64")
        return self._predict_transformer(texts, batch_size)

    def _predict_transformer(self, texts: list[str], batch_size: int) -> np.ndarray:  # pragma: no cover
        import torch

        device = next(self._torch_model.parameters()).device
        out = np.zeros(len(texts), dtype="float64")
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                chunk = texts[start : start + batch_size]
                enc = self._tokenizer(
                    chunk, truncation=True, max_length=256, padding=True, return_tensors="pt"
                ).to(device)
                probs = torch.softmax(self._torch_model(**enc).logits, dim=-1)[:, 1]
                out[start : start + len(chunk)] = probs.cpu().numpy()
        return out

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
    def load(cls, path: Path, cfg: Config) -> "TextCredibilityModel":
        if not (path / "meta.json").exists():
            raise FileNotFoundError(
                f"No text credibility model at {path}. Run `python -m src.cli train-credibility`."
            )
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        model = cls(cfg, backend=meta["backend"])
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

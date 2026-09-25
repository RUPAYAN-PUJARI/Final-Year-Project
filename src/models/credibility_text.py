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
from sklearn.pipeline import Pipeline

from src.models import text_backend
from src.models.text_backend import tfidf_logistic

from src.config import Config
from src.logging_conf import get_logger

log = get_logger(__name__)


def texts_from(df: pd.DataFrame) -> list[str]:
    title = df["title"].astype("string").fillna("")
    body = df["body"].astype("string").fillna("")
    return (title + ". " + body).str.strip(". ").tolist()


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
            self._pipeline = tfidf_logistic(max_features=150_000, C=2.0, seed=self.cfg.seed)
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

        

        torch.manual_seed(self.cfg.seed)
        device = text_backend.pick_device()
        log.info("fine-tuning %s for credibility on %s (%d examples)", self.base_model, device, len(texts))

        self._tokenizer, self._torch_model = text_backend.load_backbone(self.base_model, 2, device)
        loader = text_backend.make_loader(self._tokenizer, texts, y)
        opt = text_backend.make_optimiser(self._torch_model)

        best_auc, best_state, patience = -1.0, None, 0
        for epoch in range(3):
            text_backend.train_epoch(self._torch_model, loader, opt, device)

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
        text_backend.save_text_model(self, path)

    @classmethod
    def load(cls, path: Path, cfg: Config) -> "TextCredibilityModel":
        if not (path / "meta.json").exists():
            raise FileNotFoundError(
                f"No text credibility model at {path}. Run `python -m src.cli train-credibility`."
            )
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        model = cls(cfg, backend=meta["backend"])
        return text_backend.restore_backend(model, path)

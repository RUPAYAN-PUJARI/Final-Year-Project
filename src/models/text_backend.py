"""The machinery the two text models share.

Sentiment (:mod:`src.models.sentiment`) and the credibility text branch
(:mod:`src.models.credibility_text`) are the same shape: a classifier over
review text with a linear backend and an optional transformer one. They differ
in what they predict — three polarity classes against two credibility classes —
and in when they stop training. Everything in between was written out twice.

It lives here so the two cannot drift apart, which is the failure that matters:
two models behaving differently for no stated reason. What genuinely differs
stays with each model — the number of labels, the early-stopping rule, and what
is logged.

`torch` and `transformers` are imported inside the functions that need them.
This is the optional backend; the shipped instrument uses the linear one (see
``models.sentiment_backend`` in ``config/config.yaml``) and must import cleanly
without either package installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def tfidf_logistic(*, max_features: int, C: float, seed: int | None = None) -> Pipeline:
    """Word + character TF-IDF into a logistic regression.

    `max_features` applies to each vectoriser separately. `seed` is passed to
    the classifier so a fit is reproducible; sentiment leaves it None because
    its solver is deterministic on this data.
    """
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
                                max_features=max_features,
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
                                max_features=max_features,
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
                    C=C, max_iter=2000, class_weight="balanced", random_state=seed, n_jobs=-1
                ),
            ),
        ]
    )


from src.logging_conf import get_logger

log = get_logger(__name__)

#: Tokens kept per review. BUILD_SPEC §7.3.2 fixes this at 256.
MAX_LENGTH = 256
BATCH_SIZE = 16
LEARNING_RATE = 2e-5


def pick_device() -> str:
    """`cuda` when it is there, `cpu` otherwise. Everything here runs on both."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def load_backbone(base_model: str, num_labels: int, device: str) -> tuple[Any, Any]:
    """The tokeniser and classifier head for `base_model`, on `device`."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=num_labels
    ).to(device)
    return tokenizer, model


def make_loader(tokenizer: Any, texts: Sequence[str], y, *, batch_size: int = BATCH_SIZE, shuffle: bool = True):
    """Encode `texts` to a padded batch loader beside their labels."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    encoded = tokenizer(
        list(texts), truncation=True, max_length=MAX_LENGTH, padding="max_length", return_tensors="pt"
    )
    dataset = TensorDataset(
        encoded["input_ids"], encoded["attention_mask"], torch.tensor(y, dtype=torch.long)
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_epoch(model: Any, loader: Any, optimiser: Any, device: str) -> float:
    """One pass over `loader`. Returns the mean loss per batch.

    The model is left in training mode: when to switch to eval is the caller's
    decision, because one caller scores a validation split between epochs and
    the other does not.
    """
    model.train()
    total = 0.0
    batches = 0
    for ids, mask, labels in loader:
        optimiser.zero_grad()
        out = model(
            input_ids=ids.to(device), attention_mask=mask.to(device), labels=labels.to(device)
        )
        out.loss.backward()
        optimiser.step()
        total += float(out.loss)
        batches += 1
    return total / max(batches, 1)


def make_optimiser(model: Any, lr: float = LEARNING_RATE):
    import torch

    return torch.optim.AdamW(model.parameters(), lr=lr)


def save_text_model(model: Any, path: Path) -> None:
    """Persist either backend, with the metadata needed to load it back.

    Both models stored themselves identically: the backend name and base model
    as JSON, then either the sklearn pipeline or the HuggingFace directory.
    """
    path.mkdir(parents=True, exist_ok=True)
    (path / "meta.json").write_text(
        json.dumps({"backend": model.backend, "base_model": model.base_model}), encoding="utf-8"
    )
    if model.backend == "linear":
        import joblib

        joblib.dump(model._pipeline, path / "pipeline.joblib")
    else:  # pragma: no cover - the optional backend
        model._torch_model.save_pretrained(path / "hf")
        model._tokenizer.save_pretrained(path / "hf")


def restore_backend(model: Any, path: Path) -> Any:
    """Populate `model` from a directory written by :func:`save_text_model`.

    The two classes construct themselves differently — one needs the config,
    the other its base model name — but restoring the backend afterwards is the
    same work, so only the construction stays with each class.
    """
    if model.backend == "linear":
        import joblib

        model._pipeline = joblib.load(path / "pipeline.joblib")
    else:  # pragma: no cover - the optional backend
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model._tokenizer = AutoTokenizer.from_pretrained(path / "hf")
        model._torch_model = AutoModelForSequenceClassification.from_pretrained(path / "hf")
        model._torch_model.eval()
        if torch.cuda.is_available():
            model._torch_model = model._torch_model.cuda()
    return model

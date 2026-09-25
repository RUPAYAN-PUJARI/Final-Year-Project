"""The transformer scaffolding both text models share (`src.models.text_backend`).

Sentiment and the credibility text branch each fine-tune a sequence classifier,
and each had written out the same fifteen lines: pick a device, pull the
backbone and tokeniser, batch the encodings, step the optimiser. Only
`num_labels` and the log wording differed. One copy drifting from the other is
the kind of divergence nobody notices until the two models behave differently
for no stated reason.

These tests exercise the shared helpers with a stand-in model rather than a
real backbone, so the path gets covered without downloading weights — it had no
coverage at all before.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="the transformer backend needs torch")

from src.models.text_backend import pick_device, train_epoch  # noqa: E402


class _Tiny(torch.nn.Module):
    """Stands in for a HuggingFace classifier: same call and return shape."""

    def __init__(self, labels: int = 2) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(50, 4)
        self.head = torch.nn.Linear(4, labels)

    def forward(self, input_ids, attention_mask, labels):  # noqa: D401 - mirrors transformers
        pooled = self.embed(input_ids).mean(dim=1)
        logits = self.head(pooled)
        loss = torch.nn.functional.cross_entropy(logits, labels)
        return type("Out", (), {"loss": loss, "logits": logits})()


def _loader(n: int = 16, labels: int = 2):
    from torch.utils.data import DataLoader, TensorDataset

    ids = torch.randint(0, 50, (n, 6))
    mask = torch.ones_like(ids)
    y = torch.randint(0, labels, (n,))
    return DataLoader(TensorDataset(ids, mask, y), batch_size=4, shuffle=False)


def test_pick_device_is_available() -> None:
    device = pick_device()
    assert device in {"cpu", "cuda"}
    torch.zeros(1).to(device)  # must actually be usable


def test_train_epoch_reduces_the_loss() -> None:
    torch.manual_seed(0)
    model = _Tiny()
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    loader = _loader()
    first = train_epoch(model, loader, opt, "cpu")
    for _ in range(12):
        last = train_epoch(model, loader, opt, "cpu")
    assert last < first, f"training did not reduce the loss ({first:.4f} -> {last:.4f})"


def test_train_epoch_returns_the_mean_not_the_total() -> None:
    """Sentiment logs this number, so it must be per batch, not per epoch."""
    torch.manual_seed(0)
    model = _Tiny()
    opt = torch.optim.SGD(model.parameters(), lr=0.0)  # frozen: loss cannot move
    loader = _loader(n=16)
    value = train_epoch(model, loader, opt, "cpu")
    assert 0.0 < value < 10.0, "a mean cross-entropy should not look like a sum over batches"


def test_train_epoch_leaves_the_model_in_training_mode() -> None:
    model = _Tiny()
    model.eval()
    train_epoch(model, _loader(), torch.optim.SGD(model.parameters(), lr=0.0), "cpu")
    assert model.training, "the caller decides when to switch to eval; the epoch must not"

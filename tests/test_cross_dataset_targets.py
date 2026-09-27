"""Which corpora the cross-dataset audit covers.

The audit is the thesis's headline table, run over the shipped catalogue. It
used to take everything in the picker, and uploads joined the picker when
uploading arrived — so a scratch file or a scraped storefront would have
entered the headline table unannounced on the next run. Uploads now join only
when named.
"""

from __future__ import annotations

from types import SimpleNamespace

from src.experiments.cross_dataset import audit_targets


def entry(dataset_id: str, source: str) -> SimpleNamespace:
    return SimpleNamespace(id=dataset_id, source=source)


REGISTRY = SimpleNamespace(picker=lambda: [
    entry("amazon_fine_food", "kaggle"),
    entry("womens_clothing", "kaggle"),
    entry("upload_scratch_123", "upload"),
])


def test_by_default_only_the_shipped_catalogue_is_audited() -> None:
    assert [e.id for e in audit_targets(REGISTRY)] == ["amazon_fine_food", "womens_clothing"]


def test_an_upload_is_audited_when_named() -> None:
    chosen = audit_targets(REGISTRY, ["amazon_fine_food", "upload_scratch_123"])
    assert [e.id for e in chosen] == ["amazon_fine_food", "upload_scratch_123"]


def test_naming_restricts_the_shipped_ones_too() -> None:
    assert [e.id for e in audit_targets(REGISTRY, ["womens_clothing"])] == ["womens_clothing"]

"""Detection reported per campaign kind, not only in aggregate.

One PR-AUC over every injected review hides which manipulation the model
catches. When template campaigns joined training, a gain on them could have
masked a loss on rings or shills; broken out by kind, it cannot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.fusion import campaign_breakdown, render_report


def test_each_kind_gets_its_own_row() -> None:
    campaign = pd.Series(["ring", "ring", "template", "template", None, None], dtype="string")
    w = np.array([0.1, 0.9, 0.2, 0.3, 0.95, 0.4])
    rows = {r["campaign"]: r for r in campaign_breakdown(campaign, w)}

    assert rows["ring"]["n"] == 2 and rows["ring"]["caught"] == pytest.approx(0.5)
    assert rows["template"]["caught"] == pytest.approx(1.0)
    genuine = rows["genuine"]
    assert genuine["n"] == 2
    # For genuine reviews "caught" is the false-positive rate, and is named so.
    assert genuine["false_positive"] == pytest.approx(0.5)
    assert "caught" not in genuine


def test_the_mean_weight_is_reported_for_every_row() -> None:
    campaign = pd.Series(["shill", None], dtype="string")
    rows = campaign_breakdown(campaign, np.array([0.2, 0.8]))
    assert [r["mean_w"] for r in rows] == [pytest.approx(0.2), pytest.approx(0.8)]


def test_genuine_comes_last_and_kinds_keep_a_stable_order() -> None:
    campaign = pd.Series(["template", None, "ring", "shill", "hired"], dtype="string")
    names = [r["campaign"] for r in campaign_breakdown(campaign, np.full(5, 0.5))]
    assert names == ["ring", "shill", "hired", "template", "genuine"]


def test_the_report_carries_the_breakdown() -> None:
    campaign = pd.Series(["ring", "template", None], dtype="string")
    metrics = _metrics(by_campaign=campaign_breakdown(campaign, np.array([0.1, 0.2, 0.9])))
    text = render_report(metrics, title="t", plan_label="p")
    assert "## Detection by campaign kind" in text
    assert "| template |" in text


def test_a_report_without_it_still_renders() -> None:
    """Metrics written before the breakdown existed must still render."""
    assert "Detection by campaign kind" not in render_report(_metrics(), title="t", plan_label="p")


def _metrics(**extra) -> dict:
    branch = {k: 0.5 for k in ("roc_auc", "pr_auc", "f1", "precision", "recall", "ece", "brier", "mce")}
    branch["positive_rate"] = 0.08
    return {
        "branches": {"tabular_only": branch, "text_only": branch, "fused_uncalibrated": branch},
        "n_features": 39, "tabular_backend": "lightgbm", "text_backend": "linear",
        "n_train": 1, "n_calibration": 1, "n_test": 1,
        **{k: 0.5 for k in ("roc_auc", "pr_auc", "f1", "precision", "recall", "ece", "brier", "mce")},
        "fusion_coefficients": {"p_tabular": 1.0, "p_text": 1.0, "intercept": 0.0},
        "weight_range": [0.0, 1.0, 0.5],
        "feature_importance": [],
        **extra,
    }

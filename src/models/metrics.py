"""Classification and calibration metrics (BUILD_SPEC §7.3.5, §8.4).

Calibration is not decorative here. A credibility score is used directly as a
weight in a weighted mean, so ``w = 0.8`` has to *mean* "eight times in ten this
review is genuine". An uncalibrated score that merely ranks correctly will still
produce the wrong Δ, and no AUC will reveal that.

PR-AUC is reported alongside ROC-AUC throughout: under the class imbalance this
task has, ROC-AUC flatters a model that PR-AUC exposes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_BINS = 10


@dataclass
class ReliabilityCurve:
    bin_edges: np.ndarray
    bin_centres: np.ndarray
    mean_predicted: np.ndarray
    observed_frequency: np.ndarray
    counts: np.ndarray

    def as_dict(self) -> dict:
        return {
            "bin_centres": self.bin_centres.tolist(),
            "mean_predicted": self.mean_predicted.tolist(),
            "observed_frequency": self.observed_frequency.tolist(),
            "counts": self.counts.tolist(),
        }


def reliability_curve(y_true: np.ndarray, p: np.ndarray, bins: int = DEFAULT_BINS) -> ReliabilityCurve:
    """Equal-width binning of predicted probability against observed frequency."""
    y_true = np.asarray(y_true, dtype="float64")
    p = np.asarray(p, dtype="float64")
    edges = np.linspace(0.0, 1.0, bins + 1)
    # np.digitize puts p == 1.0 in an overflow bin; fold it back into the last.
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)

    mean_pred = np.full(bins, np.nan)
    observed = np.full(bins, np.nan)
    counts = np.zeros(bins, dtype="int64")
    for b in range(bins):
        mask = idx == b
        counts[b] = int(mask.sum())
        if counts[b]:
            mean_pred[b] = p[mask].mean()
            observed[b] = y_true[mask].mean()

    return ReliabilityCurve(
        bin_edges=edges,
        bin_centres=(edges[:-1] + edges[1:]) / 2,
        mean_predicted=mean_pred,
        observed_frequency=observed,
        counts=counts,
    )


def expected_calibration_error(y_true: np.ndarray, p: np.ndarray, bins: int = DEFAULT_BINS) -> float:
    """ECE: count-weighted mean gap between predicted and observed frequency."""
    curve = reliability_curve(y_true, p, bins)
    populated = curve.counts > 0
    if not populated.any():
        return float("nan")
    gaps = np.abs(curve.mean_predicted[populated] - curve.observed_frequency[populated])
    weights = curve.counts[populated] / curve.counts.sum()
    return float((gaps * weights).sum())


def maximum_calibration_error(y_true: np.ndarray, p: np.ndarray, bins: int = DEFAULT_BINS) -> float:
    curve = reliability_curve(y_true, p, bins)
    populated = curve.counts > 0
    if not populated.any():
        return float("nan")
    return float(np.abs(curve.mean_predicted[populated] - curve.observed_frequency[populated]).max())


@dataclass
class ClassificationReport:
    roc_auc: float
    pr_auc: float
    f1: float
    precision: float
    recall: float
    ece: float
    mce: float
    brier: float
    threshold: float
    n: int
    positive_rate: float
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "f1": self.f1,
            "precision": self.precision,
            "recall": self.recall,
            "ece": self.ece,
            "mce": self.mce,
            "brier": self.brier,
            "threshold": self.threshold,
            "n": self.n,
            "positive_rate": self.positive_rate,
            **self.extra,
        }


def evaluate_binary(
    y_true: np.ndarray, p: np.ndarray, *, threshold: float = 0.5, bins: int = DEFAULT_BINS
) -> ClassificationReport:
    """Full credibility metric set for one split."""
    y_true = np.asarray(y_true, dtype="int64")
    p = np.asarray(p, dtype="float64")
    y_pred = (p >= threshold).astype("int64")

    single_class = len(np.unique(y_true)) < 2
    return ClassificationReport(
        roc_auc=float("nan") if single_class else float(roc_auc_score(y_true, p)),
        pr_auc=float("nan") if single_class else float(average_precision_score(y_true, p)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        ece=expected_calibration_error(y_true, p, bins),
        mce=maximum_calibration_error(y_true, p, bins),
        brier=float(brier_score_loss(y_true, p)),
        threshold=threshold,
        n=int(y_true.size),
        positive_rate=float(y_true.mean()) if y_true.size else float("nan"),
    )


def best_f1_threshold(y_true: np.ndarray, p: np.ndarray, steps: int = 101) -> tuple[float, float]:
    """Threshold maximising F1. Chosen on calibration data, never on test."""
    y_true = np.asarray(y_true, dtype="int64")
    p = np.asarray(p, dtype="float64")
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, steps):
        score = f1_score(y_true, (p >= t).astype("int64"), zero_division=0)
        if score > best_f1:
            best_t, best_f1 = float(t), float(score)
    return best_t, best_f1

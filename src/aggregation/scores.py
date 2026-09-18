"""Trust-weighted aggregation (BUILD_SPEC §7.5, §1.3).

For reviews indexed by ``i`` with sentiment ``s_i ∈ [-1, 1]`` and credibility
weight ``w_i ∈ [0, 1]``::

    S_naive = Σ s_i / n
    S_trust = Σ (w_i · s_i) / Σ w_i
    Δ       = S_naive − S_trust        # manipulation index
    E       = Σ (1 − w_i) / n          # manipulation exposure

Δ is the deliverable. Read it as: *this is how far the visible score sits from
what the credible reviews actually say, in sentiment units.* A positive Δ means
the corpus is inflated; a negative Δ means it has been bombed.

Degenerate cases are handled explicitly rather than left to produce a NaN:

* ``Σw ≈ 0`` — every review distrusted. There is no credible subset to average,
  so ``S_trust`` is ``None`` with a stated reason, never a division by zero.
* ``n < min_reviews_for_confidence`` — a result is still returned, flagged
  low-confidence. Twelve reviews cannot support a precise claim and the
  interface must not imply otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

#: Below this, the weight sum is treated as zero rather than divided by.
WEIGHT_EPSILON = 1e-9

DEFAULT_MIN_REVIEWS = 5


def _as_array(x: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype="float64").ravel()
    if arr.size and not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values; aggregation refuses to guess")
    return arr


def _check_pair(s: np.ndarray, w: np.ndarray) -> None:
    if s.shape != w.shape:
        raise ValueError(f"s and w must be the same length, got {s.shape} and {w.shape}")
    if w.size and (w.min() < 0 or w.max() > 1):
        raise ValueError(f"weights must lie in [0, 1], got [{w.min():.4f}, {w.max():.4f}]")


def naive_sentiment(s: Sequence[float] | np.ndarray) -> float | None:
    """Unweighted mean — what a conventional star average reports."""
    arr = _as_array(s, "s")
    if arr.size == 0:
        return None
    return float(arr.mean())


def trust_weighted_sentiment(
    s: Sequence[float] | np.ndarray, w: Sequence[float] | np.ndarray
) -> float | None:
    """Credibility-weighted mean. ``None`` when no credible weight remains."""
    s_arr, w_arr = _as_array(s, "s"), _as_array(w, "w")
    _check_pair(s_arr, w_arr)
    if s_arr.size == 0:
        return None
    total = w_arr.sum()
    if total <= WEIGHT_EPSILON:
        return None
    return float((w_arr * s_arr).sum() / total)


def manipulation_index(
    s: Sequence[float] | np.ndarray, w: Sequence[float] | np.ndarray
) -> float | None:
    """Δ = S_naive − S_trust."""
    naive = naive_sentiment(s)
    trust = trust_weighted_sentiment(s, w)
    if naive is None or trust is None:
        return None
    return float(naive - trust)


def manipulation_exposure(w: Sequence[float] | np.ndarray) -> float | None:
    """E = mean(1 − w): the share of the corpus the model does not trust."""
    arr = _as_array(w, "w")
    if arr.size == 0:
        return None
    return float((1.0 - arr).mean())


def hard_filter_sentiment(
    s: Sequence[float] | np.ndarray, w: Sequence[float] | np.ndarray, threshold: float = 0.5
) -> float | None:
    """Discard-then-average, for the §8.2 comparison against soft weighting.

    This is the obvious alternative to weighting, and the ablation tests whether
    it is actually worse rather than assuming so.
    """
    s_arr, w_arr = _as_array(s, "s"), _as_array(w, "w")
    _check_pair(s_arr, w_arr)
    kept = s_arr[w_arr >= threshold]
    if kept.size == 0:
        return None
    return float(kept.mean())


@dataclass
class AggregateResult:
    """Everything the API's `/report` endpoint needs for one product."""

    review_count: int
    naive: float | None
    trust_weighted: float | None
    manipulation_index: float | None
    manipulation_exposure: float | None
    hard_filtered: float | None = None
    confidence: str = "high"
    note: str | None = None
    ci_95: tuple[float, float] | None = None
    weight_stats: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "naive": self.naive,
            "trust_weighted": self.trust_weighted,
            "manipulation_index": self.manipulation_index,
            "manipulation_exposure": self.manipulation_exposure,
            "hard_filtered": self.hard_filtered,
            "ci_95": list(self.ci_95) if self.ci_95 else None,
            "confidence": self.confidence,
            "note": self.note,
            "weight_stats": self.weight_stats,
        }


def aggregate(
    s: Sequence[float] | np.ndarray,
    w: Sequence[float] | np.ndarray,
    *,
    min_reviews: int = DEFAULT_MIN_REVIEWS,
    hard_filter_threshold: float = 0.5,
) -> AggregateResult:
    """Compute every headline number with its confidence caveats attached."""
    s_arr, w_arr = _as_array(s, "s"), _as_array(w, "w")
    _check_pair(s_arr, w_arr)
    n = int(s_arr.size)

    if n == 0:
        return AggregateResult(
            review_count=0,
            naive=None,
            trust_weighted=None,
            manipulation_index=None,
            manipulation_exposure=None,
            confidence="none",
            note="No reviews for this product.",
        )

    total_weight = float(w_arr.sum())
    naive = naive_sentiment(s_arr)
    trust = trust_weighted_sentiment(s_arr, w_arr)
    exposure = manipulation_exposure(w_arr)

    note: str | None = None
    if trust is None:
        confidence = "none"
        note = (
            "Every review in this corpus was assigned negligible credibility, so there is no "
            "trustworthy subset left to average. Δ cannot be computed."
        )
    elif n < min_reviews:
        confidence = "low"
        note = (
            f"Only {n} reviews. This estimate is reported for completeness; the interval around "
            "it is wide enough that the point value should not be read as precise."
        )
    elif n < 30:
        confidence = "medium"
    else:
        confidence = "high"

    return AggregateResult(
        review_count=n,
        naive=naive,
        trust_weighted=trust,
        manipulation_index=None if trust is None else float(naive - trust),
        manipulation_exposure=exposure,
        hard_filtered=hard_filter_sentiment(s_arr, w_arr, hard_filter_threshold),
        confidence=confidence,
        note=note,
        weight_stats={
            "mean": float(w_arr.mean()),
            "median": float(np.median(w_arr)),
            "min": float(w_arr.min()),
            "max": float(w_arr.max()),
            "sum": total_weight,
            "share_below_half": float((w_arr < 0.5).mean()),
        },
    )

"""Bootstrap confidence intervals for Δ (BUILD_SPEC §7.5).

**Resample reviews, not features.** Resampling the feature matrix would hold the
corpus composition fixed and produce intervals that are far too narrow — the
symptom listed in §13. What is uncertain here is *which reviews this product
happens to have*, so that is what gets resampled.

A product with twelve reviews must come back with a visibly wide interval. That
is not a defect to be smoothed away; it is the honest statement that twelve
reviews cannot pin Δ down.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.aggregation.scores import WEIGHT_EPSILON, _as_array, _check_pair

#: Cap on the resample matrix, in elements. Chunking keeps peak memory flat
#: whether the product has 12 reviews or 200,000.
MAX_CHUNK_ELEMENTS = 4_000_000


@dataclass(frozen=True)
class BootstrapResult:
    delta_ci: tuple[float, float]
    naive_ci: tuple[float, float]
    trust_ci: tuple[float, float]
    delta_std: float
    iterations: int
    degenerate_resamples: int

    def as_dict(self) -> dict:
        return {
            "delta_ci": list(self.delta_ci),
            "naive_ci": list(self.naive_ci),
            "trust_ci": list(self.trust_ci),
            "delta_std": self.delta_std,
            "iterations": self.iterations,
            "degenerate_resamples": self.degenerate_resamples,
        }


def bootstrap_delta(
    s: Sequence[float] | np.ndarray,
    w: Sequence[float] | np.ndarray,
    *,
    iterations: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapResult | None:
    """Percentile bootstrap over Δ, S_naive and S_trust.

    Returns ``None`` when there is nothing to resample (no reviews, or no
    resample retains any credible weight).
    """
    s_arr, w_arr = _as_array(s, "s"), _as_array(w, "w")
    _check_pair(s_arr, w_arr)
    n = s_arr.size
    if n == 0 or iterations <= 0:
        return None

    rng = np.random.default_rng(seed)
    chunk = max(1, min(iterations, MAX_CHUNK_ELEMENTS // max(n, 1)))

    deltas: list[np.ndarray] = []
    naives: list[np.ndarray] = []
    trusts: list[np.ndarray] = []
    degenerate = 0
    remaining = iterations

    while remaining > 0:
        size = min(chunk, remaining)
        idx = rng.integers(0, n, size=(size, n))
        s_boot = s_arr[idx]
        w_boot = w_arr[idx]

        naive = s_boot.mean(axis=1)
        weight_sum = w_boot.sum(axis=1)
        usable = weight_sum > WEIGHT_EPSILON
        degenerate += int((~usable).sum())

        trust = np.full(size, np.nan)
        np.divide(
            (w_boot * s_boot).sum(axis=1), weight_sum, out=trust, where=usable
        )

        naives.append(naive[usable])
        trusts.append(trust[usable])
        deltas.append(naive[usable] - trust[usable])
        remaining -= size

    delta = np.concatenate(deltas)
    if delta.size == 0:
        return None

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return BootstrapResult(
        delta_ci=(float(np.percentile(delta, lo)), float(np.percentile(delta, hi))),
        naive_ci=tuple(float(v) for v in np.percentile(np.concatenate(naives), [lo, hi])),
        trust_ci=tuple(float(v) for v in np.percentile(np.concatenate(trusts), [lo, hi])),
        delta_std=float(delta.std(ddof=1)) if delta.size > 1 else 0.0,
        iterations=int(delta.size),
        degenerate_resamples=degenerate,
    )

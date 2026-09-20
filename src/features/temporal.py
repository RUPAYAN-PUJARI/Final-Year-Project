"""Temporal features (BUILD_SPEC §7.2.3).

Organic reviews arrive as a slow, noisy trickle. Bought reviews arrive in
batches, because they are bought in batches. These features describe where a
review sits in its product's arrival history and what that history looks like.

``tmp_bimodality`` is the interesting one: honest accumulation produces a
J-curve, while a product with both an organic population and an injected one
produces two humps. Sarle's coefficient puts a number on that.

Also here, though not a feature: :func:`detect_change_points`, a CUSUM scan
over a product's daily mean sentiment. It powers the timeline view's change
markers, which is what makes the dashboard useful to a brand rather than only
to a shopper.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import Config
from src.features.base import FeatureExtractor
from src.logging_conf import get_logger

log = get_logger(__name__)

FEATURES = [
    "tmp_arrival_zscore",
    "tmp_in_burst",
    "tmp_rating_entropy",
    "tmp_bimodality",
    "tmp_reviewer_min_iat",
    "tmp_dow",
    "tmp_hour",
]

BURST_Z = 3.0
WINDOW_DAYS = 7
BASELINE_DAYS = 90

#: A reviewer with one review has no inter-arrival time. Filling with the
#: training median would make singletons look like average posters; this
#: constant says "no evidence of rapid posting", which is what we actually know.
SINGLETON_IAT_MINUTES = 365.0 * 24 * 60


def rating_entropy(counts: np.ndarray) -> float:
    """Shannon entropy (bits) of a rating histogram."""
    total = counts.sum()
    if total <= 0:
        return np.nan
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def bimodality_coefficient(values: np.ndarray) -> float:
    """Sarle's bimodality coefficient. Above ~0.555 suggests two modes."""
    x = np.asarray(values, dtype="float64")
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4:
        return np.nan
    sd = x.std(ddof=1)
    if sd == 0:
        return np.nan
    z = (x - x.mean()) / sd
    g1 = (n / ((n - 1) * (n - 2))) * np.sum(z**3)
    g2 = ((n * (n + 1)) / ((n - 1) * (n - 2) * (n - 3))) * np.sum(z**4) - (
        3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    )
    denom = g2 + (3 * (n - 1) ** 2) / ((n - 2) * (n - 3))
    if denom == 0:
        return np.nan
    return float((g1**2 + 1) / denom)


def arrival_zscores(days: pd.Series) -> pd.Series:
    """Z-score of each day's 7-day arrival count against a trailing 90-day baseline.

    Indexed by day, so callers map it back onto reviews. The baseline window is
    shifted by the window width so that a spike is not compared against itself.
    """
    counts = days.value_counts().sort_index()
    if counts.empty:
        return pd.Series(dtype="float64")

    full = counts.reindex(
        pd.date_range(counts.index.min(), counts.index.max(), freq="D", tz=counts.index.tz), fill_value=0
    )
    window = full.rolling(WINDOW_DAYS, min_periods=1).sum()
    baseline = window.shift(WINDOW_DAYS)
    mean = baseline.rolling(BASELINE_DAYS, min_periods=WINDOW_DAYS).mean()
    std = baseline.rolling(BASELINE_DAYS, min_periods=WINDOW_DAYS).std()

    z = (window - mean) / std.replace(0.0, np.nan)
    # Early days have no trailing baseline; treat them as unremarkable rather
    # than as anomalies, since "we cannot tell" is not "suspicious".
    return z.fillna(0.0)


class TemporalExtractor(FeatureExtractor):
    family = "temporal"
    feature_names = FEATURES
    requirements = {
        "tmp_arrival_zscore": ("product_id", "timestamp"),
        "tmp_in_burst": ("product_id", "timestamp"),
        "tmp_rating_entropy": ("product_id",),
        "tmp_bimodality": ("product_id",),
        "tmp_reviewer_min_iat": ("reviewer_id", "timestamp"),
        "tmp_dow": ("timestamp",),
        "tmp_hour": ("time_of_day",),
    }

    def __init__(self, cfg: Config, features: list[str] | None = None) -> None:
        super().__init__(features)
        self.cfg = cfg

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.reset_index(drop=True)
        out = pd.DataFrame(index=range(len(work)))

        if self.wants("tmp_dow"):
            out["tmp_dow"] = work["timestamp"].dt.dayofweek.astype("float64").to_numpy()
        if self.wants("tmp_hour"):
            out["tmp_hour"] = work["timestamp"].dt.hour.astype("float64").to_numpy()
        if self.wants_any("tmp_arrival_zscore", "tmp_in_burst"):
            z = self._arrival(work.assign(day=work["timestamp"].dt.floor("D")))
            if self.wants("tmp_arrival_zscore"):
                out["tmp_arrival_zscore"] = z
            if self.wants("tmp_in_burst"):
                out["tmp_in_burst"] = (z > BURST_Z).astype("float64")
        if self.wants_any("tmp_rating_entropy", "tmp_bimodality"):
            entropy, bimodality = self._rating_shape(work)
            if self.wants("tmp_rating_entropy"):
                out["tmp_rating_entropy"] = entropy
            if self.wants("tmp_bimodality"):
                out["tmp_bimodality"] = bimodality
        if self.wants("tmp_reviewer_min_iat"):
            out["tmp_reviewer_min_iat"] = self._min_iat(work)
        return out[self.active]

    def _arrival(self, work: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(work), dtype="float64")
        for _, rows in work.groupby("product_id", sort=False).indices.items():
            sub = work.iloc[rows]
            z = arrival_zscores(sub["day"])
            if z.empty:
                continue
            out[rows] = z.reindex(sub["day"]).to_numpy()
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def _rating_shape(self, work: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        entropy = np.full(len(work), np.nan)
        bimodal = np.full(len(work), np.nan)
        for _, rows in work.groupby("product_id", sort=False).indices.items():
            ratings = work["rating"].to_numpy()[rows]
            counts = np.bincount(ratings.astype(int), minlength=6)[1:6]
            entropy[rows] = rating_entropy(counts)
            bimodal[rows] = bimodality_coefficient(ratings)
        return entropy, bimodal

    def _min_iat(self, work: pd.DataFrame) -> np.ndarray:
        """Smallest gap between consecutive reviews by the same reviewer, in minutes."""
        ordered = work.sort_values(["reviewer_id", "timestamp"])
        deltas = ordered.groupby("reviewer_id", sort=False)["timestamp"].diff().dt.total_seconds() / 60.0
        min_gap = deltas.groupby(ordered["reviewer_id"]).transform("min")
        aligned = min_gap.reindex(work.index)
        return aligned.fillna(SINGLETON_IAT_MINUTES).to_numpy(dtype="float64")


# ---------------------------------------------------------------------------
# CUSUM change-point detection (timeline view, §7.8)
# ---------------------------------------------------------------------------


def detect_change_points(
    series: pd.Series, threshold: float = 4.0, drift: float = 0.5, min_points: int = 14
) -> list[pd.Timestamp]:
    """Two-sided CUSUM over a daily series; returns the dates where it trips.

    `drift` is the allowance in standard deviations before a deviation starts
    accumulating, which keeps ordinary day-to-day noise from registering.
    """
    s = series.dropna()
    if len(s) < min_points:
        return []
    values = s.to_numpy(dtype="float64")
    mean = values.mean()
    sd = values.std(ddof=1)
    if sd == 0 or not np.isfinite(sd):
        return []

    z = (values - mean) / sd
    pos = neg = 0.0
    points: list[pd.Timestamp] = []
    for i, zi in enumerate(z):
        pos = max(0.0, pos + zi - drift)
        neg = min(0.0, neg + zi + drift)
        if pos > threshold or neg < -threshold:
            points.append(s.index[i])
            pos = neg = 0.0  # reset after a detection so one shift fires once
    return points


def daily_series(df: pd.DataFrame, sentiment: pd.Series | None = None) -> pd.DataFrame:
    """Daily volume, mean rating, mean sentiment and burst flags for one product."""
    work = df.copy()
    work["day"] = work["timestamp"].dt.floor("D")
    grouped = work.groupby("day")

    out = pd.DataFrame(
        {
            "review_count": grouped.size(),
            "mean_rating": grouped["rating"].mean(),
        }
    )
    if sentiment is not None:
        work["_s"] = sentiment.reindex(work["review_id"].to_numpy()).to_numpy()
        out["mean_sentiment"] = work.groupby("day")["_s"].mean()

    z = arrival_zscores(work["day"])
    out["arrival_zscore"] = z.reindex(out.index).fillna(0.0)
    out["in_burst"] = out["arrival_zscore"] > BURST_Z
    return out

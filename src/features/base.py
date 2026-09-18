"""Feature extractor interface (BUILD_SPEC §7.2).

Contract
--------

``fit`` may only ever see the **training split**, and it may only learn
*parameters* — imputation values, clipping bounds, scaler statistics. It must
never learn anything label-derived, and it must never see calibration or test
rows. ``tests/test_features_base.py`` enforces both halves of that.

``transform`` computes contextual statistics **within the frame it is given**.
The pipeline passes the whole corpus, because product- and graph-level context
(how many reviewers a product has, whether a review arrived during a spike) is
a property of the datum that is equally available at inference time, not a
label-derived quantity. Reviewer-level aggregates never cross a split boundary
in any case, because splits are reviewer-disjoint (§7.3.4).

Missing values are imputed with the **training-split median**, recorded per
feature in :attr:`FeatureExtractor.imputation_`, and reported in
``reports/tables/feature_imputation.md``. Nothing is filled silently (§12.7).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Self

import numpy as np
import pandas as pd

from src.logging_conf import get_logger

log = get_logger(__name__)

INDEX = "review_id"


class NotFittedError(RuntimeError):
    pass


class FeatureExtractor(ABC):
    """Base class for the four feature families."""

    family: str = "base"
    feature_names: list[str] = []

    def __init__(self) -> None:
        self.imputation_: dict[str, float] = {}
        self.imputed_counts_: dict[str, int] = {}
        self._fitted = False

    # -- to implement ------------------------------------------------------

    @abstractmethod
    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Raw feature computation. May emit NaN; imputation happens after."""

    def _fit_extra(self, df: pd.DataFrame) -> None:
        """Optional hook for family-specific fitted state."""

    # -- public API --------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> Self:
        """Learn imputation parameters from the training split only."""
        raw = self._compute(df)
        self._fit_extra(df)
        self.imputation_ = {
            col: float(np.nanmedian(v)) if np.isfinite(v := _finite(raw[col])).any() else 0.0
            for col in raw.columns
        }
        self._fitted = True
        log.debug("%s: fitted on %d rows, %d features", self.family, len(df), len(raw.columns))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute features for `df`. Never mutates fitted state."""
        if not self._fitted:
            raise NotFittedError(
                f"{type(self).__name__}.transform called before fit. Fit on the training split first "
                "(BUILD_SPEC §7.2)."
            )
        raw = self._compute(df)
        return self._impute(raw, df)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def fit_transform_corpus(self, df: pd.DataFrame, train_mask: np.ndarray) -> pd.DataFrame:
        """Single-pass path used by the pipeline.

        Computes features once over the whole corpus — which is the context the
        pipeline always wants, and the one available at inference time — then
        derives imputation parameters from the **training rows only**. Fitting
        and transforming separately would compute the expensive relational pass
        twice for an identical result.
        """
        raw = self._compute(df)
        self._fit_extra(df[train_mask])
        self.imputation_ = {
            col: float(np.nanmedian(v)) if (v := _finite(raw[col][train_mask])).size else 0.0
            for col in raw.columns
        }
        self._fitted = True
        return self._impute(raw, df)

    # -- helpers -----------------------------------------------------------

    def _impute(self, raw: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
        out = raw.copy()
        counts: dict[str, int] = {}
        for col in out.columns:
            values = pd.to_numeric(out[col], errors="coerce").astype("float64")
            bad = ~np.isfinite(values.to_numpy())
            n_bad = int(bad.sum())
            if n_bad:
                fill = self.imputation_.get(col, 0.0)
                values = values.mask(bad, fill)
                counts[col] = n_bad
            out[col] = values

        # transform() is const with respect to fitted parameters; only the
        # diagnostic counter moves, and it is never read by the model.
        self.imputed_counts_ = counts
        if counts:
            log.debug("%s: imputed %s", self.family, counts)

        out.index = pd.Index(df[INDEX].to_numpy(), name=INDEX)
        assert np.isfinite(out.to_numpy(dtype="float64")).all(), (
            f"{self.family}: non-finite values survived imputation"
        )
        return out[self.feature_names] if self.feature_names else out

    def describe_imputation(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "family": self.family,
                    "feature": k,
                    "fill_value": v,
                    "rows_imputed": self.imputed_counts_.get(k, 0),
                }
                for k, v in self.imputation_.items()
            ]
        )


def _finite(s: pd.Series) -> np.ndarray:
    a = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64")
    return a[np.isfinite(a)]


def safe_divide(num: np.ndarray | pd.Series, den: np.ndarray | pd.Series, fill: float = 0.0) -> np.ndarray:
    """Elementwise division that yields `fill` instead of inf/NaN on a zero denominator."""
    num = np.asarray(num, dtype="float64")
    den = np.asarray(den, dtype="float64")
    out = np.full(num.shape, fill, dtype="float64")
    ok = den != 0
    np.divide(num, den, out=out, where=ok)
    return np.where(np.isfinite(out), out, fill)

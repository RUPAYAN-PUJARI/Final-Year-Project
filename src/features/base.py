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
feature in :attr:`FeatureExtractor.imputation_`, and reported in the feature
report. Nothing is filled silently (§12.7).

That covers a value missing on *some* rows: a product too young for an arrival
baseline, a review too short for a readability score. A field missing on the
*corpus* is a different thing, and imputation is the wrong answer to it. Every
feature declares the fields it reads in :attr:`FeatureExtractor.requirements`.
:mod:`src.features.plan` uses those declarations to decide what runs, and
:meth:`FeatureExtractor._check_inputs` refuses to compute any feature whose
input is not actually there (SPEC_v3 §2.1).
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from typing import Self, Sequence

import numpy as np
import pandas as pd

from src.config import Config
from src.logging_conf import get_logger

log = get_logger(__name__)

INDEX = "review_id"


#: Data token -> the contract column that supplies it.
TOKEN_COLUMNS = {
    "reviewer_id": "reviewer_id",
    "product_id": "product_id",
    "timestamp": "timestamp",
    "time_of_day": "timestamp",
    "verified_flag": "verified_purchase",
    "helpful_votes": "helpful_votes",
    "category": "product_category",
}


class NotFittedError(RuntimeError):
    pass


class FeatureInputMissing(ValueError):
    """A feature was asked for whose input field is not in the frame.

    Raised instead of imputing: a whole column filled from a training median is
    a constant, and a constant presented as a measurement is the silent zero
    SPEC_v3 §2.1 forbids.
    """


class FeatureExtractor(ABC):
    """Base class for the four feature families."""

    family: str = "base"
    #: Every feature this family can produce, in specification order.
    feature_names: list[str] = []
    #: feature -> tokens it reads (see :mod:`src.features.plan`). A feature
    #: absent here reads only the review text and rating.
    requirements: dict[str, tuple[str, ...]] = {}

    def __init__(self, features: Sequence[str] | None = None) -> None:
        self.active: list[str] = list(self.feature_names if features is None else features)
        unknown = [f for f in self.active if f not in self.feature_names]
        if unknown:
            raise ValueError(f"{unknown} is not a {self.family} feature; choose from {self.feature_names}")
        self.imputation_: dict[str, float] = {}
        self.imputed_counts_: dict[str, int] = {}
        self._fitted = False

    def wants(self, feature: str) -> bool:
        return feature in self.active

    def wants_any(self, *features: str) -> bool:
        return any(f in self.active for f in features)

    # -- to implement ------------------------------------------------------

    @abstractmethod
    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute the columns in :attr:`active`. May emit NaN; imputation follows."""

    def _check_inputs(self, df: pd.DataFrame) -> None:
        """Refuse to compute a feature whose declared input is absent."""
        for feature in self.active:
            for token in self.requirements.get(feature, ()):
                column = TOKEN_COLUMNS.get(token)
                if column is None:
                    continue  # runtime tokens are checked by the family itself
                if column not in df.columns or df[column].isna().any():
                    n_null = len(df) if column not in df.columns else int(df[column].isna().sum())
                    raise FeatureInputMissing(
                        f"{self.family}: {feature} reads {column}, which is null on {n_null} of "
                        f"{len(df)} rows. The feature plan should have skipped it (SPEC_v3 §2.1)."
                    )
                if token == "time_of_day" and len(df):
                    ts = df[column]
                    if bool((ts == ts.dt.normalize()).all()):
                        raise FeatureInputMissing(
                            f"{self.family}: {feature} reads the time of day, but every timestamp "
                            "sits at midnight; the corpus has day resolution only."
                        )

    def _computed(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check_inputs(df)
        raw = self._compute(df)
        if list(raw.columns) != self.active:
            raise AssertionError(
                f"{self.family}: computed {list(raw.columns)}, expected exactly {self.active}"
            )
        return raw

    def _fit_extra(self, df: pd.DataFrame) -> None:
        """Optional hook for family-specific fitted state."""

    # -- public API --------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> Self:
        """Learn imputation parameters from the training split only."""
        raw = self._computed(df)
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
        raw = self._computed(df)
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
        raw = self._computed(df)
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
        return out[self.active]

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


class EmbeddingAwareExtractor(FeatureExtractor):
    """An extractor that reads the corpus's sentence embeddings.

    Two families need them: behavioural, for a reviewer's similarity to their
    own other reviews, and relational, for near-duplicate text across the
    corpus. Both also need the review ids the embedding matrix is keyed by.
    The constructor lives here so that how embeddings reach an extractor is
    defined once and cannot be changed for one family and forgotten in the
    other.
    """

    def __init__(
        self,
        cfg: Config,
        embeddings: np.ndarray | None = None,
        embedding_ids: pd.Index | None = None,
        features: list[str] | None = None,
    ) -> None:
        super().__init__(features)
        self.cfg = cfg
        self.embeddings = embeddings
        self.embedding_ids = embedding_ids


#: Digest width for content-addressed cache keys. 12 bytes is ample to key a
#: corpus and keeps the parquet index small.
CONTENT_HASH_BYTES = 12


def content_hash(text: str) -> str:
    """Stable hash of a review body, used to key every content-addressed cache.

    Not `hash()`, which is salted per process and so would miss on every run.

    Stated once because the embedding and perplexity caches must agree on it:
    were the two ever to drift apart, each would silently stop finding entries
    the other had written and quietly recompute the whole corpus.
    """
    return hashlib.blake2b(text.encode("utf-8"), digest_size=CONTENT_HASH_BYTES).hexdigest()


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

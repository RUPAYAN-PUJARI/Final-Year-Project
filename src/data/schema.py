"""The canonical review contract.

Every dataset adapter emits these columns with these dtypes. What changed from
BUILD_SPEC §5 (superseded by SPEC_v3): reviewer id, timestamp, product id,
verified flag, helpful votes and category are no longer universally required. Whether a
corpus carries each one is declared in its
:class:`~src.datasets.base.DatasetCapabilities`, and the declaration is binding
in both directions:

* a field the corpus **has** may never be null on a validated row;
* a field the corpus **lacks** must be null on every row. It is never filled
  with a placeholder, because a placeholder is exactly the silent zero that
  would corrupt the feature families downstream (SPEC_v3 §2.1).

Without a declaration, a capability-governed column must still be all-or-
nothing. A reviewer id present on some rows and null on others is always a bug:
the reviewer-disjoint split cannot place a null reviewer safely.

Validation uses `pandera` when installed and an equivalent built-in validator
otherwise. Both raise :class:`SchemaError` listing every violation found.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.compat import HAS_PANDERA

if TYPE_CHECKING:
    from src.datasets.base import DatasetCapabilities

#: column -> pandas dtype
COLUMNS: dict[str, str] = {
    "review_id": "string",
    "product_id": "string",
    "reviewer_id": "string",
    "rating": "float64",
    "title": "string",
    "body": "string",
    "timestamp": "datetime64[ns, UTC]",
    "verified_purchase": "boolean",
    "helpful_votes": "Int64",
    "product_category": "string",
    "source": "string",
    "is_synthetic": "bool",
    "label_weak": "Int64",
}

#: Never null, on any corpus.
ALWAYS_REQUIRED = ("review_id", "rating", "body", "source")

#: column -> capability flag that governs whether the corpus has it.
GOVERNED = {
    "reviewer_id": "has_reviewer_id",
    "product_id": "has_product_id",
    "timestamp": "has_timestamp",
    "verified_purchase": "has_verified_flag",
    "helpful_votes": "has_helpful_votes",
    "product_category": "has_category",
    "label_weak": "has_weak_labels",
}

#: `source` for rows this project generated (the §8.1 injection), never a corpus id.
INJECTION_SOURCE = "injection"


class SchemaError(ValueError):
    """Raised when a DataFrame violates the review contract."""

    def __init__(self, message: str, failures: list[str] | None = None) -> None:
        self.failures = failures or []
        super().__init__(message + ("\n  - " + "\n  - ".join(self.failures) if self.failures else ""))


def coerce(df: pd.DataFrame, capabilities: "DatasetCapabilities | None" = None) -> pd.DataFrame:
    """Cast into contract dtypes.

    Absent columns are created **null**, never with a default value: an
    absent helpful-vote count is "unknown", not zero. The one exception is
    ``is_synthetic``, which is a fact about this project rather than about the
    corpus: a row loaded from a dataset was not generated here.
    """
    out = df.copy()
    for col in COLUMNS:
        if col not in out.columns:
            out[col] = False if col == "is_synthetic" else pd.NA

    for col, dtype in COLUMNS.items():
        if dtype.startswith("datetime64"):
            out[col] = _to_utc_ns(out[col])
        elif dtype == "Int64":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
        elif dtype == "float64":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        elif dtype == "boolean":
            out[col] = out[col].map(_to_bool).astype("boolean")
        elif dtype == "bool":
            out[col] = out[col].map(_to_bool).fillna(False).astype(bool)
        else:  # string
            s = out[col].astype("string")
            out[col] = s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    rest = [c for c in out.columns if c not in COLUMNS]
    return out[list(COLUMNS) + rest]


def empty_frame() -> pd.DataFrame:
    """An empty DataFrame with the exact contract dtypes."""
    return coerce(pd.DataFrame({c: pd.Series(dtype="object") for c in COLUMNS}))


def _to_utc_ns(s: pd.Series) -> pd.Series:
    """Timezone-aware UTC at nanosecond resolution.

    pandas 2.x keeps the source resolution (`datetime64[s, UTC]` from an
    epoch-seconds column, say), which then fails the dtype check. Timestamps
    outside the ns range become NaT and are dropped as unparseable by
    :mod:`src.data.normalise` rather than silently clipped.
    """
    ts = pd.to_datetime(s, errors="coerce", utc=True)
    if isinstance(ts.dtype, pd.DatetimeTZDtype) and ts.dtype.unit != "ns":
        try:
            return ts.dt.as_unit("ns")
        except (ValueError, OverflowError, pd.errors.OutOfBoundsDatetime):
            in_range = ts.between(
                pd.Timestamp.min.tz_localize("UTC") + pd.Timedelta(days=1),
                pd.Timestamp.max.tz_localize("UTC") - pd.Timedelta(days=1),
            )
            return ts.where(in_range).dt.as_unit("ns")
    return ts


def _to_bool(v: Any) -> Any:
    if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
        return pd.NA
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return bool(v)
    s = str(v).strip().lower()
    if s in {"true", "t", "yes", "y", "1", "verified", "verified purchase"}:
        return True
    if s in {"false", "f", "no", "n", "0", "unverified"}:
        return False
    return pd.NA


def _builtin_validate(df: pd.DataFrame, capabilities: "DatasetCapabilities | None") -> list[str]:
    failures: list[str] = []

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return [f"missing columns: {missing}; run schema.coerce first"]

    for col in ALWAYS_REQUIRED:
        n_null = int(df[col].isna().sum())
        if n_null:
            failures.append(f"{col}: {n_null} null values; this field is required on every corpus")

    organic = ~df["is_synthetic"].astype(bool)
    for col, flag in GOVERNED.items():
        nulls = int(df.loc[organic, col].isna().sum())
        present = int(organic.sum()) - nulls
        if capabilities is None:
            if nulls and present:
                failures.append(
                    f"{col}: present on {present} rows and null on {nulls}. A governed field "
                    "is all-or-nothing; a partial column means a loader dropped or invented values."
                )
            continue
        declared = bool(getattr(capabilities, flag))
        if declared and nulls:
            failures.append(
                f"{col}: {nulls} null values, but the corpus declares {flag}=True. Rows missing "
                "it must be dropped by normalisation, never filled."
            )
        if not declared and present:
            failures.append(
                f"{col}: {present} non-null values, but the corpus declares {flag}=False. "
                "Either the declaration is wrong or a value was fabricated."
            )

    if df["review_id"].duplicated().any():
        n = int(df["review_id"].duplicated().sum())
        failures.append(f"review_id: {n} duplicate values; it is the primary key")

    if len(df):
        ratings = df["rating"].dropna()
        out_of_range = int(((ratings < 1.0) | (ratings > 5.0)).sum())
        if out_of_range:
            failures.append(f"rating: {out_of_range} values outside [1.0, 5.0]")

        blank = int((df["body"].fillna("").str.strip() == "").sum())
        if blank:
            failures.append(f"body: {blank} empty-after-strip values")

        votes = df["helpful_votes"].dropna()
        if len(votes) and int((votes < 0).sum()):
            failures.append(f"helpful_votes: {int((votes < 0).sum())} negative values")

        labels = df["label_weak"].dropna()
        bad_lab = sorted(set(labels.unique()) - {0, 1})
        if bad_lab:
            failures.append(f"label_weak: values {bad_lab} outside {{0, 1, None}}")

        injected = df["is_synthetic"].astype(bool)
        mislabelled = int((df.loc[injected, "source"] != INJECTION_SOURCE).sum())
        if mislabelled:
            failures.append(
                f"source: {mislabelled} synthetic rows are not marked {INJECTION_SOURCE!r}; "
                "generated reviews must never pass as a corpus's own"
            )

    if not isinstance(df["timestamp"].dtype, pd.DatetimeTZDtype):
        failures.append(f"timestamp: dtype {df['timestamp'].dtype} is not timezone-aware UTC")

    return failures


def _pandera_schema():  # pragma: no cover - exercised only when pandera is present
    import pandera.pandas as pa

    return pa.DataFrameSchema(
        {
            "review_id": pa.Column("string", nullable=False, unique=True),
            "rating": pa.Column("float64", pa.Check.in_range(1.0, 5.0), nullable=False),
            "body": pa.Column("string", pa.Check.str_length(min_value=1), nullable=False),
            "timestamp": pa.Column("datetime64[ns, UTC]", nullable=True),
            "helpful_votes": pa.Column("Int64", pa.Check.ge(0), nullable=True),
            "source": pa.Column("string", nullable=False),
            "is_synthetic": pa.Column(bool, nullable=False),
            "label_weak": pa.Column("Int64", pa.Check.isin([0, 1]), nullable=True),
        },
        strict=False,
        coerce=False,
        name="ReviewSchema",
    )


def validate(
    df: pd.DataFrame,
    *,
    capabilities: "DatasetCapabilities | None" = None,
    name: str = "reviews",
) -> pd.DataFrame:
    """Validate against the contract. Returns `df` unchanged on success.

    Raises :class:`SchemaError` listing every violation, not just the first:
    an adapter that is wrong is usually wrong in several ways at once.
    """
    failures = _builtin_validate(df, capabilities)
    if not failures and HAS_PANDERA and len(df):
        try:  # pragma: no cover - depends on the optional dependency
            _pandera_schema().validate(df, lazy=True)
        except Exception as exc:  # pandera.errors.SchemaErrors
            failures.append(f"pandera: {exc}".replace("\n", " ")[:2000])

    if failures:
        raise SchemaError(f"{name} violates the review contract ({len(failures)} problems):", failures)
    return df


def null_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column null rate and dtype, for the load report."""
    rows = []
    for col in COLUMNS:
        if col not in df.columns:
            rows.append({"column": col, "dtype": "MISSING", "null_count": len(df), "null_rate": 1.0})
            continue
        n_null = int(df[col].isna().sum())
        rows.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "null_count": n_null,
                "null_rate": (n_null / len(df)) if len(df) else 0.0,
            }
        )
    return pd.DataFrame(rows)

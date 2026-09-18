"""The canonical review contract (BUILD_SPEC §5).

Every loader must emit exactly these columns with these dtypes. A loader that
cannot supply `reviewer_id` or `timestamp` must fail loudly here rather than
null them silently — the behavioural and temporal families are unrecoverable
without those two fields.

Validation is done with `pandera` when it is installed and with an equivalent
built-in validator otherwise; both raise :class:`SchemaError` carrying the same
structured report, which the ingestion report (§7.1) renders directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from src.compat import has

VALID_SOURCES = ("amazon", "yelp", "synthetic", "user_upload", "flipkart")

#: column -> (pandas dtype, nullable)
COLUMNS: dict[str, tuple[str, bool]] = {
    "review_id": ("string", False),
    "product_id": ("string", False),
    "reviewer_id": ("string", False),
    "rating": ("float64", False),
    "title": ("string", True),
    "body": ("string", False),
    "timestamp": ("datetime64[ns, UTC]", False),
    "verified_purchase": ("boolean", True),
    "helpful_votes": ("int64", False),
    "product_category": ("string", True),
    "source": ("string", False),
    "is_synthetic": ("bool", False),
    "label_weak": ("Int64", True),
}

REQUIRED_COLUMNS = tuple(COLUMNS)

#: Fields a loader may never fabricate. Nulling these is a hard error.
NON_NEGOTIABLE = ("review_id", "product_id", "reviewer_id", "body", "timestamp", "rating")


class SchemaError(ValueError):
    """Raised when a DataFrame violates the review contract."""

    def __init__(self, message: str, failures: list[str] | None = None) -> None:
        self.failures = failures or []
        super().__init__(message + ("\n  - " + "\n  - ".join(self.failures) if self.failures else ""))


@dataclass
class Review:
    """Single review. Mirrors :data:`COLUMNS`; used by tests and the upload API."""

    review_id: str
    product_id: str
    reviewer_id: str
    rating: float
    body: str
    timestamp: datetime
    title: str | None = None
    verified_purchase: bool | None = None
    helpful_votes: int = 0
    product_category: str | None = None
    source: str = "user_upload"
    is_synthetic: bool = False
    label_weak: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_row(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in COLUMNS}


def empty_frame() -> pd.DataFrame:
    """An empty DataFrame with the exact contract dtypes."""
    return coerce(pd.DataFrame({c: pd.Series(dtype="object") for c in COLUMNS}))


def coerce(df: pd.DataFrame) -> pd.DataFrame:
    """Cast a loader's raw output into contract dtypes.

    Missing optional columns are created with their default. Missing required
    columns are left absent so that :func:`validate` reports them rather than
    this function inventing values.
    """
    out = df.copy()

    defaults: dict[str, Any] = {
        "title": pd.NA,
        "verified_purchase": pd.NA,
        "helpful_votes": 0,
        "product_category": pd.NA,
        "source": "user_upload",
        "is_synthetic": False,
        "label_weak": pd.NA,
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default

    for col, (dtype, _) in COLUMNS.items():
        if col not in out.columns:
            continue
        if dtype.startswith("datetime64"):
            out[col] = _to_utc_ns(out[col])
        elif dtype == "Int64":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
        elif dtype == "int64":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int64")
        elif dtype == "float64":
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
        elif dtype == "boolean":
            out[col] = out[col].map(_to_bool).astype("boolean")
        elif dtype == "bool":
            out[col] = out[col].map(_to_bool).fillna(False).astype(bool)
        else:  # string
            s = out[col].astype("string")
            out[col] = s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    ordered = [c for c in COLUMNS if c in out.columns]
    rest = [c for c in out.columns if c not in COLUMNS]
    return out[ordered + rest]


def _to_utc_ns(s: pd.Series) -> pd.Series:
    """Timezone-aware UTC at nanosecond resolution.

    pandas 2.x preserves the source resolution (`datetime64[s, UTC]` from an
    epoch-seconds column, for instance), which then fails the contract's dtype
    check. Timestamps outside the ns range become NaT and are dropped as
    unparseable by :mod:`src.data.normalise` rather than silently clipped.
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
    if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA:
        return pd.NA
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return bool(v)
    s = str(v).strip().lower()
    if s in {"true", "t", "yes", "y", "1", "verified", "verified purchase"}:
        return True
    if s in {"false", "f", "no", "n", "0", "unverified", ""}:
        return False
    return pd.NA


def _builtin_validate(df: pd.DataFrame) -> list[str]:
    failures: list[str] = []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        failures.append(f"missing columns: {missing}")
        return failures

    for col in NON_NEGOTIABLE:
        n_null = int(df[col].isna().sum())
        if n_null:
            failures.append(
                f"{col}: {n_null} null values. This field may never be nulled or "
                "synthetically filled (BUILD_SPEC §5)."
            )

    if df["review_id"].duplicated().any():
        n = int(df["review_id"].duplicated().sum())
        failures.append(f"review_id: {n} duplicate values; it is the primary key")

    if "rating" in df.columns and len(df):
        bad = df["rating"].dropna()
        out_of_range = int(((bad < 1.0) | (bad > 5.0)).sum())
        if out_of_range:
            failures.append(f"rating: {out_of_range} values outside [1.0, 5.0]")

    if "body" in df.columns:
        blank = int((df["body"].fillna("").str.strip() == "").sum())
        if blank:
            failures.append(f"body: {blank} empty-after-strip values")

    if "helpful_votes" in df.columns and len(df):
        neg = int((df["helpful_votes"] < 0).sum())
        if neg:
            failures.append(f"helpful_votes: {neg} negative values")

    if "source" in df.columns and len(df):
        unknown = sorted(set(df["source"].dropna().unique()) - set(VALID_SOURCES))
        if unknown:
            failures.append(f"source: unknown values {unknown}; allowed {list(VALID_SOURCES)}")

    if "label_weak" in df.columns and len(df):
        lw = df["label_weak"].dropna()
        bad_lab = sorted(set(lw.unique()) - {0, 1})
        if bad_lab:
            failures.append(f"label_weak: values {bad_lab} outside {{0, 1, None}}")

    if "timestamp" in df.columns and len(df):
        ts = df["timestamp"]
        if not isinstance(ts.dtype, pd.DatetimeTZDtype):
            failures.append(f"timestamp: dtype {ts.dtype} is not timezone-aware UTC")

    return failures


def _pandera_schema():  # pragma: no cover - exercised only when pandera present
    import pandera.pandas as pa

    return pa.DataFrameSchema(
        {
            "review_id": pa.Column("string", nullable=False, unique=True),
            "product_id": pa.Column("string", nullable=False),
            "reviewer_id": pa.Column("string", nullable=False),
            "rating": pa.Column("float64", pa.Check.in_range(1.0, 5.0), nullable=False),
            "title": pa.Column("string", nullable=True),
            "body": pa.Column("string", pa.Check.str_length(min_value=1), nullable=False),
            "timestamp": pa.Column("datetime64[ns, UTC]", nullable=False),
            "verified_purchase": pa.Column("boolean", nullable=True),
            "helpful_votes": pa.Column("int64", pa.Check.ge(0), nullable=False),
            "product_category": pa.Column("string", nullable=True),
            "source": pa.Column("string", pa.Check.isin(VALID_SOURCES), nullable=False),
            "is_synthetic": pa.Column(bool, nullable=False),
            "label_weak": pa.Column("Int64", pa.Check.isin([0, 1]), nullable=True),
        },
        strict=False,
        coerce=False,
        name="ReviewSchema",
    )


def validate(df: pd.DataFrame, *, name: str = "reviews") -> pd.DataFrame:
    """Validate against the review contract. Returns `df` unchanged on success.

    Raises :class:`SchemaError` listing every violation found, not just the
    first — a loader that is wrong is usually wrong in several ways at once.
    """
    failures = _builtin_validate(df)
    if not failures and has("pandera") and len(df):
        try:  # pragma: no cover - depends on optional dep
            _pandera_schema().validate(df, lazy=True)
        except Exception as exc:  # pandera.errors.SchemaErrors
            failures.append(f"pandera: {exc}".replace("\n", " ")[:2000])

    if failures:
        raise SchemaError(f"{name} violates the review contract ({len(failures)} problems):", failures)
    return df


def null_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column null rate and dtype — feeds the ingestion report (§7.1)."""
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

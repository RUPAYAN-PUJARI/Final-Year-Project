"""Reviewer-disjoint three-way splitting — BUILD_SPEC §7.3.4.

**Read this before changing anything here.**

Behavioural features are aggregates over a reviewer's whole history
(`beh_reviewer_five_star_ratio`, `beh_reviewer_max_per_day`, …). If a reviewer
has reviews in both train and test, those aggregates carry test information into
training and the reported AUC is inflated by a large, entirely illusory margin.
It is the single most likely way for this project to produce impressive,
meaningless numbers.

So the unit of splitting is the **reviewer**, never the review, and the split is
three-way because isotonic calibration must be fitted on data the model never
trained on::

    train        60%   model fitting
    calibration  20%   isotonic regression only
    test         20%   final reporting only

Assignment is a stable hash of ``f"{seed}:{reviewer_id}"``, not a shuffle, so:

* the same reviewer lands in the same split on every run and every machine
  (Python's built-in ``hash`` is salted per process — never use it here);
* adding new reviewers later does not move the existing ones;
* the split can be recomputed anywhere from the reviewer id alone, with no
  stored index.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import Config
from src.logging_conf import get_logger

log = get_logger(__name__)

SPLITS = ("train", "calibration", "test")
SPLIT_COLUMN = "split"


def _hash_fraction(reviewer_id: str, seed: int) -> float:
    """Map a reviewer id to a stable fraction in [0, 1)."""
    digest = hashlib.blake2b(f"{seed}:{reviewer_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def hash_fractions(reviewer_ids: pd.Series, seed: int) -> pd.Series:
    """Vectorised over unique reviewers, then broadcast back."""
    uniq = pd.Index(reviewer_ids.astype("string").unique())
    mapping = {rid: _hash_fraction(str(rid), seed) for rid in uniq}
    return reviewer_ids.astype("string").map(mapping).astype("float64")


def assign_splits(
    df: pd.DataFrame,
    *,
    seed: int,
    train: float = 0.6,
    calibration: float = 0.2,
    test: float = 0.2,
) -> pd.Series:
    """Return a `split` Series aligned to `df`, assigned by reviewer hash."""
    total = train + calibration + test
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1.0, got {total}")
    if "reviewer_id" not in df.columns:
        raise KeyError("assign_splits needs a reviewer_id column; splitting by review is forbidden (§7.3.4)")
    if df["reviewer_id"].isna().any():
        raise ValueError(
            "reviewer_id contains nulls. A null reviewer cannot be assigned to a split without "
            "risking the same person appearing on both sides of the boundary."
        )

    frac = hash_fractions(df["reviewer_id"], seed)
    cuts = [train, train + calibration]
    labels = np.where(frac < cuts[0], "train", np.where(frac < cuts[1], "calibration", "test"))
    return pd.Series(labels, index=df.index, name=SPLIT_COLUMN, dtype="string")


def split_frame(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Attach a `split` column using the configured fractions and seed."""
    cfg.splits.check_sums_to_one()
    out = df.copy()
    out[SPLIT_COLUMN] = assign_splits(
        out,
        seed=cfg.seed,
        train=cfg.splits.train,
        calibration=cfg.splits.calibration,
        test=cfg.splits.test,
    )
    report = split_report(out)
    log.info(
        "split: train=%d cal=%d test=%d reviews | %d/%d/%d reviewers",
        *[report.loc[s, "reviews"] for s in SPLITS],
        *[report.loc[s, "reviewers"] for s in SPLITS],
    )
    assert_disjoint(out)
    return out


def get_split(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; expected one of {SPLITS}")
    if SPLIT_COLUMN not in df.columns:
        raise KeyError(f"frame has no {SPLIT_COLUMN!r} column; call split_frame first")
    return df[df[SPLIT_COLUMN] == name]


def split_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-split review counts, reviewer counts and label balance."""
    rows = []
    for name in SPLITS:
        part = df[df[SPLIT_COLUMN] == name]
        labelled = part["label_weak"].notna() if "label_weak" in part.columns else pd.Series(dtype=bool)
        rows.append(
            {
                "split": name,
                "reviews": len(part),
                "review_share": len(part) / len(df) if len(df) else 0.0,
                "reviewers": int(part["reviewer_id"].nunique()),
                "reviewer_share": (
                    part["reviewer_id"].nunique() / df["reviewer_id"].nunique() if len(df) else 0.0
                ),
                "products": int(part["product_id"].nunique()) if "product_id" in part.columns else 0,
                "positive_rate": (
                    float((part.loc[labelled, "label_weak"] == 1).mean()) if labelled.any() else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows).set_index("split")


@dataclass(frozen=True)
class LeakageCheck:
    ok: bool
    overlaps: dict[str, int]

    def describe(self) -> str:
        if self.ok:
            return "No reviewer appears in more than one split."
        parts = [f"{k}: {v} shared reviewers" for k, v in self.overlaps.items() if v]
        return "REVIEWER LEAKAGE DETECTED — " + "; ".join(parts)


def check_leakage(df: pd.DataFrame) -> LeakageCheck:
    """Pairwise reviewer-set intersections across the three splits."""
    sets = {name: set(df.loc[df[SPLIT_COLUMN] == name, "reviewer_id"]) for name in SPLITS}
    overlaps = {
        "train∩calibration": len(sets["train"] & sets["calibration"]),
        "train∩test": len(sets["train"] & sets["test"]),
        "calibration∩test": len(sets["calibration"] & sets["test"]),
    }
    return LeakageCheck(ok=not any(overlaps.values()), overlaps=overlaps)


def assert_disjoint(df: pd.DataFrame) -> None:
    """Hard guard. Called on every split; the pipeline refuses to continue on failure."""
    check = check_leakage(df)
    if not check.ok:
        raise AssertionError(check.describe() + " — see BUILD_SPEC §7.3.4.")


def render_split_report(df: pd.DataFrame) -> str:
    rep = split_report(df)
    check = check_leakage(df)
    lines = [
        "# Split report",
        "",
        "Reviewer-disjoint three-way split (BUILD_SPEC §7.3.4). Assignment is a stable "
        "`blake2b(seed:reviewer_id)` hash, so the split reproduces exactly across runs and machines.",
        "",
        "| Split | Reviews | Share | Reviewers | Share | Products | Positive rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in rep.iterrows():
        pos = "—" if pd.isna(row["positive_rate"]) else f"{row['positive_rate']:.2%}"
        lines.append(
            f"| {name} | {int(row['reviews']):,} | {row['review_share']:.1%} | "
            f"{int(row['reviewers']):,} | {row['reviewer_share']:.1%} | {int(row['products']):,} | {pos} |"
        )
    lines += [
        "",
        "## Leakage check",
        "",
        f"**{check.describe()}**",
        "",
        "| Pair | Shared reviewers |",
        "| --- | ---: |",
    ]
    for pair, n in check.overlaps.items():
        lines.append(f"| {pair} | {n} |")
    lines += [
        "",
        "*Review shares deviate slightly from the configured 60/20/20 because the split unit is "
        "the reviewer and reviewers differ in how much they post. That is the intended behaviour: "
        "balancing review counts exactly would require moving a reviewer across the boundary.*",
        "",
    ]
    return "\n".join(lines)

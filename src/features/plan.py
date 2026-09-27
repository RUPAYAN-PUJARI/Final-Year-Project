"""Which features a corpus can support (SPEC_v3 §2.1, phase V2).

Every feature declares the fields it reads. A plan compares those declarations
with what a corpus has and keeps only the features whose inputs are all there.
Everything else is skipped, and the skip is recorded with its reason.

The failure this prevents: computing a feature on data that is not there and
getting a column of zeros. A missing verified-purchase flag read as "not
verified", a missing vote count read as "no votes", day-resolution timestamps
read as "posted at midnight". Each one is a fabricated observation, and the
model downstream cannot tell it from a real one.

Granularity is per feature rather than per family, because the families are
not all-or-nothing in their inputs. Without reviewer ids, text near-duplication
(``rel_max_cosine``) is still perfectly measurable while co-review structure
is not. A family is therefore *active*, *partial*, *unavailable*, or *disabled*
(switched off in ``config/features.yaml`` for the ablation).

Two plans measure the same thing only if their active sets are identical:
that is what :attr:`FeaturePlan.id` identifies and what
:meth:`FeaturePlan.comparable_with` states. Enforcing it between *runs*, which
must also agree on the instrument that scored them, is
:mod:`src.runs.compare`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable

from src.config import FAMILIES

#: Field tokens a corpus can supply (see DatasetCapabilities.fields()).
DATA_TOKENS = frozenset(
    {"reviewer_id", "product_id", "timestamp", "time_of_day", "verified_flag", "helpful_votes", "category"}
)
#: Things the instrument supplies rather than the corpus.
RUNTIME_TOKENS = frozenset({"perplexity_model", "sentiment"})
KNOWN_TOKENS = DATA_TOKENS | RUNTIME_TOKENS

#: Why a feature is missing, phrased for the report.
MISSING_BECAUSE = {
    "reviewer_id": "the corpus has no usable reviewer id",
    "product_id": "the corpus has no product id",
    "timestamp": "the corpus has no timestamps",
    "time_of_day": "timestamps are day-resolution, so there is no time of day to read",
    "verified_flag": "the corpus has no verified-purchase flag",
    "helpful_votes": "the corpus has no helpful-vote counts",
    "category": "the corpus has no product categories",
    "perplexity_model": "the perplexity model is disabled or not installed",
    "sentiment": "no sentiment model is available",
}


@lru_cache(maxsize=1)
def requirement_table() -> dict[str, tuple[str, frozenset[str]]]:
    """feature -> (family, required tokens), in canonical family order."""
    from src.features.behavioural import BehaviouralExtractor
    from src.features.linguistic import LinguisticExtractor
    from src.features.relational import RelationalExtractor
    from src.features.temporal import TemporalExtractor

    table: dict[str, tuple[str, frozenset[str]]] = {}
    for extractor in (LinguisticExtractor, BehaviouralExtractor, TemporalExtractor, RelationalExtractor):
        for feature in extractor.feature_names:
            table[feature] = (extractor.family, frozenset(extractor.requirements.get(feature, ())))
    return table


@dataclass(frozen=True)
class FamilyStatus:
    family: str
    status: str  # active | partial | unavailable | disabled
    active: tuple[str, ...]
    skipped: tuple[str, ...]


@dataclass(frozen=True)
class ConfidenceTier:
    """How much the Δ from this plan can be leaned on (SPEC_v3 §2.1, point 3)."""

    level: str  # high | moderate | low
    reason: str


@dataclass(frozen=True)
class FeaturePlan:
    fields: frozenset[str]
    active: tuple[str, ...]
    skipped_items: tuple[tuple[str, str], ...] = field(default=())

    # -- derived ---------------------------------------------------------------

    @property
    def skipped(self) -> dict[str, str]:
        return dict(self.skipped_items)

    @property
    def id(self) -> str:
        """Identity of the active set. Equal ids mean comparable Δ."""
        digest = hashlib.sha1(",".join(self.active).encode()).hexdigest()[:10]
        return f"fs-{digest}"

    @property
    def families(self) -> dict[str, FamilyStatus]:
        table = requirement_table()
        skipped = self.skipped
        out: dict[str, FamilyStatus] = {}
        for family in FAMILIES:
            members = [f for f, (fam, _) in table.items() if fam == family]
            active = tuple(f for f in members if f in self.active)
            dropped = tuple(f for f in members if f not in self.active)
            if not dropped:
                status = "active"
            elif dropped and all("features.yaml" in skipped.get(f, "") for f in dropped) and not active:
                status = "disabled"
            elif active:
                status = "partial"
            else:
                status = "unavailable"
            out[family] = FamilyStatus(family, status, active, dropped)
        return out

    @property
    def tier(self) -> ConfidenceTier:
        active = set(self.active)
        account = {"beh_reviewer_review_count", "rel_coreview_group_size"} & active
        timeline = {"tmp_arrival_zscore", "beh_days_after_first_review"} & active
        if account and timeline:
            return ConfidenceTier(
                "high", "Account-level, graph and timeline evidence are all available."
            )
        if timeline:
            return ConfidenceTier(
                "moderate",
                "No reviewer identity: account-level and co-review evidence, the two strongest "
                "signal families, cannot be computed. Δ rests on text and product timelines.",
            )
        return ConfidenceTier(
            "low",
            "Text evidence only. Without reviewer identity or timestamps, coordinated campaigns "
            "that write plausible prose are invisible to this plan.",
        )

    def for_family(self, family: str) -> list[str]:
        table = requirement_table()
        return [f for f in self.active if table[f][0] == family]

    def comparable_with(self, other: "FeaturePlan") -> bool:
        return self.active == other.active

    # -- persistence -----------------------------------------------------------

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "fields": sorted(self.fields),
            "active": list(self.active),
            "skipped": self.skipped,
            "families": {
                name: {"status": s.status, "active": list(s.active), "skipped": list(s.skipped)}
                for name, s in self.families.items()
            },
            "tier": {"level": self.tier.level, "reason": self.tier.reason},
            # Recorded, not assumed: the feature set grows, and a run taken
            # when there were 37 features must still read "of 37".
            "total": len(requirement_table()),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FeaturePlan":
        return cls(
            fields=frozenset(payload["fields"]),
            active=tuple(payload["active"]),
            skipped_items=tuple(payload["skipped"].items()),
        )


def plan_features(
    fields: Iterable[str],
    *,
    runtime: Iterable[str],
    families_enabled: Iterable[str] = FAMILIES,
    reference_fields: Iterable[str] | None = None,
) -> FeaturePlan:
    """Decide which features run.

    `fields` is what the corpus supplies; `runtime` is what the instrument
    supplies; `reference_fields` is what the instrument's training corpus
    supplied. A feature the reference corpus lacked was never learned, so it
    cannot be scored even on a corpus that has it.
    """
    fields = frozenset(fields)
    runtime = frozenset(runtime)
    enabled = set(families_enabled)
    reference = frozenset(reference_fields) if reference_fields is not None else None

    active: list[str] = []
    skipped: list[tuple[str, str]] = []
    for feature, (family, needs) in requirement_table().items():
        if family not in enabled:
            skipped.append((feature, f"the {family} family is switched off in config/features.yaml"))
            continue
        missing_data = sorted(needs & DATA_TOKENS - fields)
        if missing_data:
            skipped.append((feature, "; ".join(MISSING_BECAUSE[t] for t in missing_data)))
            continue
        if reference is not None:
            unlearned = sorted(needs & DATA_TOKENS - reference)
            if unlearned:
                skipped.append(
                    (
                        feature,
                        "the instrument's reference corpus lacks "
                        + ", ".join(t.replace("_", " ") for t in unlearned)
                        + ", so no model has learned this feature",
                    )
                )
                continue
        missing_runtime = sorted(needs & RUNTIME_TOKENS - runtime)
        if missing_runtime:
            skipped.append((feature, "; ".join(MISSING_BECAUSE[t] for t in missing_runtime)))
            continue
        active.append(feature)

    return FeaturePlan(fields=fields, active=tuple(active), skipped_items=tuple(skipped))

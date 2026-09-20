"""Comparing runs (SPEC_v3 §6.4), with comparability enforced in code.

Δ from two runs is comparable only when the same instrument scored both under
the same feature plan. A corpus scored on text alone and one scored with
account, timeline and graph evidence as well are not measuring the same thing,
and printing their Δs side by side without saying so would produce an
impressive, meaningless headline (SPEC_v3 §8, guardrail 9).

So every comparison names a reference run, the first selected, and reports for
each other run whether it is comparable to it, and if not, exactly why. A
different sample size does not make runs incomparable, but it does make them
different claims (guardrail 11), and that is reported as a notice.
"""

from __future__ import annotations

from src.runs.store import RunRecord

FAMILY_ORDER = ("linguistic", "behavioural", "temporal", "relational")


class ComparisonError(ValueError):
    pass


def _size(summary: dict) -> str:
    requested = summary.get("sample_size_requested")
    return "the full slice" if requested is None else f"a {requested:,}-review sample"


def compare(records: list[RunRecord]) -> dict:
    if len(records) < 2:
        raise ComparisonError("select at least two completed runs to compare")
    unfinished = [r.run_id for r in records if r.status != "done" or not r.summary]
    if unfinished:
        raise ComparisonError(f"these runs have not finished: {', '.join(unfinished)}")

    reference = records[0]
    ref = reference.summary
    rows, warnings, notices = [], [], []
    for record in records:
        summary = record.summary
        issues: list[str] = []
        if record is not reference:
            if summary["plan_id"] != ref["plan_id"]:
                extra = sorted(set(summary["active"]) - set(ref["active"]))
                missing = sorted(set(ref["active"]) - set(summary["active"]))
                families = [
                    f"{fam} {ref['families'][fam]} → {summary['families'][fam]}"
                    for fam in FAMILY_ORDER
                    if ref["families"][fam] != summary["families"][fam]
                ]
                issues.append(
                    "Different evidence: "
                    + ("; ".join(families) if families else "same families, different features")
                    + f" ({len(missing)} features absent, {len(extra)} extra)."
                )
            if summary["instrument_id"] != ref["instrument_id"]:
                issues.append(
                    f"Scored by instrument {summary['instrument_id']}, not {ref['instrument_id']}: "
                    "the models themselves differ."
                )
            if summary.get("sample_size_requested") != ref.get("sample_size_requested"):
                notices.append(
                    f"{summary['dataset']} is {_size(summary)}, {ref['dataset']} is {_size(ref)}. "
                    "Δ on different sample sizes is a different claim, not a different measurement."
                )
        rows.append({"run_id": record.run_id, **summary, "comparable": not issues, "issues": issues})
        if issues:
            warnings.append(
                f"{summary['dataset']} ({record.run_id}) is not comparable with the reference "
                f"{ref['dataset']}: " + " ".join(issues)
            )

    comparable = all(r["comparable"] for r in rows)
    return {
        "reference_run": reference.run_id,
        "comparable": comparable,
        "warnings": warnings,
        "notices": notices,
        "headline": (
            "All selected runs share one instrument and one feature plan; their Δ values measure "
            "the same thing and can be ranked."
            if comparable
            else "These runs were measured with different evidence. Their Δ values are shown, but "
            "must not be ranked against each other."
        ),
        "runs": rows,
    }

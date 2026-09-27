"""Cross-dataset audit (SPEC_v3 §5): the headline result.

Every corpus in the picker is audited twice:

**At its own capability.** Everything that corpus can support. This is the
honest estimate for that corpus, and it is *not* comparable across corpora: a
Δ from text alone and a Δ from text, accounts, timelines and graph structure
are different measurements. The table says so and refuses to rank them.

**On the common plan.** The evidence every corpus in the catalogue can support,
which is the linguistic family. Same instrument, same feature plan, same sample
size, same seed, so these Δ values *are* comparable and can be ranked. This is
the row a reader should compare across, and it is a floor: whatever a text-only
view can see.

The two together are the finding. If the ranking on the common plan disagrees
with the ranking at full capability, that gap is itself a result: it is the
share of contamination that only account and graph evidence can reach, and it
is invisible to the benchmark corpora that lack reviewer ids.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import artifacts
from src.config import Config
from src.datasets.registry import registry_for
from src.instrument import Instrument
from src.logging_conf import get_logger, timed
from src.plotting import ALERT, GRID, INK, save, style
from src.runs.compare import compare
from src.runs.executor import execute
from src.runs.store import RunRecord, RunStore

log = get_logger(__name__)

#: The evidence every corpus in the catalogue supports.
COMMON_FAMILIES = ["linguistic"]


def _audit(cfg: Config, store: RunStore, instrument: Instrument, dataset_id: str, slice_id: str,
           sample_size: int | None, families: list[str] | None) -> RunRecord:
    record = store.create(
        dataset_id=dataset_id, slice_id=slice_id, sample_size=sample_size, seed=cfg.seed, families=families
    )
    with timed(log, f"audit {dataset_id} ({'common plan' if families else 'own capability'})"):
        execute(cfg, store, record.run_id, instrument=instrument)
    return store.get(record.run_id)


def audit_targets(registry, datasets: list[str] | None = None) -> list:
    """The corpora to audit: the shipped catalogue, plus any upload named.

    Uploads sit in the picker beside the shipped datasets, and this table is
    the thesis's headline. Taking the whole picker would let a scratch upload
    or a scraped storefront into it unannounced, so an upload joins only when
    it is asked for by id.
    """
    picker = registry.picker()
    if datasets is None:
        return [e for e in picker if e.source != "upload"]
    wanted = set(datasets)
    return [e for e in picker if e.id in wanted]


def run(cfg: Config, *, sample_size: int | None = 10_000, datasets: list[str] | None = None) -> dict:
    """Audit every picker dataset twice and write the table and figure."""
    instrument = Instrument.load(cfg)
    store = RunStore.for_config(cfg)
    entries = audit_targets(registry_for(cfg), datasets)
    if not entries:
        raise ValueError("no datasets in the picker to audit")

    own, common = [], []
    for entry in entries:
        slice_id = entry.slices[0].id
        own.append(_audit(cfg, store, instrument, entry.id, slice_id, sample_size, None))
        common.append(_audit(cfg, store, instrument, entry.id, slice_id, sample_size, COMMON_FAMILIES))

    own_comparison = compare(own) if len(own) > 1 else None
    common_comparison = compare(common) if len(common) > 1 else None
    table = _table(own, common)
    _plot(cfg, table)
    _write(cfg, table, own_comparison, common_comparison, instrument, sample_size)
    artifacts.table(cfg, "cross_dataset_audit.json").write_text(
        json.dumps(
            {
                "table": table.to_dict(orient="records"),
                "own_capability": own_comparison,
                "common_plan": common_comparison,
                "instrument": instrument.id,
                "sample_size": sample_size,
            },
            indent=2, default=str,
        ),
        encoding="utf-8",
    )
    return {"table": table, "runs": {"own": own, "common": common}, "reference_run": own[0].run_id}


def _table(own: list[RunRecord], common: list[RunRecord]) -> pd.DataFrame:
    rows = []
    for a, b in zip(own, common):
        s, c = a.summary, b.summary
        rows.append(
            {
                "dataset": s["dataset"],
                "n": s["n"],
                "tier": s["tier"]["level"],
                "families": " ".join(f"{k[:3]}:{v[:4]}" for k, v in s["families"].items()),
                "delta_own": s["delta"],
                "delta_own_ci": s["delta_ci"],
                "exposure_own": s["exposure"],
                "plan_own": s["plan_id"],
                "features_own": len(s["active"]),
                "delta_common": c["delta"],
                "delta_common_ci": c["delta_ci"],
                "exposure_common": c["exposure"],
                "run_own": a.run_id,
                "run_common": b.run_id,
                "licence": s["licence"],
            }
        )
    return pd.DataFrame(rows).sort_values("delta_common", ascending=False).reset_index(drop=True)


def _plot(cfg: Config, table: pd.DataFrame) -> None:
    with style():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
        order = table.sort_values("delta_common")
        y = np.arange(len(order))
        for ax, column, ci_column, title in (
            (axes[0], "delta_common", "delta_common_ci", "Common plan: text evidence only"),
            (axes[1], "delta_own", "delta_own_ci", "Each corpus at its own capability"),
        ):
            values = order[column].to_numpy(dtype="float64")
            lows = np.array([c[0] if c else v for c, v in zip(order[ci_column], values)])
            highs = np.array([c[1] if c else v for c, v in zip(order[ci_column], values)])
            # A percentile interval can sit slightly off its point estimate;
            # matplotlib needs non-negative bar lengths either way.
            ax.errorbar(
                values, y, xerr=[np.maximum(values - lows, 0), np.maximum(highs - values, 0)],
                fmt="o", ms=6, capsize=3, color=INK, lw=1.4,
            )
            ax.axvline(0, color=GRID, lw=1, ls="--")
            ax.set_xlabel("Δ  (manipulation index)")
            ax.set_title(title, fontsize=10)
        axes[0].set_yticks(y, order["dataset"])
        axes[1].text(
            0.5, -0.32, "Not comparable with each other: different evidence per corpus",
            transform=axes[1].transAxes, ha="center", fontsize=8, color=ALERT,
        )
        fig.suptitle("Δ across public review corpora", fontsize=12)
        save(fig, artifacts.figure(cfg, "delta_by_dataset.png"))


def _write(cfg: Config, table: pd.DataFrame, own_comparison, common_comparison, instrument: Instrument,
           sample_size: int | None) -> None:
    from src.models.fusion import LABEL_CAPTION

    size = "the full slice" if sample_size is None else f"a {sample_size:,}-review sample"
    lines = [
        "# Cross-dataset audit",
        "",
        f"Every corpus in the picker, audited by instrument `{instrument.id}` on {size} of its first "
        f"slice, seed {cfg.seed}. Reviews the instrument trained on are excluded from its own "
        "reference corpus, so nothing is scored by a model that saw it.",
        "",
        "## Ranked on the common plan (comparable)",
        "",
        "Text evidence only, which is all every corpus here supports. Same instrument, same feature "
        "plan, same sample size: these Δ values measure the same thing and can be ranked.",
        "",
        "| Corpus | n | Δ (common) | 95% CI | E | Licence |",
        "| --- | ---: | ---: | :---: | ---: | --- |",
    ]
    for _, r in table.iterrows():
        ci = r["delta_common_ci"]
        ci_text = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "—"
        lines.append(
            f"| {r['dataset']} | {r['n']:,} | **{r['delta_common']:+.4f}** | {ci_text} | "
            f"{r['exposure_common']:.4f} | {r['licence']} |"
        )

    lines += [
        "",
        "## At each corpus's own capability (NOT comparable with each other)",
        "",
        "Each row uses everything that corpus supports, so each is the best estimate available for "
        "that corpus and none of them can be ranked against another. The evidence column says why.",
        "",
        "| Corpus | Tier | Features | Evidence | Δ (own) | 95% CI | E |",
        "| --- | --- | ---: | --- | ---: | :---: | ---: |",
    ]
    for _, r in table.iterrows():
        ci = r["delta_own_ci"]
        ci_text = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "—"
        lines.append(
            f"| {r['dataset']} | {r['tier']} | {r['features_own']} | `{r['families']}` | "
            f"{r['delta_own']:+.4f} | {ci_text} | {r['exposure_own']:.4f} |"
        )

    if own_comparison and not own_comparison["comparable"]:
        lines += ["", "**Comparability warning.**", ""]
        lines += [f"- {w}" for w in own_comparison["warnings"]]
    if common_comparison:
        lines += [
            "",
            f"*Common-plan runs: {common_comparison['headline']}*",
        ]

    gap = table.assign(gap=table["delta_own"] - table["delta_common"]).sort_values("gap", ascending=False)
    top = gap.iloc[0]
    lines += [
        "",
        "## Reading it",
        "",
        "The two tables answer different questions. The first ranks corpora on evidence they all "
        "share. The second says what each corpus is actually worth auditing for, given what it "
        "records.",
        "",
        f"The largest gap between the two is **{top['dataset']}** ({top['gap']:+.4f}): Δ "
        f"{top['delta_common']:+.4f} on text alone against {top['delta_own']:+.4f} with everything "
        "that corpus supports. Where a corpus has reviewer ids and timestamps, the extra evidence "
        "moves the estimate; where it has neither, the two columns are the same number, and that "
        "equality is not reassurance. It means the corpus cannot show coordinated behaviour at all.",
        "",
        "## The competing explanation",
        "",
        "One instrument scores every corpus here, and it learned what a low-credibility review "
        "looks like from one reference corpus. A corpus that differs from that reference in "
        "domain, register or review length can therefore draw systematically lower weights "
        "without being more manipulated. Domain shift and contamination both raise E, and this "
        "design cannot separate them from the audit alone.",
        "",
        "So read a high E as *this corpus looks unlike the reference corpus in the ways the "
        "credibility model associates with manipulation* — a flag for investigation, not a "
        "measured fraud rate. What licenses the method at all is the injection experiment "
        "(`contamination_results.md`), where the positives are known by construction and Δ "
        "tracks them monotonically. The defensible cross-corpus claim is the ranking under one "
        "shared plan, with the caveat that the ranking is partly a ranking of distance from the "
        "reference corpus.",
        "",
        "That is the finding for the field: most public review benchmarks cannot be audited for "
        "coordination, because they were published without the identifiers that make coordination "
        "visible. A model trained on them inherits whatever they carry, and nobody can measure it.",
        "",
        f"> {LABEL_CAPTION}",
        "",
        "Figure: `reports/figures/delta_by_dataset.png`.",
        "",
    ]
    artifacts.table(cfg, "cross_dataset_audit.md").write_text("\n".join(lines), encoding="utf-8")

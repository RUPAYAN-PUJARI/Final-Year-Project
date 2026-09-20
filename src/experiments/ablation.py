"""Ablation study (BUILD_SPEC §8.2).

Each row removes one signal family and refits everything that depends on it:
the tabular branch, the fusion and the calibrator, all from the reference
corpus's feature matrix restricted to that plan. The features themselves are
never recomputed, so a row costs seconds rather than an hour, and the drop is
attributable to the family rather than to a lucky seed.

Two rows are design questions rather than feature ablations:

``Text only``
    The text branch alone, calibrated on the calibration split. This is what
    the project would be if it were "another fake-review classifier", and the
    gap to the full model is what account-level and graph-level evidence buys.

``Hard filter instead of soft weighting``
    The same credibility model, discarding instead of weighting. §1.4 declines
    to assume soft weighting is better, so this answers it with evidence. The
    classification metrics are identical by construction: only aggregation
    changes.

The Δ columns come from a **reduced** contamination sweep (fewer hosts, fewer
seeds, positive injection only) because it runs once per configuration. The
reduction is stated in the table.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import artifacts
from src.config import FAMILIES, Config
from src.experiments.contamination import ContaminationHarness, assess, summarise
from src.data.splits import get_split
from src.instrument import Instrument
from src.logging_conf import get_logger, timed
from src.models.metrics import evaluate_binary
from src.plotting import GRID, INK, MUTED, save, style

log = get_logger(__name__)

ABLATION_HOSTS = 6
ABLATION_SEEDS = [1, 2]
POLARITY = ["positive"]


def _sweep_metrics(harness: ContaminationHarness, plan, **kwargs) -> dict:
    detail = harness.sweep(plan, seeds=ABLATION_SEEDS, polarities=POLARITY, **kwargs)
    return assess(summarise(detail))["positive"]


def run(cfg: Config, hosts: int = ABLATION_HOSTS) -> pd.DataFrame:
    """Every configuration, measured the same way. Writes the table and figure."""
    instrument = Instrument.load(cfg)
    harness = ContaminationHarness(cfg, instrument, n_hosts=hosts)
    full_plan = instrument.plan(instrument.reference_fields, families=FAMILIES)

    rows: list[dict] = []
    for label, families in [("Full model", FAMILIES)] + [
        (f"− {family}", tuple(f for f in FAMILIES if f != family)) for family in FAMILIES
    ]:
        plan = instrument.plan(instrument.reference_fields, families=families)
        with timed(log, f"ablation[{label}]"):
            metrics = instrument.plan_metrics(plan)
            recovery = _sweep_metrics(harness, plan)
        rows.append(
            {
                "configuration": label,
                "n_features": metrics["n_features"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "f1": metrics["f1"],
                "ece": metrics["ece"],
                "delta_span": recovery["delta_span"],
                "monotonic": recovery["monotonic"],
                "recovery_mae": recovery["exposure_mae_centred"],
            }
        )
        log.info("ablation[%s]: PR-AUC %.4f  F1 %.4f  ECE %.4f", label, metrics["pr_auc"], metrics["f1"], metrics["ece"])

    rows.append(_text_only_row(cfg, instrument, harness, full_plan))
    rows.append(_hard_filter_row(harness, full_plan, rows[0]))

    table = pd.DataFrame(rows)
    _plot(cfg, table)
    _write_table(cfg, table, hosts, instrument)
    artifacts.table(cfg, "ablation_results.json").write_text(
        json.dumps(table.to_dict(orient="records"), indent=2, default=str), encoding="utf-8"
    )
    return table


def _text_only_row(cfg: Config, instrument: Instrument, harness: ContaminationHarness, plan) -> dict:
    """The text branch alone, calibrated on the calibration split."""
    from sklearn.isotonic import IsotonicRegression

    corpus = pd.read_parquet(artifacts.reference_corpus(cfg))
    cal = get_split(corpus, "calibration")
    test = get_split(corpus, "test")
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
        cal["p_text"].to_numpy(), cal["label_weak"].to_numpy(dtype="int64")
    )
    metrics = evaluate_binary(
        test["label_weak"].to_numpy(dtype="int64"),
        np.clip(calibrator.predict(test["p_text"].to_numpy()), 0.0, 1.0),
    )
    with timed(log, "ablation[Text only]"):
        recovery = _sweep_metrics(
            harness, plan, weights=lambda scored: np.clip(1.0 - calibrator.predict(scored["p_text"].to_numpy()), 0.0, 1.0)
        )
    return {
        "configuration": "Text only",
        "n_features": 0,
        "roc_auc": metrics.roc_auc,
        "pr_auc": metrics.pr_auc,
        "f1": metrics.f1,
        "ece": metrics.ece,
        "delta_span": recovery["delta_span"],
        "monotonic": recovery["monotonic"],
        "recovery_mae": recovery["exposure_mae_centred"],
    }


def _hard_filter_row(harness: ContaminationHarness, plan, full_row: dict) -> dict:
    """Same model, discard-then-average aggregation. Answers §1.4."""
    with timed(log, "ablation[Hard filter]"):
        recovery = _sweep_metrics(harness, plan, aggregation="hard")
    return {
        **{k: full_row[k] for k in ("n_features", "roc_auc", "pr_auc", "f1", "ece")},
        "configuration": "Hard filter instead of soft weighting",
        "delta_span": recovery["delta_span"],
        "monotonic": recovery["monotonic"],
        "recovery_mae": recovery["exposure_mae_centred"],
    }


def _plot(cfg: Config, table: pd.DataFrame) -> None:
    families = table[table["configuration"].str.startswith("−")].copy()
    if families.empty:
        return
    full = table[table["configuration"] == "Full model"].iloc[0]
    families["auc_drop"] = full["roc_auc"] - families["roc_auc"]
    families["pr_drop"] = full["pr_auc"] - families["pr_auc"]
    families = families.sort_values("pr_drop")

    with style():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        y = np.arange(len(families))
        ax.barh(y - 0.2, families["auc_drop"], height=0.38, color=MUTED, label="ROC-AUC drop")
        ax.barh(y + 0.2, families["pr_drop"], height=0.38, color=INK, label="PR-AUC drop")
        ax.axvline(0, color=GRID, lw=1)
        ax.set_yticks(y, [c.replace("− ", "without ") for c in families["configuration"]])
        ax.set_xlabel("performance lost when the family is removed")
        ax.set_title("Which signals actually carry the model")
        ax.legend()
        save(fig, artifacts.figure(cfg, "ablation.png"))


def _write_table(cfg: Config, table: pd.DataFrame, hosts: int, instrument: Instrument) -> None:
    from src.models.fusion import LABEL_CAPTION

    full = table[table["configuration"] == "Full model"].iloc[0]
    lines = [
        "# Ablation study",
        "",
        "Each family row refits the tabular branch, the fusion and the calibrator on the reference "
        "corpus with that family removed. Classification metrics are on the reviewer-disjoint test "
        f"split of the instrument's reference corpus (`{instrument.id}`).",
        "",
        "| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in table.iterrows():
        bold = "**" if r["configuration"] == "Full model" else ""
        lines.append(
            f"| {bold}{r['configuration']}{bold} | {int(r['n_features'])} | {r['roc_auc']:.4f} | "
            f"{r['pr_auc']:.4f} | {r['f1']:.4f} | {r['ece']:.4f} | {r['delta_span']:+.4f} | {r['recovery_mae']:.4f} |"
        )

    drops = table[table["configuration"].str.startswith("−")].copy()
    if not drops.empty:
        drops["pr_drop"] = full["pr_auc"] - drops["pr_auc"]
        worst = drops.sort_values("pr_drop", ascending=False).iloc[0]
        least = drops.sort_values("pr_drop").iloc[0]
        lines += [
            "",
            "## What it says",
            "",
            f"- Removing **{worst['configuration'].replace('− ', '')}** costs the most PR-AUC "
            f"({worst['pr_drop']:.4f} lost): it is the load-bearing family.",
            f"- Removing **{least['configuration'].replace('− ', '')}** costs the least ({least['pr_drop']:.4f}).",
        ]
    text_only = table[table["configuration"] == "Text only"]
    if not text_only.empty:
        t = text_only.iloc[0]
        lines.append(
            f"- **Text only** reaches PR-AUC {t['pr_auc']:.4f} against the full model's {full['pr_auc']:.4f}. "
            "That gap is what the account-level and graph-level evidence buys, and it is the argument "
            "for this project over a plain text classifier."
        )
    hard = table[table["configuration"].str.startswith("Hard filter")]
    if not hard.empty:
        h = hard.iloc[0]
        better = "soft weighting" if h["recovery_mae"] > full["recovery_mae"] else "hard filtering"
        lines += [
            "",
            "## Soft weighting versus hard filtering (§1.4)",
            "",
            f"Recovery MAE: soft {full['recovery_mae']:.4f} against hard {h['recovery_mae']:.4f}; Δ span "
            f"{full['delta_span']:+.4f} against {h['delta_span']:+.4f}. On this corpus **{better}** recovers "
            "the injection rate more accurately. The classification columns are identical in that row by "
            "construction: the same model, a different aggregation rule.",
        ]
    lines += [
        "",
        "## Caption",
        "",
        f"> Δ span and recovery MAE come from a reduced contamination sweep: {hosts} host products, seeds "
        f"{ABLATION_SEEDS}, positive injection only, against the headline run's larger sweep. Directions are "
        "comparable across rows; absolute values are not comparable with `contamination_results.md`.",
        "",
        "> Recovery MAE is the mean absolute error between the true injection rate and the model's exposure E "
        "above its 0% baseline. Δ is in sentiment units and cannot be differenced against a rate.",
        "",
        f"> {LABEL_CAPTION}",
        "",
        "Figure: `reports/figures/ablation.png`.",
        "",
    ]
    artifacts.table(cfg, "ablation_results.md").write_text("\n".join(lines), encoding="utf-8")

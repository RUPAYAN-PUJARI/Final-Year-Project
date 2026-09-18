"""Ablation study (BUILD_SPEC §8.2).

Each row removes one signal family and retrains everything downstream of it, so
the drop is attributable to that family rather than to a lucky seed. Two rows
are not feature ablations but design questions:

``Text only``
    The text branch on its own, calibrated on the calibration split. This is
    what the project would be if it were "another fake-review classifier", and
    the gap to the full model is the value of the account- and graph-level
    evidence.

``Hard filter instead of soft weighting``
    Identical credibility model; only the aggregation changes. §1.4 declines to
    assume soft weighting is better, so this row answers it with evidence. The
    classification metrics are necessarily identical — the same model produces
    them — and only the Δ columns can differ.

The Δ columns come from a **reduced** contamination sweep (fewer host products
and seeds than §8.1's headline run) because the full sweep runs once per
configuration. The reduction is stated in the table caption.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import artifacts
from src.config import FAMILIES, Config, FeatureFamilies
from src.experiments.contamination import ContaminationHarness, assess, summarise
from src.logging_conf import get_logger, timed
from src.models.metrics import evaluate_binary
from src.plotting import GRID, SIGNAL, TRUST, save, style

log = get_logger(__name__)

ABLATION_HOSTS = 6
ABLATION_SEEDS = (1, 2)


def _configurations() -> list[tuple[str, FeatureFamilies]]:
    configs: list[tuple[str, FeatureFamilies]] = [("Full model", FeatureFamilies())]
    for family in FAMILIES:
        configs.append((f"− {family}", FeatureFamilies(**{family: False})))
    return configs


def run(cfg: Config, hosts: int = ABLATION_HOSTS) -> pd.DataFrame:
    """Retrain under each configuration and assemble the results table."""
    from src.features.assemble import build_all
    from src.models.fusion import CredibilityBundle, train_credibility
    from src.models.sentiment import load_corpus

    corpus = load_corpus(cfg)
    harness = ContaminationHarness(cfg, n_products=hosts, slug="full")
    rows: list[dict] = []

    for label, families in _configurations():
        slug = families.slug()
        with timed(log, f"ablation[{label}]"):
            if slug != "full":
                build_all(cfg, families, corpus=corpus)
            metrics = train_credibility(cfg, families, write_reports=(slug == "full"))
            bundle = CredibilityBundle.load(cfg, slug)

            detail = harness.sweep(
                families, bundle.weights, seeds=ABLATION_SEEDS
            )
            contamination = assess(summarise(detail))

        rows.append(
            {
                "configuration": label,
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "f1": metrics["f1"],
                "ece": metrics["ece"],
                "delta_span": contamination["positive"]["delta_span"],
                "monotonic": contamination["positive"]["monotonic"],
                "recovery_mae": contamination["positive"]["exposure_mae_centred"],
                "n_features": metrics["n_features"],
            }
        )
        log.info("ablation[%s]: AUC %.4f F1 %.4f ECE %.4f", label, metrics["roc_auc"], metrics["f1"], metrics["ece"])

    rows.append(_text_only_row(cfg, harness))
    rows.append(_hard_filter_row(cfg, harness, rows[0]))

    table = pd.DataFrame(rows)
    _plot(cfg, table)
    _write_table(cfg, table, hosts)
    artifacts.table(cfg, "ablation_results.json").write_text(
        json.dumps(table.to_dict(orient="records"), indent=2, default=str), encoding="utf-8"
    )
    return table


def _text_only_row(cfg: Config, harness: ContaminationHarness) -> dict:
    """The text branch alone, calibrated on the calibration split."""
    from sklearn.isotonic import IsotonicRegression

    from src.features.assemble import load_features
    from src.models.credibility_text import texts_from
    from src.models.fusion import CredibilityBundle
    from src.models.sentiment import load_corpus

    families = FeatureFamilies()
    bundle = CredibilityBundle.load(cfg, "full")
    corpus = load_corpus(cfg).set_index("review_id", drop=False)

    def split_rows(name: str) -> pd.DataFrame:
        index = load_features(cfg, name, "full").index
        rows = corpus.loc[index]
        return rows[rows["label_weak"].notna()]

    cal, test = split_rows("calibration"), split_rows("test")
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
        bundle.text.predict_proba(texts_from(cal)), cal["label_weak"].to_numpy(dtype="int64")
    )
    p_test = np.clip(calibrator.predict(bundle.text.predict_proba(texts_from(test))), 0.0, 1.0)
    metrics = evaluate_binary(test["label_weak"].to_numpy(dtype="int64"), p_test)

    def weights_fn(features: pd.DataFrame, texts: list[str]) -> np.ndarray:
        del features  # text-only, by definition
        return np.clip(1.0 - calibrator.predict(bundle.text.predict_proba(texts)), 0.0, 1.0)

    detail = harness.sweep(families, weights_fn, seeds=ABLATION_SEEDS)
    contamination = assess(summarise(detail))

    return {
        "configuration": "Text only",
        "roc_auc": metrics.roc_auc,
        "pr_auc": metrics.pr_auc,
        "f1": metrics.f1,
        "ece": metrics.ece,
        "delta_span": contamination["positive"]["delta_span"],
        "monotonic": contamination["positive"]["monotonic"],
        "recovery_mae": contamination["positive"]["exposure_mae_centred"],
        "n_features": 0,
    }


def _hard_filter_row(cfg: Config, harness: ContaminationHarness, full_row: dict) -> dict:
    """Same model, discard-then-average aggregation. Answers §1.4."""
    from src.models.fusion import CredibilityBundle

    families = FeatureFamilies()
    bundle = CredibilityBundle.load(cfg, "full")
    detail = harness.sweep(families, bundle.weights, seeds=ABLATION_SEEDS, aggregation="hard")
    contamination = assess(summarise(detail))

    return {
        "configuration": "Hard filter instead of soft weighting",
        # Same credibility model, so the classification metrics are identical
        # by construction. Only aggregation differs.
        "roc_auc": full_row["roc_auc"],
        "pr_auc": full_row["pr_auc"],
        "f1": full_row["f1"],
        "ece": full_row["ece"],
        "delta_span": contamination["positive"]["delta_span"],
        "monotonic": contamination["positive"]["monotonic"],
        "recovery_mae": contamination["positive"]["exposure_mae_centred"],
        "n_features": full_row["n_features"],
    }


def _plot(cfg: Config, table: pd.DataFrame) -> None:
    families_only = table[table["configuration"].str.startswith("−")].copy()
    full = table[table["configuration"] == "Full model"].iloc[0]
    if families_only.empty:
        return
    families_only["auc_drop"] = full["roc_auc"] - families_only["roc_auc"]
    families_only["pr_drop"] = full["pr_auc"] - families_only["pr_auc"]
    families_only = families_only.sort_values("pr_drop")

    with style():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        y = np.arange(len(families_only))
        ax.barh(y - 0.2, families_only["auc_drop"], height=0.38, color=TRUST, label="ROC-AUC drop")
        ax.barh(y + 0.2, families_only["pr_drop"], height=0.38, color=SIGNAL, label="PR-AUC drop")
        ax.axvline(0, color=GRID, lw=1)
        ax.set_yticks(y, [c.replace("− ", "without ") for c in families_only["configuration"]])
        ax.set_xlabel("performance lost when the family is removed")
        ax.set_title("Which signals actually carry the model")
        ax.legend()
        save(fig, artifacts.figure(cfg, "ablation.png"))


def _write_table(cfg: Config, table: pd.DataFrame, hosts: int) -> None:
    full = table[table["configuration"] == "Full model"].iloc[0]
    lines = [
        "# Ablation study",
        "",
        "Each feature-family row retrains the full stack — feature matrix, both credibility "
        "branches, the fusion and the calibrator — with that family removed. Metrics are on the "
        "reviewer-disjoint test split.",
        "",
        "| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in table.iterrows():
        emphasis = "**" if r["configuration"] == "Full model" else ""
        lines.append(
            f"| {emphasis}{r['configuration']}{emphasis} | {int(r['n_features'])} | "
            f"{r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['f1']:.4f} | {r['ece']:.4f} | "
            f"{r['delta_span']:+.4f} | {r['recovery_mae']:.4f} |"
        )

    drops = table[table["configuration"].str.startswith("−")].copy()
    if not drops.empty:
        drops["pr_drop"] = full["pr_auc"] - drops["pr_auc"]
        worst = drops.sort_values("pr_drop", ascending=False).iloc[0]
        least = drops.sort_values("pr_drop").iloc[0]
        lines += [
            "",
            "## What the ablation says",
            "",
            f"- Removing **{worst['configuration'].replace('− ', '')}** costs the most PR-AUC "
            f"({worst['pr_drop']:.4f} lost); it is the load-bearing family.",
            f"- Removing **{least['configuration'].replace('− ', '')}** costs the least "
            f"({least['pr_drop']:.4f} lost).",
        ]

    text_only = table[table["configuration"] == "Text only"]
    if not text_only.empty:
        t = text_only.iloc[0]
        lines.append(
            f"- **Text only** reaches PR-AUC {t['pr_auc']:.4f} against the full model's "
            f"{full['pr_auc']:.4f}. That gap is what the account-level and graph-level evidence buys, "
            "and it is the argument for this project over a plain text classifier."
        )

    hard = table[table["configuration"].str.startswith("Hard filter")]
    if not hard.empty:
        h = hard.iloc[0]
        better = "soft weighting" if h["recovery_mae"] > full["recovery_mae"] else "hard filtering"
        lines += [
            "",
            "## Soft weighting versus hard filtering (§1.4)",
            "",
            f"Recovery MAE: soft {full['recovery_mae']:.4f} against hard {h['recovery_mae']:.4f}; "
            f"Δ span {full['delta_span']:+.4f} against {h['delta_span']:+.4f}. On this corpus "
            f"**{better}** recovers the injection rate more accurately.",
            "",
            "The classification columns are identical in that row by construction: it is the same "
            "credibility model, and only the aggregation rule changes.",
        ]

    lines += [
        "",
        "## Caption",
        "",
        f"> Δ span and recovery MAE come from a reduced contamination sweep — {hosts} host "
        f"products and seeds {list(ABLATION_SEEDS)}, against the headline run's larger sweep — "
        "because the sweep is repeated once per configuration. Directions are comparable across "
        "rows; absolute values are not directly comparable with `contamination_results.md`.",
        "",
        "> Recovery MAE is the baseline-corrected mean absolute error between the true injection "
        "rate and the model's manipulation exposure E. Δ itself is in sentiment units and cannot "
        "be differenced against a rate.",
        "",
        "> Labels are ground truth by construction on the synthetic corpus (§8.1), not platform "
        "filter proxies.",
        "",
        "Figure: `reports/figures/ablation.png`.",
        "",
    ]
    artifacts.table(cfg, "ablation_results.md").write_text("\n".join(lines), encoding="utf-8")

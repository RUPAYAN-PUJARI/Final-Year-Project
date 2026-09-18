"""Standalone calibration reporting (BUILD_SPEC §7.3.5).

`train-credibility` already draws the reliability diagram. This module exists so
the diagram and ECE can be regenerated from saved models without retraining, and
so the calibration story gets its own table in `reports/`.

Why this matters more than it looks: the credibility score is used *as a weight
in a weighted mean*. If the model says 0.8 and the true frequency is 0.5, S_trust
is wrong even though the ranking — and therefore the AUC — is perfect. Almost
nobody at project level checks this.
"""

from __future__ import annotations

import json

import numpy as np

from src import artifacts
from src.config import Config, FeatureFamilies, get_feature_families
from src.logging_conf import get_logger
from src.models.metrics import (
    evaluate_binary,
    expected_calibration_error,
    reliability_curve,
)

log = get_logger(__name__)


def run(cfg: Config, families: FeatureFamilies | None = None) -> dict:
    from src.features.assemble import load_features
    from src.models.credibility_text import texts_from
    from src.models.fusion import CredibilityBundle, _plot_calibration
    from src.models.sentiment import load_corpus

    families = families or get_feature_families()
    slug = families.slug()
    bundle = CredibilityBundle.load(cfg, slug)
    corpus = load_corpus(cfg).set_index("review_id", drop=False)

    features = load_features(cfg, "test", slug)
    rows = corpus.loc[features.index]
    labelled = rows[rows["label_weak"].notna()]
    X = features.loc[labelled.index]
    y = labelled["label_weak"].to_numpy(dtype="int64")

    scores = bundle.branch_scores(X, texts_from(labelled))
    calibrated = evaluate_binary(y, scores["p_manipulated"])
    raw = evaluate_binary(y, scores["p_fused_raw"])

    _plot_calibration(
        cfg,
        y,
        scores["p_fused_raw"],
        scores["p_manipulated"],
        calibrated.ece,
        raw.ece,
        calibrated.mce,
        raw.mce,
    )

    curve = reliability_curve(y, scores["p_manipulated"])
    _write_table(cfg, calibrated, raw, curve, scores["w"], slug)

    metrics = {
        "slug": slug,
        "ece": calibrated.ece,
        "ece_uncalibrated": raw.ece,
        "mce": calibrated.mce,
        "brier": calibrated.brier,
        "roc_auc": calibrated.roc_auc,
        "weight_mean": float(scores["w"].mean()),
        "weight_std": float(scores["w"].std()),
        "weight_range": [float(scores["w"].min()), float(scores["w"].max())],
        "reliability": curve.as_dict(),
    }
    artifacts.table(cfg, "calibration_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    log.info("calibration: ECE %.4f (was %.4f), Brier %.4f", calibrated.ece, raw.ece, calibrated.brier)
    return metrics


def _write_table(cfg: Config, calibrated, raw, curve, w: np.ndarray, slug: str) -> None:
    improvement = raw.ece - calibrated.ece
    lines = [
        "# Calibration report",
        "",
        f"Configuration **{slug}**, test split, {calibrated.n:,} labelled reviews, "
        f"{calibrated.positive_rate:.2%} positive.",
        "",
        "| Metric | Uncalibrated | After isotonic |",
        "| --- | ---: | ---: |",
        f"| Expected calibration error (10 bins) | {raw.ece:.4f} | **{calibrated.ece:.4f}** |",
        f"| Maximum calibration error | {raw.mce:.4f} | {calibrated.mce:.4f} |",
        f"| Brier score | {raw.brier:.4f} | {calibrated.brier:.4f} |",
        f"| ROC-AUC | {raw.roc_auc:.4f} | {calibrated.roc_auc:.4f} |",
        f"| PR-AUC | {raw.pr_auc:.4f} | {calibrated.pr_auc:.4f} |",
        "",
        f"Isotonic calibration reduced ECE by {improvement:.4f}. ROC-AUC is unchanged to within "
        "rounding, as it must be: isotonic regression is monotonic, so it cannot alter the "
        "ranking — only what the numbers mean.",
        "",
        "## Reliability, bin by bin",
        "",
        "| Predicted range | Reviews | Mean predicted | Observed frequency | Gap |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for i in range(len(curve.bin_centres)):
        if curve.counts[i] == 0:
            continue
        lo, hi = curve.bin_edges[i], curve.bin_edges[i + 1]
        gap = curve.mean_predicted[i] - curve.observed_frequency[i]
        lines.append(
            f"| {lo:.1f}–{hi:.1f} | {curve.counts[i]:,} | {curve.mean_predicted[i]:.4f} | "
            f"{curve.observed_frequency[i]:.4f} | {gap:+.4f} |"
        )

    lines += [
        "",
        "## Why calibration is load-bearing here",
        "",
        "The credibility score is not only a ranking; it is multiplied into a weighted mean. "
        "A model that says 0.8 where the true frequency is 0.5 still ranks perfectly and still "
        "reports an excellent AUC, but it produces the wrong S_trust and therefore the wrong Δ. "
        "Calibration is what makes the weight mean what it claims to mean.",
        "",
        "Isotonic regression is fitted on the **calibration split**, which neither branch nor the "
        "fusion has trained on. Fitting it on training data is the §13 failure mode "
        "*ECE high despite good AUC*.",
        "",
        "## Resulting weights",
        "",
        f"- Mean w: {w.mean():.4f}",
        f"- Std dev: {w.std():.4f}",
        f"- Range: [{w.min():.4f}, {w.max():.4f}]",
        f"- Share below 0.5: {float((w < 0.5).mean()):.2%}",
        "",
        "A collapsed range would drive Δ to zero at every contamination rate — the first thing "
        "§13 tells you to check when the curve comes out flat.",
        "",
        "Figure: `reports/figures/calibration.png`.",
        "",
    ]
    artifacts.table(cfg, "calibration_report.md").write_text("\n".join(lines), encoding="utf-8")


def ece_of(y_true: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Convenience re-export so experiment scripts need one import, not two."""
    return expected_calibration_error(y_true, p, bins)

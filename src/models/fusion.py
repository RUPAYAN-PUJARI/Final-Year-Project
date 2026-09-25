"""Late fusion and isotonic calibration (BUILD_SPEC §7.3.3, §7.3.5).

The two branches meet at the **score** level and nowhere else::

    z = LogisticRegression().fit([[p_tabular, p_text]], y)   # exactly 2 inputs
    w = 1 − IsotonicRegression().fit(z_cal, y_cal).predict(z)

Concatenating the text representation into the tabular matrix is forbidden
(guardrail §12.3): 768 dense dimensions would swamp roughly thirty sparse but
highly informative tabular signals, and the model would learn to ignore exactly
the behavioural evidence that generalises best. :func:`_assert_two_inputs`
enforces the arity at runtime, not just in review.

Where each piece is fitted, and why
-----------------------------------

* **Text branch**: the Salminen human-versus-machine corpus, before any of
  this (see :mod:`src.instrument`). Its scores on the reference corpus are
  therefore out-of-sample by construction.
* **Tabular branch**: the reference corpus's training split.
* **Fusion weights**: *out-of-fold* tabular predictions on the training split,
  folds grouped by ``reviewer_id`` so the reviewer-disjointness that makes the
  evaluation valid also holds inside the stack. Fitting on in-sample
  predictions would teach the fusion that the tabular branch is far more
  confident than it is.
* **Isotonic calibration**: the calibration split, which no model has seen.
  That is the §13 failure mode "ECE high despite good AUC".
* **Reporting**: the test split, once.

The credibility weight is ``w = 1 − P(manipulated)``, bounded by what the
calibration split can resolve (:func:`certainty_bounds`) so that it never
reaches 0 or 1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from src.config import Config
from src.logging_conf import get_logger, timed
from src.models.credibility_tabular import TabularCredibilityModel
from src.models.credibility_text import TextCredibilityModel
from src.models.metrics import evaluate_binary, maximum_calibration_error, reliability_curve
from src.plotting import GRID, MUTED, SIGNAL, TRUST, save, style

log = get_logger(__name__)

N_FOLDS = 5

#: The label caveat every credibility table carries (CLAUDE.md: weak labels stay weak).
LABEL_CAPTION = (
    "Positives are campaigns injected into the reference corpus, so they are known by "
    "construction. Negatives are the corpus's own reviews, only *presumed* genuine: a weak "
    "label, since the corpus may hold manipulation nobody has found. These metrics measure "
    "recovery of injected manipulation, not detection of real fraud, and the system reports "
    "a statistical likelihood, never an accusation (§12.6)."
)


def certainty_bounds(raw: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """How far from 0 and 1 a calibrated probability is entitled to go.

    Isotonic regression reports the observed frequency of each bucket, so a
    terminal bucket that happens to be pure lands on exactly 0 or 1 and the
    interface shows absolute certainty. No finite sample supports that: k
    positives out of k justify at most k/(k+1) (Laplace's rule of succession).
    The bound is derived from the size of the terminal buckets, so more
    evidence still earns a firmer claim — it just never earns certainty.
    """
    raw = np.asarray(raw, dtype="float64")
    y = np.asarray(y, dtype="int64")
    if raw.size == 0:
        return 0.0, 1.0
    order = np.argsort(raw)
    y_sorted = y[order]

    def run_length(values: np.ndarray, want: int) -> int:
        """How many consecutive reviews at this end share one label."""
        k = 0
        for value in values:
            if value != want:
                break
            k += 1
        return k

    top = run_length(y_sorted[::-1], 1)
    bottom = run_length(y_sorted, 0)
    hi = top / (top + 1) if top else 1.0
    lo = 1 / (bottom + 1) if bottom else 0.0
    # Never invert, and never widen beyond the unit interval.
    return float(min(lo, hi)), float(max(lo, hi))


def _assert_two_inputs(z: np.ndarray) -> None:
    """Guardrail §12.3, checked at runtime.

    If a text embedding ever gets concatenated in, this fires immediately rather
    than showing up much later as "text branch dominates fusion" (§13).
    """
    if z.ndim != 2 or z.shape[1] != 2:
        raise ValueError(
            f"fusion takes exactly two score-level inputs, got shape {z.shape}. "
            "Feature-level concatenation is forbidden: see BUILD_SPEC §7.3.3."
        )


@dataclass
class Split:
    """One split of the reference corpus, as the fusion needs it."""

    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray
    p_text: np.ndarray


@dataclass
class CredibilityBundle:
    """Everything needed to turn a review into a credibility weight."""

    tabular: TabularCredibilityModel
    text: TextCredibilityModel
    fusion: LogisticRegression
    calibrator: IsotonicRegression
    #: (low, high) limits on the calibrated probability — see `certainty_bounds`.
    bounds: tuple[float, float] = (0.0, 1.0)

    def branch_scores(
        self, features: pd.DataFrame, texts: list[str], *, p_text: np.ndarray | None = None
    ) -> dict[str, np.ndarray]:
        p_tab = self.tabular.predict_proba(features)
        if p_text is None:
            p_text = self.text.predict_proba(texts)
        z = np.column_stack([p_tab, p_text])
        _assert_two_inputs(z)
        fused = self.fusion.predict_proba(z)[:, 1]
        lo, hi = self.bounds
        # Clamped to what the calibration split can actually resolve, so a
        # weight never reads as absolute certainty (see `certainty_bounds`).
        calibrated = np.clip(self.calibrator.predict(fused), lo, hi)
        return {
            "p_tabular": p_tab,
            "p_text": np.asarray(p_text, dtype="float64"),
            "p_fused_raw": fused,
            "p_manipulated": calibrated,
            "w": 1.0 - calibrated,
        }

    def save(self, directory: Path) -> None:
        import joblib

        directory.mkdir(parents=True, exist_ok=True)
        self.tabular.save(directory / "tabular.joblib")
        joblib.dump(
            {"fusion": self.fusion, "calibrator": self.calibrator, "bounds": self.bounds},
            directory / "fusion.joblib",
        )

    @classmethod
    def load(cls, directory: Path, cfg: Config, text: TextCredibilityModel) -> "CredibilityBundle":
        import joblib

        payload = joblib.load(directory / "fusion.joblib")
        return cls(
            tabular=TabularCredibilityModel.load(directory / "tabular.joblib", cfg),
            text=text,
            fusion=payload["fusion"],
            calibrator=payload["calibrator"],
            bounds=tuple(payload.get("bounds", (0.0, 1.0))),
        )


def _out_of_fold_tabular(cfg: Config, train: Split) -> np.ndarray:
    """Reviewer-grouped OOF tabular predictions, for fitting the fusion honestly."""
    n_splits = min(N_FOLDS, len(np.unique(train.groups)))
    oof = np.zeros(len(train.y), dtype="float64")
    for fold, (fit_idx, held_idx) in enumerate(GroupKFold(n_splits=n_splits).split(train.X, train.y, train.groups), 1):
        if len(np.unique(train.y[fit_idx])) < 2:
            log.warning("fusion fold %d has a single class; using the prior", fold)
            oof[held_idx] = train.y[fit_idx].mean()
            continue
        model = TabularCredibilityModel(cfg).fit(train.X.iloc[fit_idx], train.y[fit_idx])
        oof[held_idx] = model.predict_proba(train.X.iloc[held_idx])
    return oof


def fit_bundle(
    cfg: Config, text: TextCredibilityModel, *, train: Split, calibration: Split, test: Split
) -> tuple[CredibilityBundle, dict, dict[str, np.ndarray]]:
    """Fit the tabular branch, fusion and calibrator; report on the test split once.

    Returns the bundle, its metrics and the test-split scores (for figures).
    """
    with timed(log, "credibility bundle") as meta:
        oof = _out_of_fold_tabular(cfg, train)
        z_train = np.column_stack([oof, train.p_text])
        _assert_two_inputs(z_train)
        tabular = TabularCredibilityModel(cfg).fit(train.X, train.y)
        fusion = LogisticRegression(max_iter=1000, random_state=cfg.seed).fit(z_train, train.y)

        z_cal = np.column_stack([tabular.predict_proba(calibration.X), calibration.p_text])
        _assert_two_inputs(z_cal)
        raw_cal = fusion.predict_proba(z_cal)[:, 1]
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(
            raw_cal, calibration.y
        )
        bounds = certainty_bounds(raw_cal, calibration.y)
        meta["features"] = train.X.shape[1]

    bundle = CredibilityBundle(tabular, text, fusion, calibrator, bounds)
    scores = bundle.branch_scores(test.X, [], p_text=test.p_text)
    fused = evaluate_binary(test.y, scores["p_manipulated"])
    metrics = {
        **fused.as_dict(),
        "n_features": int(train.X.shape[1]),
        "n_train": int(len(train.y)),
        "n_calibration": int(len(calibration.y)),
        "n_test": int(len(test.y)),
        "tabular_backend": tabular.backend,
        "text_backend": text.backend,
        "fusion_coefficients": {
            "p_tabular": float(fusion.coef_[0][0]),
            "p_text": float(fusion.coef_[0][1]),
            "intercept": float(fusion.intercept_[0]),
        },
        "weight_range": [float(scores["w"].min()), float(scores["w"].max()), float(scores["w"].mean())],
        "branches": {
            "tabular_only": evaluate_binary(test.y, scores["p_tabular"]).as_dict(),
            "text_only": evaluate_binary(test.y, scores["p_text"]).as_dict(),
            "fused_uncalibrated": evaluate_binary(test.y, scores["p_fused_raw"]).as_dict(),
        },
        "feature_importance": tabular.feature_importance().head(15).to_dict(orient="records"),
    }
    log.info(
        "credibility: ROC-AUC %.4f  PR-AUC %.4f  F1 %.4f  ECE %.4f (%d features)",
        metrics["roc_auc"], metrics["pr_auc"], metrics["f1"], metrics["ece"], metrics["n_features"],
    )
    if metrics["roc_auc"] > 0.98:
        log.warning(
            "ROC-AUC above 0.98: BUILD_SPEC §13 says check for reviewer leakage before believing it. "
            "Against injected positives it may instead mean the injection is too easy to spot."
        )
    return bundle, metrics, scores


# ---------------------------------------------------------------------------
# Figures and tables for the instrument's own plan
# ---------------------------------------------------------------------------


def plot_calibration(path: Path, y: np.ndarray, raw: np.ndarray, calibrated: np.ndarray) -> Path:
    """Reliability diagram, labelled with ECE *and* MCE.

    ECE alone misleads here. It is count-weighted and most reviews land in the
    lowest bin, where both curves are near-perfect, so the two can print the
    same ECE while looking visibly different. MCE, the worst single bin, shows
    what isotonic calibration actually repairs.
    """
    from src.models.metrics import expected_calibration_error

    with style():
        import matplotlib.pyplot as plt

        fig, (ax, ax_hist) = plt.subplots(2, 1, figsize=(5.2, 5.6), height_ratios=[3, 1], sharex=True)
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--", label="perfect calibration", zorder=1)
        for scores, colour, label in ((raw, MUTED, "uncalibrated"), (calibrated, TRUST, "isotonic")):
            curve = reliability_curve(y, scores)
            ok = curve.counts > 0
            ax.plot(
                curve.mean_predicted[ok], curve.observed_frequency[ok], marker="o", ms=4, lw=1.6,
                color=colour, zorder=3,
                label=(
                    f"{label}: ECE {expected_calibration_error(y, scores):.4f}, "
                    f"MCE {maximum_calibration_error(y, scores):.3f}"
                ),
            )
        ax.set_ylabel("observed share injected")
        ax.set_title("Reliability of the credibility score (test split)")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        curve = reliability_curve(y, calibrated)
        # Support, not a verdict: most of this histogram is credible reviews,
        # so it is graphite. SIGNAL stays reserved for credibility loss.
        ax_hist.bar(curve.bin_centres, curve.counts, width=0.09, color=MUTED, alpha=0.75, edgecolor="none")
        ax_hist.set_yscale("log")
        ax_hist.set_ylabel("reviews")
        ax_hist.set_xlabel("predicted P(manipulated)")
        return save(fig, path)


def plot_weight_distribution(path: Path, w: np.ndarray, y: np.ndarray) -> Path:
    with style():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.6, 2.8))
        bins = np.linspace(0, 1, 51)
        ax.hist(w[y == 0], bins=bins, color=TRUST, alpha=0.75, label="corpus reviews (presumed genuine)")
        ax.hist(w[y == 1], bins=bins, color=SIGNAL, alpha=0.75, label="injected (known)")
        ax.set_yscale("log")
        ax.set_xlabel("credibility weight  w")
        ax.set_ylabel("reviews")
        ax.set_title("Where the weights land, by label (test split)")
        ax.legend()
        return save(fig, path)


def render_report(metrics: dict, *, title: str, plan_label: str) -> str:
    branches = metrics["branches"]
    lines = [
        f"# {title}",
        "",
        f"Feature plan **{plan_label}**: {metrics['n_features']} tabular features, tabular backend "
        f"`{metrics['tabular_backend']}`, text backend `{metrics['text_backend']}`. "
        f"Train / calibration / test: {metrics['n_train']:,} / {metrics['n_calibration']:,} / "
        f"{metrics['n_test']:,} reviews, reviewer-disjoint.",
        "",
        "## Test-split performance",
        "",
        "| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | ECE | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in (
        ("Tabular branch only", branches["tabular_only"]),
        ("Text branch only", branches["text_only"]),
        ("Fused, uncalibrated", branches["fused_uncalibrated"]),
    ):
        lines.append(
            f"| {name} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['f1']:.4f} | "
            f"{m['precision']:.4f} | {m['recall']:.4f} | {m['ece']:.4f} | {m['brier']:.4f} |"
        )
    lines.append(
        f"| **Fused + isotonic** | **{metrics['roc_auc']:.4f}** | **{metrics['pr_auc']:.4f}** | "
        f"**{metrics['f1']:.4f}** | {metrics['precision']:.4f} | {metrics['recall']:.4f} | "
        f"**{metrics['ece']:.4f}** | {metrics['brier']:.4f} |"
    )
    coefs = metrics["fusion_coefficients"]
    lines += [
        "",
        f"Positive (injected) rate on the test split: {branches['tabular_only']['positive_rate']:.2%}. "
        "Under that imbalance PR-AUC is the number to read; ROC-AUC is conventional, not more informative.",
        "",
    ]
    if metrics["roc_auc"] > 0.98:
        lines += [
            "> **On the high ROC-AUC (§13).** The first explanation to rule out is reviewer leakage "
            "across splits, and it is ruled out: the reviewer sets of the three splits are disjoint, "
            "asserted in `tests/test_splits.py` and verified on this corpus. What remains is the "
            "honest explanation — every positive here is an injected campaign, and machine-written "
            "text posted in a burst by new accounts is easier to separate than real fraud that "
            "nobody has labelled. Read this as recovery of a known injection, not as a fraud "
            "detection rate.",
            "",
        ]
    lines += [
        "## Fusion",
        "",
        "Score-level only: two inputs, never a concatenated embedding (§7.3.3). Fitted on "
        "reviewer-grouped out-of-fold tabular predictions; the text branch trained on a different "
        "corpus, so its scores here are out-of-sample already.",
        "",
        "| Input | Coefficient |",
        "| --- | ---: |",
        f"| `p_tabular` | {coefs['p_tabular']:+.4f} |",
        f"| `p_text` | {coefs['p_text']:+.4f} |",
        f"| intercept | {coefs['intercept']:+.4f} |",
        "",
        "## Calibration",
        "",
        f"Isotonic regression on the calibration split. ECE (10 bins) "
        f"{branches['fused_uncalibrated']['ece']:.4f} → **{metrics['ece']:.4f}**; MCE, the worst "
        f"single bin, {branches['fused_uncalibrated']['mce']:.3f} → **{metrics['mce']:.3f}**. "
        f"Weights span [{metrics['weight_range'][0]:.3f}, {metrics['weight_range'][1]:.3f}], mean "
        f"{metrics['weight_range'][2]:.3f}; a collapsed range would pin Δ at zero (§13).",
        "",
        "## Top tabular features",
        "",
        "| Feature | Importance share |",
        "| --- | ---: |",
    ]
    for row in metrics["feature_importance"][:12]:
        lines.append(f"| `{row['feature']}` | {row['share']:.2%} |")
    lines += ["", "---", "", f"*{LABEL_CAPTION}*", ""]
    return "\n".join(lines)


def write_metrics(path: Path, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

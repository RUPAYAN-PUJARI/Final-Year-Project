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

* **Base branches** — training split.
* **Fusion weights** — *out-of-fold* predictions on the training split, with
  folds grouped by ``reviewer_id`` so the reviewer-disjointness that makes the
  whole evaluation valid also holds inside the stack. Fitting the fusion on
  in-sample branch predictions would teach it that both branches are far more
  confident than they really are.
* **Isotonic calibration** — the calibration split, which no model has trained
  on. This is the §13 failure mode "ECE high despite good AUC": calibrating on
  training data produces a curve that flatters an overfit score.
* **Reporting** — the test split, once.

The credibility weight is ``w = 1 − P(manipulated)``, clipped into
``[weight_floor, 1]``.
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

from src import artifacts
from src.config import Config, FeatureFamilies
from src.logging_conf import get_logger, timed
from src.models.credibility_tabular import TabularCredibilityModel
from src.models.credibility_text import TextCredibilityModel, texts_from
from src.models.metrics import evaluate_binary, maximum_calibration_error, reliability_curve
from src.plotting import GRID, MUTED, SIGNAL, TRUST, save, style

log = get_logger(__name__)

N_FOLDS = 5


def _assert_two_inputs(z: np.ndarray) -> None:
    """Guardrail §12.3, checked at runtime.

    If a text embedding ever gets concatenated in, this fires immediately rather
    than showing up much later as "text branch dominates fusion" (§13).
    """
    if z.ndim != 2 or z.shape[1] != 2:
        raise ValueError(
            f"fusion takes exactly two score-level inputs, got shape {z.shape}. "
            "Feature-level concatenation is forbidden — see BUILD_SPEC §7.3.3."
        )


@dataclass
class CredibilityBundle:
    """Everything needed to turn a review into a credibility weight."""

    tabular: TabularCredibilityModel
    text: TextCredibilityModel
    fusion: LogisticRegression
    calibrator: IsotonicRegression
    weight_floor: float
    slug: str

    def probability(self, features: pd.DataFrame, texts: list[str]) -> np.ndarray:
        """Calibrated P(manipulated) for each review."""
        p_tab = self.tabular.predict_proba(features)
        p_text = self.text.predict_proba(texts)
        z = np.column_stack([p_tab, p_text])
        _assert_two_inputs(z)
        fused = self.fusion.predict_proba(z)[:, 1]
        return np.clip(self.calibrator.predict(fused), 0.0, 1.0)

    def weights(self, features: pd.DataFrame, texts: list[str]) -> np.ndarray:
        """w = 1 − P(manipulated), floored."""
        return np.clip(1.0 - self.probability(features, texts), self.weight_floor, 1.0)

    def branch_scores(self, features: pd.DataFrame, texts: list[str]) -> dict[str, np.ndarray]:
        p_tab = self.tabular.predict_proba(features)
        p_text = self.text.predict_proba(texts)
        z = np.column_stack([p_tab, p_text])
        _assert_two_inputs(z)
        fused = self.fusion.predict_proba(z)[:, 1]
        calibrated = np.clip(self.calibrator.predict(fused), 0.0, 1.0)
        return {
            "p_tabular": p_tab,
            "p_text": p_text,
            "p_fused_raw": fused,
            "p_manipulated": calibrated,
            "w": np.clip(1.0 - calibrated, self.weight_floor, 1.0),
        }

    def save(self, cfg: Config) -> None:
        import joblib

        self.tabular.save(artifacts.credibility_tabular(cfg, self.slug))
        self.text.save(artifacts.credibility_text(cfg))
        joblib.dump(
            {
                "fusion": self.fusion,
                "calibrator": self.calibrator,
                "weight_floor": self.weight_floor,
                "slug": self.slug,
            },
            artifacts.fusion(cfg, self.slug),
        )

    @classmethod
    def load(cls, cfg: Config, slug: str = "full") -> "CredibilityBundle":
        import joblib

        path = artifacts.fusion(cfg, slug)
        if not path.exists():
            raise FileNotFoundError(
                f"No fusion model at {path}. Run `python -m src.cli train-credibility` first."
            )
        payload = joblib.load(path)
        return cls(
            tabular=TabularCredibilityModel.load(artifacts.credibility_tabular(cfg, slug), cfg),
            text=TextCredibilityModel.load(artifacts.credibility_text(cfg), cfg),
            fusion=payload["fusion"],
            calibrator=payload["calibrator"],
            weight_floor=payload["weight_floor"],
            slug=payload["slug"],
        )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _labelled(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["label_weak"].notna()]
    if out.empty:
        raise ValueError(
            "no labelled rows available. The credibility model needs weak labels — use the "
            "synthetic corpus, or a Yelp release that ships platform-filter flags (BUILD_SPEC §6)."
        )
    return out


def _out_of_fold_scores(
    cfg: Config, train: pd.DataFrame, X_train: pd.DataFrame, y: np.ndarray
) -> np.ndarray:
    """Reviewer-grouped OOF branch predictions, for fitting the fusion honestly."""
    groups = train["reviewer_id"].to_numpy()
    n_splits = min(N_FOLDS, len(np.unique(groups)))
    oof = np.zeros((len(train), 2), dtype="float64")
    texts = texts_from(train)

    splitter = GroupKFold(n_splits=n_splits)
    for fold, (fit_idx, held_idx) in enumerate(splitter.split(X_train, y, groups), 1):
        if len(np.unique(y[fit_idx])) < 2 or len(np.unique(y[held_idx])) < 2:
            log.warning("fold %d has a single class; falling back to the prior", fold)
            oof[held_idx, :] = y[fit_idx].mean()
            continue
        tab = TabularCredibilityModel(cfg).fit(X_train.iloc[fit_idx], y[fit_idx])
        txt = TextCredibilityModel(cfg).fit([texts[i] for i in fit_idx], y[fit_idx])
        oof[held_idx, 0] = tab.predict_proba(X_train.iloc[held_idx])
        oof[held_idx, 1] = txt.predict_proba([texts[i] for i in held_idx])
        log.info("fusion: fold %d/%d done", fold, n_splits)

    return oof


def train_credibility(
    cfg: Config, families: FeatureFamilies | None = None, *, write_reports: bool = True
) -> dict:
    """Fit both branches, the fusion and the calibrator; report on the test split."""
    from src.features.assemble import load_features
    from src.models.sentiment import load_corpus

    families = families or FeatureFamilies()
    slug = families.slug()

    corpus = load_corpus(cfg).set_index("review_id", drop=False)
    splits = {}
    for name in ("train", "calibration", "test"):
        features = load_features(cfg, name, slug)
        rows = corpus.loc[features.index]
        labelled = _labelled(rows)
        splits[name] = (features.loc[labelled.index], labelled)

    X_train, train = splits["train"]
    y_train = train["label_weak"].to_numpy(dtype="int64")

    with timed(log, "credibility branches"):
        oof = _out_of_fold_scores(cfg, train, X_train, y_train)
        _assert_two_inputs(oof)

        tabular = TabularCredibilityModel(cfg).fit(X_train, y_train)
        text = TextCredibilityModel(cfg).fit(texts_from(train), y_train)

    fusion = LogisticRegression(max_iter=1000, random_state=cfg.seed).fit(oof, y_train)
    log.info(
        "fusion weights: tabular=%.3f text=%.3f intercept=%.3f",
        fusion.coef_[0][0],
        fusion.coef_[0][1],
        fusion.intercept_[0],
    )

    # Calibrate on the calibration split — data no model above has seen.
    X_cal, cal = splits["calibration"]
    y_cal = cal["label_weak"].to_numpy(dtype="int64")
    z_cal = np.column_stack(
        [tabular.predict_proba(X_cal), text.predict_proba(texts_from(cal))]
    )
    _assert_two_inputs(z_cal)
    fused_cal = fusion.predict_proba(z_cal)[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(fused_cal, y_cal)

    bundle = CredibilityBundle(
        tabular=tabular,
        text=text,
        fusion=fusion,
        calibrator=calibrator,
        weight_floor=cfg.credibility.weight_floor,
        slug=slug,
    )
    bundle.save(cfg)

    # Report on test, once.
    X_test, test = splits["test"]
    y_test = test["label_weak"].to_numpy(dtype="int64")
    scores = bundle.branch_scores(X_test, texts_from(test))

    report = evaluate_binary(y_test, scores["p_manipulated"])
    uncalibrated = evaluate_binary(y_test, scores["p_fused_raw"])
    tab_only = evaluate_binary(y_test, scores["p_tabular"])
    text_only = evaluate_binary(y_test, scores["p_text"])

    metrics = {
        **report.as_dict(),
        "slug": slug,
        "n_features": len(X_train.columns),
        "tabular_backend": tabular.backend,
        "text_backend": text.backend,
        "fusion_coefficients": {
            "p_tabular": float(fusion.coef_[0][0]),
            "p_text": float(fusion.coef_[0][1]),
            "intercept": float(fusion.intercept_[0]),
        },
        "weight_range": [
            float(scores["w"].min()),
            float(scores["w"].max()),
            float(scores["w"].mean()),
        ],
        "branches": {
            "tabular_only": tab_only.as_dict(),
            "text_only": text_only.as_dict(),
            "fused_uncalibrated": uncalibrated.as_dict(),
        },
    }

    if write_reports:
        _plot_calibration(
            cfg,
            y_test,
            scores["p_fused_raw"],
            scores["p_manipulated"],
            report.ece,
            uncalibrated.ece,
            report.mce,
            uncalibrated.mce,
        )
        _plot_weight_distribution(cfg, scores["w"], y_test)
        _write_report(cfg, metrics, tabular)
        artifacts.table(cfg, f"credibility_metrics__{slug}.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )

    log.info(
        "credibility[%s]: ROC-AUC %.4f  PR-AUC %.4f  F1 %.4f  ECE %.4f (uncalibrated %.4f)",
        slug,
        metrics["roc_auc"],
        metrics["pr_auc"],
        metrics["f1"],
        metrics["ece"],
        uncalibrated.ece,
    )
    if metrics["roc_auc"] > 0.98:
        log.warning(
            "ROC-AUC above 0.98 — BUILD_SPEC §13 says check for reviewer leakage before believing it. "
            "Run `python -m src.cli split` and confirm the leakage test passes."
        )
    return metrics


# ---------------------------------------------------------------------------
# Figures and tables
# ---------------------------------------------------------------------------


def _plot_calibration(
    cfg: Config,
    y: np.ndarray,
    raw: np.ndarray,
    calibrated: np.ndarray,
    ece: float,
    ece_raw: float,
    mce: float | None = None,
    mce_raw: float | None = None,
) -> Path:
    """Reliability diagram, labelled with ECE *and* MCE.

    ECE alone is misleading here. It is count-weighted, and ~95% of reviews land
    in the lowest bin where both curves are near-perfect, so the two can print
    the same ECE while looking visibly different. MCE — the worst single bin —
    is what shows the improvement isotonic actually makes.
    """
    curve_raw = reliability_curve(y, raw)
    curve_cal = reliability_curve(y, calibrated)
    if mce is None:
        mce = maximum_calibration_error(y, calibrated)
    if mce_raw is None:
        mce_raw = maximum_calibration_error(y, raw)

    with style():
        import matplotlib.pyplot as plt

        fig, (ax, ax_hist) = plt.subplots(
            2, 1, figsize=(5.2, 5.6), height_ratios=[3, 1], sharex=True
        )
        ax.plot([0, 1], [0, 1], color=GRID, lw=1, ls="--", label="perfect calibration", zorder=1)

        for curve, colour, label, ece_value, mce_value in (
            (curve_raw, MUTED, "uncalibrated", ece_raw, mce_raw),
            (curve_cal, TRUST, "isotonic", ece, mce),
        ):
            ok = curve.counts > 0
            ax.plot(
                curve.mean_predicted[ok],
                curve.observed_frequency[ok],
                marker="o",
                ms=4,
                lw=1.6,
                color=colour,
                label=f"{label} — ECE {ece_value:.4f}, MCE {mce_value:.3f}",
                zorder=3,
            )

        ax.set_ylabel("observed frequency of manipulation")
        ax.set_title("Reliability of the credibility score (test split)")
        ax.legend(loc="upper left", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax_hist.bar(
            curve_cal.bin_centres,
            curve_cal.counts,
            width=0.09,
            color=SIGNAL,
            alpha=0.75,
            edgecolor="none",
        )
        ax_hist.set_yscale("log")
        ax_hist.set_ylabel("reviews")
        ax_hist.set_xlabel("predicted P(manipulated)")

        return save(fig, artifacts.figure(cfg, "calibration.png"))


def _plot_weight_distribution(cfg: Config, w: np.ndarray, y: np.ndarray) -> Path:
    with style():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.6, 2.8))
        bins = np.linspace(0, 1, 51)
        ax.hist(w[y == 0], bins=bins, color=TRUST, alpha=0.75, label="genuine (ground truth)")
        ax.hist(w[y == 1], bins=bins, color=SIGNAL, alpha=0.75, label="manipulated (ground truth)")
        ax.set_yscale("log")
        ax.set_xlabel("credibility weight  w")
        ax.set_ylabel("reviews")
        ax.set_title("Where the weights land, by true class")
        ax.legend()
        return save(fig, artifacts.figure(cfg, "weight_distribution.png"))


def _write_report(cfg: Config, metrics: dict, tabular: TabularCredibilityModel) -> None:
    branches = metrics["branches"]
    lines = [
        "# Credibility model",
        "",
        f"Configuration **{metrics['slug']}** — {metrics['n_features']} tabular features, "
        f"tabular backend `{metrics['tabular_backend']}`, text backend `{metrics['text_backend']}`.",
        "",
        "## Test-split performance",
        "",
        "| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | ECE | Brier |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = [
        ("Tabular branch only", branches["tabular_only"]),
        ("Text branch only", branches["text_only"]),
        ("Fused, uncalibrated", branches["fused_uncalibrated"]),
    ]
    for name, m in rows:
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
        f"Positive class rate on the test split: {branches['tabular_only']['positive_rate']:.2%}. "
        "PR-AUC is the metric to read under that imbalance; ROC-AUC is reported alongside it "
        "because it is conventional, not because it is more informative here.",
        "",
        "## Fusion",
        "",
        "Score-level only — two inputs, never a concatenated embedding (§7.3.3).",
        "",
        "| Input | Coefficient |",
        "| --- | ---: |",
        f"| `p_tabular` | {coefs['p_tabular']:+.4f} |",
        f"| `p_text` | {coefs['p_text']:+.4f} |",
        f"| intercept | {coefs['intercept']:+.4f} |",
        "",
        "Fusion weights are fitted on **reviewer-grouped out-of-fold** predictions from the "
        "training split, so neither branch is scored on data it was fitted on.",
        "",
        "## Calibration",
        "",
        f"Isotonic regression fitted on the calibration split. ECE (10 bins) moved from "
        f"{branches['fused_uncalibrated']['ece']:.4f} to **{metrics['ece']:.4f}**, and MCE — the "
        f"worst single bin — from {branches['fused_uncalibrated']['mce']:.3f} to "
        f"**{metrics['mce']:.3f}**.",
        "",
        "Read MCE rather than ECE here. ECE is count-weighted and roughly 95% of reviews land in "
        "the lowest-probability bin, where both curves are already accurate, so ECE barely moves "
        "even when the middle of the range is visibly repaired. The reliability diagram shows "
        "what actually changed: `reports/figures/calibration.png`.",
        "",
        f"Resulting weights span [{metrics['weight_range'][0]:.3f}, {metrics['weight_range'][1]:.3f}] "
        f"with mean {metrics['weight_range'][2]:.3f}. A collapsed range here would drive Δ to zero "
        "at every contamination rate (§13).",
        "",
        "## Top tabular features",
        "",
        "| Feature | Importance share |",
        "| --- | ---: |",
    ]
    for _, r in tabular.feature_importance().head(12).iterrows():
        lines.append(f"| `{r['feature']}` | {r['share']:.2%} |")

    lines += [
        "",
        "---",
        "",
        "*Labels are ground truth by construction on the synthetic corpus, and platform-filter "
        "proxies on Yelp releases. Neither is a verified fraud finding; the system reports a "
        "statistical likelihood, not an accusation (§12.6).*",
        "",
    ]
    artifacts.table(cfg, f"credibility_report__{metrics['slug']}.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    if metrics["slug"] == "full":
        artifacts.table(cfg, "credibility_report.md").write_text("\n".join(lines), encoding="utf-8")

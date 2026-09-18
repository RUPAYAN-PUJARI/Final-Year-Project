"""Assemble the headline results into one summary.

Writes ``reports/RESULTS.md`` and splices the same block into the README
between its ``<!-- RESULTS -->`` markers. Generated rather than hand-written so
the numbers in the README cannot drift from the numbers in ``reports/``.

Every section degrades to a "not run yet" line if its artefact is missing, so
this works after a partial pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import PROJECT_ROOT, Config, get_feature_families
from src.logging_conf import get_logger

log = get_logger(__name__)

START = "<!-- RESULTS -->"
END = "<!-- /RESULTS -->"


def _load(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _missing(what: str, command: str) -> list[str]:
    return [f"*{what} has not been run yet — `{command}`.*", ""]


def build(cfg: Config) -> str:
    tables = cfg.paths.tables
    slug = get_feature_families().slug()
    lines: list[str] = []

    # -- corpus ------------------------------------------------------------
    ingestion = _load(tables / "ingestion_report.json")
    if ingestion:
        card = ingestion["cardinality"]
        lines += [
            "### Corpus",
            "",
            f"`{ingestion['source']}` — **{ingestion['rows_out']:,} reviews** across "
            f"{card['products']:,} products and {card['reviewers']:,} reviewers, "
            f"{ingestion['date_range']['min'][:10]} to {ingestion['date_range']['max'][:10]}. "
            f"{ingestion['labels']['positive_rate_among_labelled']:.1%} of labelled rows are "
            "manipulated.",
            "",
        ]

    # -- sentiment ---------------------------------------------------------
    sentiment = _load(tables / "sentiment_comparison.json")
    lines += ["### Sentiment against the mandatory baselines", ""]
    if sentiment:
        lines += [
            "| System | Accuracy | Macro-F1 | F1 neutral |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in sentiment["rows"]:
            bold = "**" if row["system"].startswith("TrustLens") else ""
            lines.append(
                f"| {bold}{row['system']}{bold} | {row['accuracy']:.4f} | "
                f"{bold}{row['macro_f1']:.4f}{bold} | {row['f1_neutral']:.4f} |"
            )
        lines += [
            "",
            sentiment["verdict"],
            "",
            "The neutral class is where the lexicon methods collapse: three stars is a withheld "
            "judgement rather than a negative one, and a polarity lexicon has nothing to key on.",
            "",
        ]
    else:
        lines += _missing("The sentiment comparison", "python -m src.cli eval-sentiment")

    # -- credibility -------------------------------------------------------
    credibility = _load(tables / f"credibility_metrics__{slug}.json")
    lines += ["### Credibility model", ""]
    if credibility:
        branches = credibility["branches"]
        lines += [
            "| Model | ROC-AUC | PR-AUC | F1 | ECE |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for label, key in (
            ("Tabular branch only", "tabular_only"),
            ("Text branch only", "text_only"),
            ("Fused, uncalibrated", "fused_uncalibrated"),
        ):
            m = branches[key]
            lines.append(
                f"| {label} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['f1']:.4f} | {m['ece']:.4f} |"
            )
        lines.append(
            f"| **Fused + isotonic** | **{credibility['roc_auc']:.4f}** | "
            f"**{credibility['pr_auc']:.4f}** | **{credibility['f1']:.4f}** | "
            f"**{credibility['ece']:.4f}** |"
        )
        low, high, mean = credibility["weight_range"]
        lines += [
            "",
            f"Positive rate on the test split is "
            f"{branches['tabular_only']['positive_rate']:.2%}, so PR-AUC is the number to read. "
            f"Isotonic calibration moved ECE from {branches['fused_uncalibrated']['ece']:.4f} to "
            f"{credibility['ece']:.4f}; weights span [{low:.3f}, {high:.3f}] with mean {mean:.3f}. "
            "A collapsed weight range would drive Δ to zero at every contamination rate.",
            "",
            "Reliability diagram: `reports/figures/calibration.png`.",
            "",
        ]

        # Report it when fusion does not pay. A weak branch can drag a strong
        # one down, and a table that quietly buries that is not worth printing.
        tabular_pr = branches["tabular_only"]["pr_auc"]
        if tabular_pr > credibility["pr_auc"]:
            lines += [
                f"**Worth stating plainly:** the tabular branch alone reaches PR-AUC "
                f"{tabular_pr:.4f}, above the fused model's {credibility['pr_auc']:.4f}. "
                f"The text branch is weak here ({branches['text_only']['pr_auc']:.4f}) and the "
                "fusion still gives it non-trivial weight, so combining costs a little rather "
                "than paying. That is a property of this corpus — a large share of its bought "
                "reviews are written in an ordinary register precisely so that text evidence "
                "will not catch them — and it is the kind of result the ablation exists to "
                "surface rather than hide.",
                "",
            ]
    else:
        lines += _missing("The credibility model", "python -m src.cli train-credibility")

    # -- contamination -----------------------------------------------------
    contamination = _load(tables / "contamination_results.json")
    lines += ["### Controlled contamination — the central experiment", ""]
    if contamination:
        summary = contamination["summary"]
        metrics = contamination["metrics"]
        for polarity in ("positive", "negative"):
            rows = [r for r in summary if r["polarity"] == polarity]
            if not rows:
                continue
            label = "Positive injection (promotional inflation)" if polarity == "positive" else \
                    "Negative injection (review bombing)"
            lines += [
                f"**{label}**",
                "",
                "| True rate | Δ | S_naive | S_trust | E |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
            for r in sorted(rows, key=lambda x: x["true_rate"]):
                lines.append(
                    f"| {r['true_rate']:.0%} | **{r['delta_mean']:+.4f}** ± {r['delta_std']:.4f} | "
                    f"{r['naive_mean']:+.4f} | {r['trust_mean']:+.4f} | {r['exposure_mean']:.4f} |"
                )
            m = metrics[polarity]
            lines += [
                "",
                f"Monotonic: **{m['monotonic']}** · correlation r = **{m['correlation']:+.4f}** · "
                f"Δ at 0% injection {m['delta_at_zero']:+.4f} (the false-alarm floor)",
                "",
            ]
        lines += [
            metrics["verdict"],
            "",
            "Figure: `reports/figures/contamination_curve.png`. Δ is in sentiment units and cannot "
            "be differenced against a rate, so recovery error is measured on E, which shares the "
            "rate's scale by construction.",
            "",
        ]
    else:
        lines += _missing("The contamination experiment", "python -m src.cli contamination")

    # -- ablation ----------------------------------------------------------
    ablation = _load(tables / "ablation_results.json")
    lines += ["### Ablation", ""]
    if ablation:
        lines += [
            "| Configuration | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for row in ablation:
            bold = "**" if row["configuration"] == "Full model" else ""
            lines.append(
                f"| {bold}{row['configuration']}{bold} | {row['roc_auc']:.4f} | "
                f"{row['pr_auc']:.4f} | {row['f1']:.4f} | {row['ece']:.4f} | "
                f"{row['delta_span']:+.4f} | {row['recovery_mae']:.4f} |"
            )

        full = next((r for r in ablation if r["configuration"] == "Full model"), None)
        drops = [r for r in ablation if r["configuration"].startswith("−")]
        if full and drops:
            worst = max(drops, key=lambda r: full["pr_auc"] - r["pr_auc"])
            lines += [
                "",
                f"Removing **{worst['configuration'].replace('− ', '')}** costs the most PR-AUC "
                f"({full['pr_auc'] - worst['pr_auc']:.4f} lost) — it is the load-bearing family.",
            ]
        text_only = next((r for r in ablation if r["configuration"] == "Text only"), None)
        if full and text_only:
            lines.append(
                f"**Text only** reaches PR-AUC {text_only['pr_auc']:.4f} against the full model's "
                f"{full['pr_auc']:.4f}. That gap is what the account-level and graph-level evidence "
                "buys, and it is the argument for this project over a plain text classifier."
            )
        hard = next((r for r in ablation if r["configuration"].startswith("Hard filter")), None)
        if full and hard:
            better = "Soft weighting" if hard["recovery_mae"] > full["recovery_mae"] else "Hard filtering"
            lines.append(
                f"{better} recovers the injection rate more accurately (soft "
                f"{full['recovery_mae']:.4f} against hard {hard['recovery_mae']:.4f}), which answers "
                "the §1.4 design question with evidence rather than assertion."
            )
        lines += ["", "Figure: `reports/figures/ablation.png`.", ""]
    else:
        lines += _missing("The ablation study", "python -m src.cli ablation")

    # -- cost --------------------------------------------------------------
    budget = _load(tables / "feature_time_budget.json")
    if budget:
        timings = budget["timings"]
        total = sum(t["seconds"] for t in timings)
        rows = max(t["rows"] for t in timings)
        parts = ", ".join(f"{t['family']} {t['seconds']:.0f}s" for t in timings)
        lines += [
            "### Cost",
            "",
            f"Feature extraction over {rows:,} reviews: **{total:.0f}s** total ({parts}). "
            "Perplexity is excluded — it is cached by a hash of the review text and only ever scores text it has not seen.",
            "",
        ]

    return "\n".join(lines).rstrip() + "\n"


def run(cfg: Config) -> Path:
    """Write reports/RESULTS.md and splice it into the README."""
    body = build(cfg)
    out = cfg.paths.reports / "RESULTS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("# Results\n\n" + body, encoding="utf-8")

    readme = PROJECT_ROOT / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        if START in text and END in text:
            head, rest = text.split(START, 1)
            _, tail = rest.split(END, 1)
            readme.write_text(f"{head}{START}\n\n{body}\n{END}{tail}", encoding="utf-8")
            log.info("README results block updated")
        else:
            log.warning("README has no %s / %s markers; skipped splicing", START, END)

    log.info("results summary -> %s", out)
    return out

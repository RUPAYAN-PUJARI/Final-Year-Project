"""Assemble ``reports/RESULTS.md`` from the experiment outputs.

Every number here is read from an artefact another command wrote; nothing is
recomputed and nothing is typed in by hand, so the summary cannot drift from
the tables it summarises. The same block is spliced into the README between its
markers, so the README cannot drift either.

A result that has not been produced yet is reported as missing, with the command
that produces it. Silence would read as "nothing to report".
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import PROJECT_ROOT, Config
from src.features.plan import requirement_table
from src.logging_conf import get_logger

log = get_logger(__name__)

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def _load(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:  # pragma: no cover - a half-written artefact
        log.warning("could not parse %s", path)
        return None


def _missing(what: str, command: str) -> list[str]:
    return [f"*{what} has not been run yet: `{command}`.*", ""]


def build(cfg: Config) -> str:
    tables = cfg.paths.tables
    lines = [
        "# Results",
        "",
        "Every number below is read from `reports/tables/`. Regenerate with "
        "`python -m src.cli reproduce`.",
        "",
    ]

    meta = _load(cfg.paths.models / "instrument" / "meta.json")
    if meta:
        ref, text = meta["reference"], meta["text_corpus"]
        lines += [
            "## The instrument",
            "",
            f"`{meta['id']}`, trained {meta['trained_at'][:10]}, seed {meta['seed']}.",
            "",
            f"- **Reference corpus:** {ref['display_name']} ({ref['licence']}), {ref['sample_size']:,} "
            f"reviews over {ref['products']:,} products, plus {ref['injected']:,} injected reviews "
            f"({ref['injection_rate']:.1%}) whose labels are known by construction.",
            f"- **Text branch:** {text['name']} ({text['licence']}), held-out ROC-AUC "
            f"{text['metrics']['roc_auc']:.4f} on human-versus-machine.",
            f"- **Features:** {len(meta['features'])} of {len(requirement_table())}. Skipped, because "
            f"the reference corpus "
            f"cannot support them: {', '.join(f'`{f}`' for f in meta['plan']['skipped']) or 'none'}.",
            "",
            "Full provenance: `reports/tables/instrument_card.md`.",
            "",
        ]
    else:
        lines += ["## The instrument", ""] + _missing("The instrument", "python -m src.cli instrument build")

    sentiment = _load(tables / "sentiment_comparison.json")
    lines += ["## Sentiment against the mandatory baselines", ""]
    if sentiment:
        lines += [
            "| System | Accuracy | Macro-F1 | F1 neutral |",
            "| --- | ---: | ---: | ---: |",
        ]
        for row in sentiment["rows"]:
            bold = "**" if row["system"].startswith("TrustLens") else ""
            lines.append(
                f"| {bold}{row['system']}{bold} | {row['accuracy']:.4f} | **{row['macro_f1']:.4f}** | "
                f"{row['f1_neutral']:.4f} |"
            )
        lines += ["", sentiment["verdict"], ""]
        lines += [f"- {n}" for n in sentiment["notes"]] + [""]
    else:
        lines += _missing("The sentiment comparison", "python -m src.cli instrument build")

    credibility = _load(tables / "credibility_metrics.json")
    lines += ["## Credibility model", ""]
    if credibility:
        branches = credibility["branches"]
        lines += [
            "| Model | ROC-AUC | PR-AUC | F1 | ECE |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for name, key in (("Tabular branch only", "tabular_only"), ("Text branch only", "text_only"),
                          ("Fused, uncalibrated", "fused_uncalibrated")):
            m = branches[key]
            lines.append(f"| {name} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['f1']:.4f} | {m['ece']:.4f} |")
        lines += [
            f"| **Fused + isotonic** | **{credibility['roc_auc']:.4f}** | **{credibility['pr_auc']:.4f}** | "
            f"**{credibility['f1']:.4f}** | **{credibility['ece']:.4f}** |",
            "",
            f"Positive (injected) rate on the test split: {branches['tabular_only']['positive_rate']:.2%}, so "
            f"PR-AUC is the number to read. Weights span "
            f"[{credibility['weight_range'][0]:.3f}, {credibility['weight_range'][1]:.3f}], mean "
            f"{credibility['weight_range'][2]:.3f}.",
            "",
            "Reliability diagram: `reports/figures/calibration.png`. Detail: "
            "`reports/tables/credibility_report.md`.",
            "",
        ]
    else:
        lines += _missing("The credibility model", "python -m src.cli instrument build")

    contamination = _load(tables / "contamination_results.json")
    lines += ["## Controlled contamination: the central experiment", ""]
    if contamination:
        metrics = contamination["metrics"]
        for polarity in ("positive", "negative"):
            rows = [r for r in contamination["summary"] if r["polarity"] == polarity]
            if not rows:
                continue
            label = "Positive injection (promotional inflation)" if polarity == "positive" else "Negative injection (review bombing)"
            lines += [
                f"**{label}**",
                "",
                "| True rate | Δ | S_naive | S_trust | E |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
            for r in sorted(rows, key=lambda r: r["true_rate"]):
                lines.append(
                    f"| {r['true_rate']:.0%} | **{r['delta_mean']:+.4f}** ± {r['delta_std']:.4f} | "
                    f"{r['naive_mean']:+.4f} | {r['trust_mean']:+.4f} | {r['exposure_mean']:.4f} |"
                )
            m = metrics[polarity]
            lines += [
                "",
                f"Monotonic: **{m['monotonic']}** · r = **{m['correlation']:+.4f}** · Δ at 0% injection "
                f"{m['delta_at_zero']:+.4f} (the hosts' own baseline) · recovery MAE {m['exposure_mae_centred']:.4f}",
                "",
            ]
        lines += [f"**{metrics['verdict']}**", "", "Figure: `reports/figures/contamination_curve.png`.", ""]
    else:
        lines += _missing("The contamination experiment", "python -m src.cli contamination")

    ablation = _load(tables / "ablation_results.json")
    lines += ["## Ablation", ""]
    if ablation:
        lines += [
            "| Configuration | Features | ROC-AUC | PR-AUC | F1 | ECE | Δ span | Recovery MAE |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in ablation:
            bold = "**" if r["configuration"] == "Full model" else ""
            lines.append(
                f"| {bold}{r['configuration']}{bold} | {int(r['n_features'])} | {r['roc_auc']:.4f} | "
                f"{r['pr_auc']:.4f} | {r['f1']:.4f} | {r['ece']:.4f} | {r['delta_span']:+.4f} | "
                f"{r['recovery_mae']:.4f} |"
            )
        lines += ["", "Detail: `reports/tables/ablation_results.md`. Figure: `reports/figures/ablation.png`.", ""]
    else:
        lines += _missing("The ablation study", "python -m src.cli ablation")

    audit = _load(tables / "cross_dataset_audit.json")
    lines += ["## Cross-dataset audit: the headline", ""]
    if audit:
        lines += [
            "Ranked on the common plan, the evidence every corpus supports. These Δ values are "
            "comparable; the own-capability column is not comparable across rows.",
            "",
            "| Corpus | n | Δ (common plan) | Δ (own capability) | Tier | Features |",
            "| --- | ---: | ---: | ---: | --- | ---: |",
        ]
        for r in audit["table"]:
            lines.append(
                f"| {r['dataset']} | {r['n']:,} | **{r['delta_common']:+.4f}** | {r['delta_own']:+.4f} | "
                f"{r['tier']} | {r['features_own']} |"
            )
        own = audit.get("own_capability") or {}
        if own.get("warnings"):
            lines += ["", "Comparability warnings on the own-capability column:", ""]
            lines += [f"- {w}" for w in own["warnings"]]
        lines += ["", "Detail: `reports/tables/cross_dataset_audit.md`. Figure: "
                  "`reports/figures/delta_by_dataset.png`.", ""]
    else:
        lines += _missing("The cross-dataset audit", "python -m src.cli cross-dataset")

    lines += [
        "## What these numbers are not",
        "",
        "- The credibility metrics measure recovery of **injected** manipulation. The positives are "
        "known because this project created them; the negatives are real reviews only *presumed* "
        "genuine. They are not a measurement of real fraud detection.",
        "- Δ on a sample is a claim about that sample. Every run records its dataset, slice, sample "
        "size and seed for that reason.",
        "- A corpus's E is measured by an instrument trained on one reference corpus, so "
        "domain shift raises it as surely as manipulation does. The cross-dataset ranking is "
        "a flag for investigation, not a measured fraud rate.",
        "- Δ is comparable only between runs from the same instrument under the same feature plan. "
        "The comparison view and the audit table refuse to rank runs that are not.",
        "- The system reports a statistical likelihood, never a finding of fraud, and reviewer "
        "identifiers are pseudonymised throughout.",
        "",
    ]
    return "\n".join(lines)


def _for_embedding(text: str) -> str:
    """Demote the standalone document to fit under the README's own heading.

    `RESULTS.md` is a document in its own right and opens with an H1. Spliced
    into the README it sits under a `## Results` heading, so its title is
    dropped and every heading moves down one level. Without that its sections
    would render as siblings of `Setup` and `Running it`.
    """
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[1:]
        while lines and not lines[0].strip():
            lines = lines[1:]
    return "\n".join("#" + ln if ln.startswith("##") else ln for ln in lines)


def run(cfg: Config) -> Path:
    """Write reports/RESULTS.md and splice the same block into the README."""
    text = build(cfg)
    cfg.paths.reports.mkdir(parents=True, exist_ok=True)
    path = cfg.paths.reports / "RESULTS.md"
    path.write_text(text, encoding="utf-8")

    readme = PROJECT_ROOT / "README.md"
    if readme.exists():
        content = readme.read_text(encoding="utf-8")
        if START in content and END in content:
            head, rest = content.split(START, 1)
            _, tail = rest.split(END, 1)
            readme.write_text(f"{head}{START}\n\n{_for_embedding(text)}\n{END}{tail}", encoding="utf-8")
            log.info("README results block updated")
        else:
            log.warning("README has no %s / %s markers; skipped splicing", START, END)
    return path

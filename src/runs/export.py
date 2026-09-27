"""Exporting a run (SPEC_v3 §3.2, §6.5): CSV or PDF, licence and citation attached.

Both formats open with the same provenance block: dataset, slice, licence and
where it was verified, citation, sample size, seed, instrument and feature plan.
A Δ without those is not a result that can be reproduced or attributed.
"""

from __future__ import annotations

import io
import textwrap

import numpy as np
import pandas as pd

from src.runs import analysis


#: Runs taken before plans recorded their total all had 37 features to draw on.
LEGACY_FEATURE_TOTAL = 37


def provenance(report: dict) -> list[tuple[str, str]]:
    run, ds, load, plan = report["run"], report["dataset"], report["load"], report["plan"]
    size = load["sample_size_requested"]
    return [
        ("Run", run["run_id"]),
        ("Dataset", f"{ds['display_name']} / {ds['slice_label']}"),
        ("Licence", f"{ds['licence']} (verified: {ds['licence_source']})"),
        ("Citation", ds["citation"]),
        ("Sample", f"{load['sample_size']:,} reviews ({'full slice' if size is None else f'requested {size:,}'}), "
                   f"seed {run['seed']}"),
        ("Instrument", report["instrument"]["id"]),
        ("Feature plan", f"{plan['id']}: {len(plan['active'])} of {plan.get('total', LEGACY_FEATURE_TOTAL)} "
                         f"features, tier {plan['tier']['level']}"),
    ]


def warnings(report: dict) -> list[str]:
    """Every caveat the dashboard shows beside the verdict.

    An export travels without the dashboard, so a warning that lived only on
    screen would be lost exactly when the result is passed on.
    """
    found = []
    for key in ("domain", "template"):
        text = (report.get(key) or {}).get("warning")
        if text:
            found.append(text)
    return found


def to_csv(report: dict, scored: pd.DataFrame) -> str:
    verdict = report["verdict"]
    lines = ["# TrustLens run export"]
    lines += [f"# {k}: {v}" for k, v in provenance(report)]
    lines += [
        f"# S_naive {verdict['naive']:+.4f}  S_trust {verdict['trust_weighted']:+.4f}  "
        f"Delta {verdict['manipulation_index']:+.4f}  E {verdict['manipulation_exposure']:.4f}",
        f"# {report['caption']}",
        "# Reviewer ids are pseudonymised.",
    ]
    lines += [f"# WARNING: {text}" for text in warnings(report)]
    table = pd.DataFrame(
        {
            "review_id": scored["review_id"],
            "product_id": scored["product_id"],
            "reviewer_ref": scored["reviewer_id"].map(lambda v: None if pd.isna(v) else analysis.pseudonymise(v)),
            "rating": scored["rating"],
            "s": scored["s"].round(4),
            "w": scored["w"].round(4),
            "p_manipulated": scored["p_manipulated"].round(4),
            "contribution_to_delta": analysis.contributions(scored).round(6),
            "band": scored["w"].map(analysis.weight_band),
            "sentence_reuse": (
                scored["sentence_reuse"].round(4)
                if "sentence_reuse" in scored
                else analysis.sentence_reuse(scored["body"]).round(4)
            ),
        }
    )
    buffer = io.StringIO()
    buffer.write("\n".join(lines) + "\n")
    table.to_csv(buffer, index=False)
    return buffer.getvalue()


def to_pdf(report: dict) -> bytes:
    """A two-page report: the verdict with its strip, then what drove it."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    from src.plotting import ALERT, INK, MUTED, SIGNAL, style

    verdict, plan, drivers = report["verdict"], report["plan"], report["drivers"]
    buffer = io.BytesIO()
    with style(), PdfPages(buffer) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))  # A4
        fig.text(0.07, 0.95, "TrustLens corpus audit", fontsize=18, weight="bold", color=INK)
        fig.text(0.07, 0.925, f"{report['dataset']['display_name']} / {report['dataset']['slice_label']}", fontsize=11, color=MUTED)

        y = 0.88
        rows = [
            ("S_naive", f"{verdict['naive']:+.4f}"),
            ("S_trust", f"{verdict['trust_weighted']:+.4f}"),
            ("Δ (manipulation index)", f"{verdict['manipulation_index']:+.4f}"
             + (f"   95% CI [{verdict['delta_ci'][0]:+.4f}, {verdict['delta_ci'][1]:+.4f}]" if verdict["delta_ci"] else "")),
            ("E (exposure)", f"{verdict['manipulation_exposure']:.4f}"),
            ("Reviews", f"{verdict['n']:,}"),
            ("Confidence tier", f"{plan['tier']['level']}: {plan['tier']['reason']}"),
        ]
        for label, value in rows:
            fig.text(0.07, y, label, fontsize=10, color=MUTED)
            fig.text(0.34, y, "\n".join(textwrap.wrap(value, 70)), fontsize=10, color=INK, family="monospace", va="top")
            y -= 0.03 if len(value) < 70 else 0.045

        for text in warnings(report):
            wrapped = textwrap.wrap(f"Warning: {text}", 100)
            fig.text(0.07, y, "\n".join(wrapped), fontsize=8, color=ALERT, va="top")
            y -= 0.014 * len(wrapped) + 0.012

        ax = fig.add_axes([0.07, y - 0.09, 0.86, 0.06])
        w = np.asarray(report["strip"], dtype="float64")
        ax.vlines(w, 0, 1, colors=np.where(w < 0.5, SIGNAL, INK), linewidth=0.3, alpha=0.5)
        ax.set_xlim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel("credibility weight w, one tick per review")
        ax.grid(False)

        y -= 0.15
        fig.text(0.07, y, "Evidence families", fontsize=11, weight="bold", color=INK)
        y -= 0.025
        for family, status in plan["families"].items():
            fig.text(0.07, y, f"{family:<12} {status['status']:<12} {len(status['active'])} active, "
                     f"{len(status['skipped'])} skipped", fontsize=9, family="monospace", color=INK)
            y -= 0.02

        y -= 0.02
        fig.text(0.07, y, "Provenance", fontsize=11, weight="bold", color=INK)
        y -= 0.025
        for label, value in provenance(report):
            wrapped = textwrap.wrap(str(value), 88) or [""]
            fig.text(0.07, y, label, fontsize=8, color=MUTED)
            fig.text(0.22, y, "\n".join(wrapped), fontsize=8, color=INK, va="top")
            y -= 0.016 * len(wrapped) + 0.006
        fig.text(0.07, 0.04, "\n".join(textwrap.wrap(report["caption"], 120)), fontsize=7, color=MUTED, va="bottom")
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.07, 0.95, "What drove the correction", fontsize=14, weight="bold", color=INK)
        fig.text(0.07, 0.93, "Each review's exact share of Δ; the shares sum to Δ.", fontsize=9, color=MUTED)
        y = 0.89
        fig.text(0.07, y, f"{'product':<16}{'reviews':>9}{'mean w':>9}{'share of Δ':>13}", fontsize=9, family="monospace", color=MUTED)
        for p in drivers["products"][:15]:
            y -= 0.02
            fig.text(0.07, y, f"{str(p['product_id'])[:15]:<16}{p['reviews']:>9,}{p['mean_w']:>9.3f}{p['contribution']:>+13.5f}",
                     fontsize=9, family="monospace", color=INK)
        y -= 0.05
        fig.text(0.07, y, f"{'review':<22}{'rating':>7}{'s':>8}{'w':>8}{'share of Δ':>13}", fontsize=9, family="monospace", color=MUTED)
        for r in drivers["reviews"][:15]:
            y -= 0.02
            fig.text(0.07, y, f"{str(r['review_id'])[:21]:<22}{r['rating']:>7.0f}{r['s']:>+8.3f}{r['w']:>8.3f}{r['contribution']:>+13.6f}",
                     fontsize=9, family="monospace", color=INK)
        pdf.savefig(fig)
        plt.close(fig)
    return buffer.getvalue()

"""What a finished run reports (SPEC_v3 §6.3), computed from its scored reviews.

Every function here reads a scored frame (one row per review with ``s`` and
``w``) and returns plain JSON-ready data. Views the corpus cannot support are
returned as ``{"available": False, "reason": ...}``, never as an empty payload,
so the interface can say *why* a panel is empty (SPEC_v3 §6.3, items 4-5).

Reviewer ids never leave this module unpseudonymised (guardrail §12.6).
"""

from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd

from src.aggregation.bootstrap import bootstrap_delta
from src.aggregation.scores import aggregate
from src.config import Config
from src.features.relational import sentence_reuse, sentence_table, split_sentences

LOW_WEIGHT = 0.5
MAX_STRIP_TICKS = 6000


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def pseudonymise(value: object) -> str:
    """Stable pseudonym for a reviewer id (guardrail §12.6)."""
    digest = hashlib.blake2b(str(value).encode("utf-8"), digest_size=4).hexdigest()
    return f"acct-{digest}"


def weight_band(w: float) -> str:
    if w >= 0.75:
        return "credible"
    if w >= 0.5:
        return "uncertain"
    if w >= 0.25:
        return "doubtful"
    return "low"


def num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def iso(value: Any) -> str | None:
    if value is None or value is pd.NaT or (isinstance(value, float) and np.isnan(value)):
        return None
    try:
        return pd.Timestamp(value).isoformat()
    except (TypeError, ValueError):
        return None


def unavailable(reason: str) -> dict:
    return {"available": False, "reason": reason}


# ---------------------------------------------------------------------------
# Domain shift: is the instrument out of its depth on this corpus?
# ---------------------------------------------------------------------------

#: Above this ratio the sentiment model is disagreeing with star ratings so
#: much more than on its own training corpus that features reading that
#: disagreement cannot be trusted here.
DOMAIN_RATIO = 1.5


def _rating_gap(frame: pd.DataFrame) -> float | None:
    """Median |normalised rating − predicted sentiment|, the same quantity
    ``ling_rating_text_mismatch`` feeds to the credibility model."""
    rows = frame.dropna(subset=["rating", "s"])
    if rows.empty:
        return None
    return float(((rows["rating"] - 3.0) / 2.0 - rows["s"]).abs().median())


# ---------------------------------------------------------------------------
# Template reuse
# ---------------------------------------------------------------------------
#
# The per-review measure is defined once, in src.features.relational, where it
# is also a model feature; this is the corpus-level reading of it.


#: Share of multi-sentence reviews made *entirely* of sentences found in other
#: reviews, above which the corpus is called template-assembled. Measured on
#: the shipped corpora: 0-5% for genuine text, 100% for the synthetic
#: storefronts, so the line sits well clear of both.
TEMPLATE_SHARE = 0.5
#: Fewer multi-sentence reviews than this is too little to judge a corpus by.
TEMPLATE_MIN_REVIEWS = 30


def template_reuse(scored: pd.DataFrame) -> dict:
    """Whether this corpus was written or assembled.

    The credibility weights rank reviews against each other. On a corpus in
    which every review is a recombination of the same few dozen sentences
    there is no independently written review to rank against, so the
    most-credible reviews are templated too and the ranking among them says
    nothing about authenticity. That is a property of the corpus, so it is
    reported for the corpus — beside the verdict, not hidden in a table.
    """
    if len(scored):
        per_review, counts = sentence_table(scored["body"])
    else:
        per_review, counts = pd.Series([], dtype=object), Counter()
    total = int(sum(len(s) for s in per_review))
    multi = per_review[per_review.apply(len) >= 2] if len(per_review) else per_review

    fully = None
    mean = None
    if len(multi):
        fully = float(multi.apply(lambda ss: all(counts[s] > 1 for s in ss)).mean())
        mean = float(multi.apply(lambda ss: sum(counts[s] > 1 for s in ss) / len(ss)).mean())

    warning = None
    if fully is not None and len(multi) >= TEMPLATE_MIN_REVIEWS and fully >= TEMPLATE_SHARE:
        warning = (
            f"{fully:.0%} of the multi-sentence reviews here are made entirely of sentences that also "
            f"appear in other reviews — {len(counts):,} distinct sentences across {len(scored):,} "
            "reviews. This corpus looks assembled from templates, not written. The credibility weights "
            "rank reviews against each other, and none here was independently written, so a high weight "
            "on this corpus does not mark a review as genuine. Read Δ as a statement about the "
            "template, not about honest and dishonest reviewers."
        )

    # Shown as first written, not as the lowercased key it was counted under.
    as_written: dict[str, str] = {}
    if counts:
        for body in scored["body"]:
            for written in split_sentences(body, original=True):
                as_written.setdefault(written.casefold(), written)
    top = [
        {"sentence": as_written.get(sentence, sentence), "reviews": int(n)}
        for sentence, n in counts.most_common(5)
        if n > 1
    ]
    return {
        "reviews_measured": int(len(multi)),
        "sentences": total,
        "distinct_sentences": int(len(counts)),
        "distinct_share": num(len(counts) / total) if total else None,
        "fully_reused_share": num(fully),
        "mean_reuse": num(mean),
        "top": top,
        "warning": warning,
    }


def with_reuse(report: dict, scored: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Attach template reuse to a stored run, including runs that predate it.

    Computed from the stored review text, so a run taken before this existed
    gains the column and the corpus finding without being re-scored.
    """
    if "sentence_reuse" not in scored.columns:
        scored = scored.assign(sentence_reuse=sentence_reuse(scored["body"]))
    if "template" not in report:
        report = {**report, "template": template_reuse(scored)}
    return report, scored


def _reference_gap(cfg: Config) -> float | None:
    """The same gap, measured on the corpus the instrument was trained on.

    Its own function so the comparison can be tested without the reference
    corpus on disk: that file is a build artefact, gitignored, and absent from
    a fresh checkout — which is exactly where CI runs.
    """
    from src import artifacts

    try:
        path = artifacts.reference_corpus(cfg)
        if not path.exists():
            return None
        ref = pd.read_parquet(path, columns=["rating", "s", "is_synthetic"])
        return _rating_gap(ref[~ref["is_synthetic"]])
    except (OSError, KeyError, ValueError):  # an older or partial instrument
        return None


def domain_shift(cfg: Config, scored: pd.DataFrame) -> dict:
    """How far this corpus sits from the one the models learned on.

    `ling_rating_text_mismatch` treats a gap between the stars and the text's
    sentiment as evidence of manipulation. That holds only while the sentiment
    model reads the text correctly. On a corpus whose vocabulary it never saw —
    clothing fit, sizing, fabric — it misreads ordinary reviews, and the
    credibility model consumes that error as if it were evidence. Measuring the
    gap against the reference corpus is what turns a silent failure into a
    stated one.
    """
    here = _rating_gap(scored)
    reference = _reference_gap(cfg)
    ratio = None if not here or not reference else here / reference
    warning = None
    if ratio is not None and ratio >= DOMAIN_RATIO:
        warning = (
            f"The sentiment model disagrees with the star ratings {ratio:.1f}x more often on this "
            "corpus than on the one it was trained on. It is reading unfamiliar language, and the "
            "features that treat such disagreement as suspicious will overstate it here. Read low "
            "weights on this corpus as a prompt to look, not as a finding."
        )
    return {
        "rating_gap": num(here),
        "reference_gap": num(reference),
        "ratio": num(ratio),
        "warning": warning,
    }


# ---------------------------------------------------------------------------
# Verdict (§6.3 item 1) and density strip (§6.1)
# ---------------------------------------------------------------------------


def verdict(cfg: Config, scored: pd.DataFrame) -> dict:
    s, w = scored["s"].to_numpy(), scored["w"].to_numpy()
    result = aggregate(
        s, w,
        min_reviews=cfg.aggregation.min_reviews_for_confidence,
        hard_filter_threshold=cfg.aggregation.hard_filter_threshold,
    )
    boot = bootstrap_delta(s, w, iterations=cfg.aggregation.bootstrap_iterations, seed=cfg.seed)
    headline = result.as_dict()
    headline.pop("ci_95")
    # Confidence from sample size alone; the capability tier is reported separately.
    headline["sample_confidence"] = headline.pop("confidence")
    return {
        **headline,
        "delta_ci": list(boot.delta_ci) if boot else None,
        "naive_ci": list(boot.naive_ci) if boot else None,
        "trust_ci": list(boot.trust_ci) if boot else None,
        "bootstrap_iterations": boot.iterations if boot else 0,
        "n": int(len(scored)),
        "mean_weight": num(w.mean()),
        "low_credibility_share": num((w < LOW_WEIGHT).mean()),
    }


def strip(w: np.ndarray) -> list[float]:
    """Every review's weight, for the density strip.

    Past the cap the strip is visually saturated anyway, so an even sample of
    the sorted weights keeps the payload bounded without changing its shape.
    """
    w = np.sort(np.asarray(w, dtype="float64"))
    if len(w) > MAX_STRIP_TICKS:
        w = w[np.linspace(0, len(w) - 1, MAX_STRIP_TICKS).astype(int)]
    return [round(float(v), 4) for v in w]


def histograms(scored: pd.DataFrame) -> dict:
    counts, edges = np.histogram(scored["w"], bins=40, range=(0.0, 1.0))
    ratings = scored["rating"].round().astype(int).value_counts()
    return {
        "weight": [
            {"bin_start": float(edges[i]), "bin_end": float(edges[i + 1]), "count": int(counts[i])}
            for i in range(len(counts))
        ],
        "rating": [{"rating": r, "count": int(ratings.get(r, 0))} for r in range(1, 6)],
    }


# ---------------------------------------------------------------------------
# What drove the correction (§1: "which reviews drove the correction")
# ---------------------------------------------------------------------------


def contributions(scored: pd.DataFrame) -> pd.Series:
    """Each review's exact share of Δ.

    Δ = Σ sᵢ/n − Σ wᵢsᵢ/Σw = Σ sᵢ (1/n − wᵢ/Σw), so these terms sum to Δ
    exactly. A positive term is a review that inflated the naive score relative
    to the credible reviews.
    """
    s, w = scored["s"].to_numpy(), scored["w"].to_numpy()
    total = w.sum()
    if total <= 0:
        return pd.Series(np.zeros(len(scored)), index=scored.index)
    return pd.Series(s * (1.0 / len(s) - w / total), index=scored.index)


def drivers(scored: pd.DataFrame, k: int = 15) -> dict:
    share = contributions(scored)
    delta = float(share.sum())
    # Reviews pulling Δ in its own direction, largest first.
    sign = 1.0 if delta >= 0 else -1.0
    top = share.mul(sign).nlargest(k)
    by_product = (
        scored.assign(_c=share)
        .groupby("product_id")
        .agg(contribution=("_c", "sum"), reviews=("review_id", "size"), mean_w=("w", "mean"), naive=("s", "mean"))
    )
    products = by_product.assign(_o=by_product["contribution"] * sign).nlargest(k, "_o")
    return {
        "delta": delta,
        "reviews": [
            {
                "review_id": scored.at[i, "review_id"],
                "product_id": scored.at[i, "product_id"],
                "contribution": float(share[i]),
                "w": num(scored.at[i, "w"]),
                "s": num(scored.at[i, "s"]),
                "rating": num(scored.at[i, "rating"]),
            }
            for i in top.index
        ],
        "products": [
            {
                "product_id": pid,
                "contribution": float(r["contribution"]),
                "reviews": int(r["reviews"]),
                "mean_w": num(r["mean_w"]),
                "naive": num(r["naive"]),
            }
            for pid, r in products.iterrows()
        ],
    }


# ---------------------------------------------------------------------------
# Timeline (§6.3 item 5): only when timestamps exist
# ---------------------------------------------------------------------------


def timeline(scored: pd.DataFrame, features: pd.DataFrame) -> dict:
    from src.features.temporal import detect_change_points

    if scored["timestamp"].isna().all():
        return unavailable(
            "This corpus has no review dates, so there is no timeline to draw and no burst to find."
        )
    work = scored.assign(_ws=scored["w"] * scored["s"])
    span_days = (work["timestamp"].max() - work["timestamp"].min()).days
    freq = "D" if span_days <= 180 else ("W" if span_days <= 1500 else "MS")
    if "tmp_in_burst" in features.columns:
        work["_burst"] = features["tmp_in_burst"].reindex(work["review_id"]).to_numpy()
    period = work["timestamp"].dt.tz_convert(None).dt.to_period(freq[0]).dt.start_time
    grouped = work.groupby(period)
    frame = pd.DataFrame(
        {
            "review_count": grouped.size(),
            "naive": grouped["s"].mean(),
            "trust": grouped["_ws"].sum() / grouped["w"].sum().replace(0.0, np.nan),
            "mean_w": grouped["w"].mean(),
            "low_share": grouped["w"].apply(lambda v: float((v < LOW_WEIGHT).mean())),
        }
    )
    burst_note = None
    if "_burst" in work.columns:
        frame["burst_share"] = grouped["_burst"].mean()
        floor = max(0.2, 3 * float(frame["burst_share"].median()))
        frame["in_burst"] = frame["burst_share"] >= floor
    else:
        frame["in_burst"] = False
        burst_note = "Burst detection needs product ids and timestamps; this plan cannot compute it."

    windows, current = [], None
    for when, row in frame.iterrows():
        if row["in_burst"] and current is None:
            current = {"start": iso(when), "end": iso(when), "reviews": int(row["review_count"])}
        elif row["in_burst"]:
            current["end"] = iso(when)
            current["reviews"] += int(row["review_count"])
        elif current is not None:
            windows.append(current)
            current = None
    if current is not None:
        windows.append(current)

    return {
        "available": True,
        "resolution": {"D": "day", "W": "week", "MS": "month"}[freq],
        "points": [
            {
                "date": iso(when),
                "review_count": int(r["review_count"]),
                "naive": num(r["naive"]),
                "trust": num(r["trust"]),
                "mean_w": num(r["mean_w"]),
                "low_share": num(r["low_share"]),
                "in_burst": bool(r["in_burst"]),
            }
            for when, r in frame.iterrows()
        ],
        "burst_windows": windows,
        "change_points": [iso(p) for p in detect_change_points(frame["trust"], min_points=8)],
        "note": burst_note,
    }


# ---------------------------------------------------------------------------
# Network (§6.3 item 4): only when reviewer ids exist
# ---------------------------------------------------------------------------


def coreview_groups(scored: pd.DataFrame, min_shared: int, min_jaccard: float) -> dict[str, int]:
    """Account groups for the graph view.

    The **edge** rule is the feature's: at least ``min_shared`` products in
    common *and* substantially overlapping portfolios, so the graph highlights
    the connections the credibility model acted on rather than a looser set it
    never saw.

    The **grouping** differs deliberately. ``rel_coreview_group_size`` uses
    Louvain communities, because a feature needs a bounded number that does not
    explode when chance overlaps chain accounts together. A reader looking at
    the graph wants the whole connected set, so this takes connected components
    over the same edges.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    degree = scored.groupby("reviewer_id")["product_id"].nunique()
    work = scored[scored["reviewer_id"].isin(degree[degree >= 2].index)]
    reviewers, products = pd.Index(work["reviewer_id"].unique()), pd.Index(work["product_id"].unique())
    if len(reviewers) < 2:
        return {}
    incidence = sp.coo_matrix(
        (np.ones(len(work)), (reviewers.get_indexer(work["reviewer_id"]), products.get_indexer(work["product_id"]))),
        shape=(len(reviewers), len(products)),
    ).tocsr()
    incidence.data[:] = 1.0
    deg = np.asarray(incidence.sum(axis=1)).ravel()
    shared = (incidence @ incidence.T).tocoo()
    union = deg[shared.row] + deg[shared.col] - shared.data
    jaccard = np.divide(shared.data, union, out=np.zeros_like(shared.data, dtype="float64"), where=union > 0)
    edge = (shared.row != shared.col) & (shared.data >= min_shared) & (jaccard >= min_jaccard)
    if not edge.any():
        return {}
    adjacency = sp.coo_matrix(
        (np.ones(int(edge.sum())), (shared.row[edge], shared.col[edge])), shape=(len(reviewers),) * 2
    )
    _, labels = connected_components(adjacency, directed=False)
    sizes = np.bincount(labels)
    return {reviewers[i]: int(labels[i]) for i in range(len(reviewers)) if sizes[labels[i]] > 1}


def network(cfg: Config, scored: pd.DataFrame) -> dict:
    if scored["reviewer_id"].isna().all():
        return unavailable(
            "This corpus has no usable reviewer id, so there is no reviewer-product graph: "
            "coordinated accounts cannot be seen, and the relational family could not use them either."
        )
    max_nodes = cfg.api.network_max_nodes
    groups = coreview_groups(scored, cfg.relational.coreview_min_shared, cfg.relational.coreview_min_jaccard)
    repeat = scored.groupby("reviewer_id").agg(reviews=("review_id", "size"), mean_w=("w", "mean"))
    repeat = repeat[repeat["reviews"] >= 2]
    if repeat.empty:
        return unavailable("No reviewer in this sample posted more than once, so there are no connections to draw.")

    # Grouped accounts first, least credible groups first; then the least
    # credible repeat reviewers until the node budget is spent.
    order = repeat.assign(group=pd.Series(groups)).sort_values(["group", "mean_w"], na_position="last")
    if groups:
        group_w = order.dropna(subset=["group"]).groupby("group")["mean_w"].mean().sort_values()
        grouped = [r for g in group_w.index for r in order.index[order["group"] == g]]
        ungrouped = order[order["group"].isna()].sort_values("mean_w").index.tolist()
        chosen = grouped + ungrouped
    else:
        chosen = order.sort_values("mean_w").index.tolist()
    reviewers = chosen[: max(max_nodes * 2 // 3, 10)]
    edges_frame = scored[scored["reviewer_id"].isin(reviewers)]
    reach = edges_frame.groupby("product_id")["reviewer_id"].nunique()
    products = reach.nlargest(max(max_nodes - len(reviewers), 10)).index
    edges_frame = edges_frame[edges_frame["product_id"].isin(products)]

    r_stats = edges_frame.groupby("reviewer_id").agg(reviews=("review_id", "size"), mean_w=("w", "mean"), degree=("product_id", "nunique"))
    p_stats = edges_frame.groupby("product_id").agg(reviews=("review_id", "size"), mean_w=("w", "mean"), degree=("reviewer_id", "nunique"))
    group_sizes = pd.Series(groups).value_counts() if groups else pd.Series(dtype=int)
    return {
        "available": True,
        "nodes": [
            {"id": f"p:{pid}", "kind": "product", "label": str(pid), "reviews": int(r["reviews"]),
             "degree": int(r["degree"]), "mean_weight": num(r["mean_w"]), "cluster": -1}
            for pid, r in p_stats.iterrows()
        ] + [
            {"id": f"r:{rid}", "kind": "reviewer", "label": pseudonymise(rid), "reviews": int(r["reviews"]),
             "degree": int(r["degree"]), "mean_weight": num(r["mean_w"]), "cluster": int(groups.get(rid, -1))}
            for rid, r in r_stats.iterrows()
        ],
        "edges": [
            {"source": f"r:{r.reviewer_id}", "target": f"p:{r.product_id}", "weight": num(r.w), "rating": num(r.rating)}
            for r in edges_frame.itertuples()
        ],
        "clusters": [
            {"cluster_id": int(c), "size": int(n)} for c, n in group_sizes.items()
        ],
        "truncated": len(repeat) > len(reviewers),
        "shown_reviewers": len(r_stats),
        "repeat_reviewers": int(len(repeat)),
    }


# ---------------------------------------------------------------------------
# Review table (§6.3 item 3)
# ---------------------------------------------------------------------------

SORTABLE = ("w", "s", "rating", "timestamp", "helpful_votes", "contribution", "sentence_reuse")


def review_page(
    scored: pd.DataFrame, *, page: int, size: int, sort: str, descending: bool, max_weight: float | None,
) -> dict:
    rows = scored.assign(contribution=contributions(scored))
    if max_weight is not None:
        rows = rows[rows["w"] <= max_weight]
    if sort not in SORTABLE or rows[sort].isna().all():
        sort = "w"
    rows = rows.sort_values(sort, ascending=not descending, na_position="last")
    total = len(rows)
    part = rows.iloc[(page - 1) * size : page * size]
    return {
        "total": int(total),
        "page": page,
        "page_size": size,
        "pages": max(1, -(-total // size)),
        "sort": sort,
        "items": [
            {
                "review_id": r["review_id"],
                "product_id": r["product_id"],
                "reviewer_ref": None if pd.isna(r["reviewer_id"]) else pseudonymise(r["reviewer_id"]),
                "rating": num(r["rating"]),
                "title": None if pd.isna(r["title"]) else str(r["title"]),
                "body": str(r["body"]),
                "timestamp": iso(r["timestamp"]),
                "verified_purchase": None if pd.isna(r["verified_purchase"]) else bool(r["verified_purchase"]),
                "helpful_votes": None if pd.isna(r["helpful_votes"]) else int(r["helpful_votes"]),
                "s": num(r["s"]),
                "w": num(r["w"]),
                "p_manipulated": num(r["p_manipulated"]),
                "contribution": num(r["contribution"]),
                "sentence_reuse": num(r["sentence_reuse"]) if "sentence_reuse" in r else None,
                "band": weight_band(float(r["w"])),
            }
            for _, r in part.iterrows()
        ],
    }

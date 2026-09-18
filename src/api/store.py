"""In-memory analysis store behind the API.

The scored corpus is loaded once at startup and indexed by product. Everything
the dashboard asks for is then a slice plus a small computation, which keeps
request latency in the millisecond range without a background worker.

Per-product reports are additionally cached in SQLite (BUILD_SPEC §7.7), because
the bootstrap is a thousand resamples and should not run on every page load.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.aggregation.bootstrap import bootstrap_delta
from src.aggregation.scores import aggregate
from src.api import db
from src.config import Config, get_feature_families
from src.logging_conf import get_logger

log = get_logger(__name__)

LOW_WEIGHT = 0.5
MAX_STRIP_TICKS = 6000


class AnalysisStore:
    """Loaded once, read many. Thread-safe for the reload path."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.slug = get_feature_families().slug()
        self.engine = db.make_engine(cfg)
        self._lock = threading.RLock()
        self.scored: pd.DataFrame | None = None
        self.summary: pd.DataFrame | None = None
        self.loaded_at: datetime | None = None
        self.load_error: str | None = None
        #: reviewer_id -> co-review group id, corpus-wide (-1 = ungrouped)
        self.reviewer_groups: dict[str, int] = {}

    # -- lifecycle ---------------------------------------------------------

    def load(self) -> None:
        from src.pipeline import load_scored, product_summary

        with self._lock:
            try:
                scored = load_scored(self.cfg, self.slug)
            except FileNotFoundError as exc:
                # Whatever is missing, `pipeline` is the command that produces
                # it. Saying so beats making the reader work backwards from a
                # path that does not exist.
                self.load_error = (
                    f"{exc} If you have not built the corpus yet, "
                    "`python -m src.cli pipeline` runs every stage in order."
                )
                log.warning("analysis store empty: %s", self.load_error)
                return

            scored = scored.sort_values("timestamp").reset_index(drop=True)
            self.scored = scored
            self.summary = product_summary(self.cfg, scored)
            # Co-review groups are a property of the corpus, not of whichever
            # product happens to be on screen, so they are computed once here.
            self.reviewer_groups = _cluster_reviewers(
                scored,
                self.cfg.relational.coreview_min_shared,
                self.cfg.relational.coreview_min_jaccard,
            )
            self.loaded_at = datetime.now(timezone.utc)
            self.load_error = None
            log.info(
                "analysis store: %d reviews, %d products, %d reviewers",
                len(scored),
                scored["product_id"].nunique(),
                scored["reviewer_id"].nunique(),
            )

    def reload(self) -> None:
        db.clear_report_cache(self.engine)
        self.load()

    @property
    def ready(self) -> bool:
        return self.scored is not None and len(self.scored) > 0

    def _require(self) -> pd.DataFrame:
        if not self.ready:
            raise RuntimeError(
                self.load_error
                or "No scored corpus loaded. Run `python -m src.cli pipeline` and restart the API."
            )
        return self.scored  # type: ignore[return-value]

    def rows_for(self, product_id: str) -> pd.DataFrame:
        scored = self._require()
        rows = scored[scored["product_id"] == product_id]
        if rows.empty:
            raise KeyError(product_id)
        return rows

    # -- products ----------------------------------------------------------

    def products(
        self,
        page: int = 1,
        size: int = 50,
        search: str | None = None,
        sort: str = "review_count",
        descending: bool = True,
        category: str | None = None,
    ) -> dict:
        self._require()
        table = self.summary.copy()  # type: ignore[union-attr]

        if search:
            needle = search.strip().lower()
            table = table[table["product_id"].str.lower().str.contains(needle, na=False)]
        if category:
            table = table[table["category"] == category]

        if sort not in table.columns:
            sort = "review_count"
        table = table.sort_values(sort, ascending=not descending, na_position="last")

        total = len(table)
        start = (page - 1) * size
        page_rows = table.iloc[start : start + size]

        return {
            "total": int(total),
            "page": page,
            "page_size": size,
            "pages": max(1, (total + size - 1) // size),
            "items": [
                {
                    "product_id": r["product_id"],
                    "category": None if pd.isna(r["category"]) else str(r["category"]),
                    "review_count": int(r["review_count"]),
                    "reviewer_count": int(r["reviewer_count"]),
                    "mean_rating": _f(r["mean_rating"]),
                    "naive": _f(r["naive"]),
                    "trust_weighted": _f(r["trust_weighted"]),
                    "manipulation_index": _f(r["manipulation_index"]),
                    "manipulation_exposure": _f(r["manipulation_exposure"]),
                    "low_credibility_share": _f(r["low_credibility_share"]),
                    "first_review": _iso(r["first_review"]),
                    "last_review": _iso(r["last_review"]),
                }
                for _, r in page_rows.iterrows()
            ],
        }

    def categories(self) -> list[str]:
        self._require()
        return sorted(self.summary["category"].dropna().unique().tolist())  # type: ignore[union-attr]

    # -- report ------------------------------------------------------------

    def report(self, product_id: str, *, refresh: bool = False) -> dict:
        if not refresh:
            cached = db.get_cached_report(self.engine, product_id)
            if cached:
                return cached

        rows = self.rows_for(product_id)
        s = rows["s"].to_numpy()
        w = rows["w"].to_numpy()

        result = aggregate(
            s,
            w,
            min_reviews=self.cfg.aggregation.min_reviews_for_confidence,
            hard_filter_threshold=self.cfg.aggregation.hard_filter_threshold,
        )
        boot = bootstrap_delta(
            s, w, iterations=self.cfg.aggregation.bootstrap_iterations, seed=self.cfg.seed
        )
        if boot:
            result.ci_95 = boot.delta_ci

        payload = {
            "product_id": product_id,
            "category": _first_str(rows["product_category"]),
            "review_count": int(len(rows)),
            "reviewer_count": int(rows["reviewer_id"].nunique()),
            "mean_rating": _f(rows["rating"].mean()),
            "rating_histogram": _rating_histogram(rows),
            "sentiment": {
                "naive": _f(result.naive),
                "trust_weighted": _f(result.trust_weighted),
                "manipulation_index": _f(result.manipulation_index),
                "manipulation_exposure": _f(result.manipulation_exposure),
                "hard_filtered": _f(result.hard_filtered),
                "ci_95": list(result.ci_95) if result.ci_95 else [0.0, 0.0],
                "confidence": result.confidence,
                "note": result.note,
            },
            "weights": _strip_ticks(w),
            "weight_histogram": _weight_histogram(w),
            "weight_stats": {k: _f(v) for k, v in result.weight_stats.items()},
            "flagged_clusters": self._flagged_clusters(rows),
            "temporal_anomalies": self._anomalies(rows),
            "bootstrap": boot.as_dict() if boot else None,
            "date_range": {
                "start": _iso(rows["timestamp"].min()),
                "end": _iso(rows["timestamp"].max()),
            },
            "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        db.put_cached_report(self.engine, product_id, payload, len(rows))
        return payload

    def _flagged_clusters(self, rows: pd.DataFrame, min_size: int = 3) -> list[dict]:
        """Groups of low-credibility reviews that share text or an arrival window."""
        low = rows[rows["w"] < LOW_WEIGHT]
        if len(low) < min_size:
            return []

        clusters: list[dict] = []

        # Near-duplicate text, approximated by a normalised prefix. The exact
        # clustering lives in the relational features; this is a presentational
        # grouping that a reader can verify by eye.
        key = low["body"].astype("string").str.lower().str.replace(r"[^a-z ]", "", regex=True).str[:60]
        for cluster_id, (prefix, group) in enumerate(low.groupby(key)):
            if len(group) < min_size:
                continue
            clusters.append(
                {
                    "cluster_id": cluster_id,
                    "size": int(len(group)),
                    "mean_weight": _f(group["w"].mean()),
                    "reason": "near-duplicate text",
                    "sample": str(group["body"].iloc[0])[:200],
                    "review_ids": group["review_id"].head(50).tolist(),
                }
            )

        # Arrival bursts among distrusted reviews.
        by_day = low.assign(day=low["timestamp"].dt.floor("D")).groupby("day")
        for day, group in by_day:
            if len(group) < max(min_size, 5):
                continue
            clusters.append(
                {
                    "cluster_id": 1000 + len(clusters),
                    "size": int(len(group)),
                    "mean_weight": _f(group["w"].mean()),
                    "reason": f"{len(group)} low-credibility reviews arrived on {day:%Y-%m-%d}",
                    "sample": str(group["body"].iloc[0])[:200],
                    "review_ids": group["review_id"].head(50).tolist(),
                }
            )

        clusters.sort(key=lambda c: c["size"], reverse=True)
        return clusters[:12]

    def _anomalies(self, rows: pd.DataFrame, limit: int = 40) -> list[dict]:
        from src.features.temporal import daily_series

        series = daily_series(rows, sentiment=rows.set_index("review_id")["s"])
        bursts = series[series["in_burst"]].sort_values("arrival_zscore", ascending=False)
        return [
            {
                "window_start": _iso(day),
                "z_score": _f(r["arrival_zscore"]),
                "review_count": int(r["review_count"]),
                "mean_rating": _f(r["mean_rating"]),
            }
            for day, r in bursts.head(limit).iterrows()
        ]

    # -- reviews -----------------------------------------------------------

    def reviews(
        self,
        product_id: str,
        page: int = 1,
        size: int = 50,
        sort: str = "timestamp",
        descending: bool = True,
        max_weight: float | None = None,
    ) -> dict:
        rows = self.rows_for(product_id)
        if max_weight is not None:
            rows = rows[rows["w"] <= max_weight]
        if sort not in rows.columns:
            sort = "timestamp"
        rows = rows.sort_values(sort, ascending=not descending)

        total = len(rows)
        start = (page - 1) * size
        page_rows = rows.iloc[start : start + size]

        return {
            "total": int(total),
            "page": page,
            "page_size": size,
            "pages": max(1, (total + size - 1) // size),
            "items": [
                {
                    "review_id": r["review_id"],
                    # Pseudonymised: no real reviewer identifier leaves the API (§12.6).
                    "reviewer_ref": pseudonymise(r["reviewer_id"]),
                    "rating": _f(r["rating"]),
                    "title": None if pd.isna(r["title"]) else str(r["title"]),
                    "body": str(r["body"]),
                    "timestamp": _iso(r["timestamp"]),
                    "verified_purchase": None if pd.isna(r["verified_purchase"]) else bool(r["verified_purchase"]),
                    "helpful_votes": int(r["helpful_votes"]),
                    "s": _f(r["s"]),
                    "w": _f(r["w"]),
                    "p_manipulated": _f(r["p_manipulated"]),
                    "band": weight_band(float(r["w"])),
                }
                for _, r in page_rows.iterrows()
            ],
        }

    def explanation(self, review_id: str) -> dict:
        from src.explain.shap_service import explain_review

        return explain_review(self.cfg, review_id)

    # -- network -----------------------------------------------------------

    def network(self, product_id: str, max_nodes: int | None = None) -> dict:
        """Reviewer ↔ product bipartite neighbourhood around one product."""
        scored = self._require()
        rows = self.rows_for(product_id)
        max_nodes = max_nodes or self.cfg.api.network_max_nodes

        # Prioritise the reviewers a reader most needs to see: lowest credibility first.
        order = rows.groupby("reviewer_id")["w"].mean().sort_values()
        reviewers = order.index.to_list()[: max(max_nodes // 2, 10)]

        # Pull in the rest of any co-review group these reviewers belong to, even
        # where those members never touched this product. A ring that hit four
        # listings may have only two members here; showing those two in
        # isolation hides the very thing the view exists to show. Groups are
        # corpus-wide and precomputed, so this costs a lookup.
        seed_groups = {
            self.reviewer_groups.get(r, -1)
            for r in reviewers
            if self.reviewer_groups.get(r, -1) >= 0
        }
        if seed_groups:
            reviewers = list(
                dict.fromkeys(
                    reviewers
                    + [r for r, g in self.reviewer_groups.items() if g in seed_groups]
                )
            )[: max_nodes]

        full_history = scored[scored["reviewer_id"].isin(reviewers)]
        clusters = {r: self.reviewer_groups.get(r, -1) for r in reviewers}

        # Trim for legibility. Rank products by how many of these reviewers touch
        # them — co-review relevance — rather than raw review volume, and always
        # keep the products that hold a detected group together.
        reviewer_reach = full_history.groupby("product_id")["reviewer_id"].nunique()
        keep_products = set(reviewer_reach.nlargest(max(max_nodes // 3, 12)).index) | {product_id}
        grouped = [r for r, c in clusters.items() if c >= 0]
        if grouped:
            keep_products |= set(
                full_history[full_history["reviewer_id"].isin(grouped)]["product_id"]
                .value_counts()
                .nlargest(max(max_nodes // 4, 8))
                .index
            )
        neighbourhood = full_history[full_history["product_id"].isin(keep_products)]

        reviewer_stats = neighbourhood.groupby("reviewer_id").agg(
            reviews=("review_id", "size"),
            mean_w=("w", "mean"),
            products=("product_id", "nunique"),
        )
        product_stats = neighbourhood.groupby("product_id").agg(
            reviews=("review_id", "size"),
            mean_w=("w", "mean"),
            reviewers=("reviewer_id", "nunique"),
        )

        nodes = [
            {
                "id": f"p:{pid}",
                "kind": "product",
                "label": str(pid),
                "focus": pid == product_id,
                "reviews": int(r["reviews"]),
                "degree": int(r["reviewers"]),
                "mean_weight": _f(r["mean_w"]),
                "cluster": -1,
            }
            for pid, r in product_stats.iterrows()
        ] + [
            {
                "id": f"r:{rid}",
                "kind": "reviewer",
                "label": pseudonymise(rid),
                "focus": False,
                "reviews": int(r["reviews"]),
                "degree": int(r["products"]),
                "mean_weight": _f(r["mean_w"]),
                "cluster": int(clusters.get(rid, -1)),
            }
            for rid, r in reviewer_stats.iterrows()
        ]

        edges = [
            {
                "source": f"r:{r['reviewer_id']}",
                "target": f"p:{r['product_id']}",
                "weight": _f(r["w"]),
                "rating": _f(r["rating"]),
            }
            for _, r in neighbourhood.iterrows()
        ]

        cluster_sizes: dict[int, int] = {}
        for cluster_id in clusters.values():
            cluster_sizes[cluster_id] = cluster_sizes.get(cluster_id, 0) + 1

        return {
            "product_id": product_id,
            "nodes": nodes,
            "edges": edges,
            "truncated": len(product_stats) + len(reviewer_stats) >= max_nodes,
            "clusters": [
                {"cluster_id": cid, "size": size}
                for cid, size in sorted(cluster_sizes.items(), key=lambda kv: -kv[1])
                if cid >= 0
            ],
        }

    # -- timeline ----------------------------------------------------------

    def timeline(self, product_id: str) -> dict:
        from src.features.temporal import daily_series, detect_change_points

        rows = self.rows_for(product_id)
        series = daily_series(rows, sentiment=rows.set_index("review_id")["s"])
        weights = rows.assign(day=rows["timestamp"].dt.floor("D")).groupby("day")["w"].mean()
        series["mean_weight"] = weights.reindex(series.index)

        change_points = detect_change_points(series.get("mean_sentiment", pd.Series(dtype=float)))

        return {
            "product_id": product_id,
            "points": [
                {
                    "date": _iso(day),
                    "review_count": int(r["review_count"]),
                    "mean_rating": _f(r["mean_rating"]),
                    "mean_sentiment": _f(r.get("mean_sentiment")),
                    "mean_weight": _f(r.get("mean_weight")),
                    "arrival_zscore": _f(r["arrival_zscore"]),
                    "in_burst": bool(r["in_burst"]),
                }
                for day, r in series.iterrows()
            ],
            "burst_windows": [
                {"start": _iso(day), "z_score": _f(r["arrival_zscore"]), "review_count": int(r["review_count"])}
                for day, r in series[series["in_burst"]].iterrows()
            ],
            "change_points": [_iso(p) for p in change_points],
        }

    # -- corpus-level ------------------------------------------------------

    def overview(self) -> dict:
        scored = self._require()
        return {
            "reviews": int(len(scored)),
            "products": int(scored["product_id"].nunique()),
            "reviewers": int(scored["reviewer_id"].nunique()),
            "mean_weight": _f(scored["w"].mean()),
            "low_credibility_share": _f(float((scored["w"] < LOW_WEIGHT).mean())),
            "mean_naive": _f(scored["s"].mean()),
            "date_range": {
                "start": _iso(scored["timestamp"].min()),
                "end": _iso(scored["timestamp"].max()),
            },
            "loaded_at": _iso(self.loaded_at),
            "configuration": self.slug,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def pseudonymise(value: object) -> str:
    """Stable pseudonym for a reviewer id — guardrail §12.6."""
    import hashlib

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


def _f(value: Any) -> float | None:
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(out) else out


def _iso(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NaT:
        return None
    try:
        return pd.Timestamp(value).isoformat()
    except (TypeError, ValueError):
        return None


def _first_str(series: pd.Series) -> str | None:
    values = series.dropna()
    return str(values.iloc[0]) if len(values) else None


def _rating_histogram(rows: pd.DataFrame) -> list[dict]:
    counts = rows["rating"].round().astype(int).value_counts()
    return [{"rating": r, "count": int(counts.get(r, 0))} for r in range(1, 6)]


def _weight_histogram(w: np.ndarray, bins: int = 40) -> list[dict]:
    counts, edges = np.histogram(w, bins=bins, range=(0.0, 1.0))
    return [
        {"bin_start": float(edges[i]), "bin_end": float(edges[i + 1]), "count": int(counts[i])}
        for i in range(bins)
    ]


def _strip_ticks(w: np.ndarray) -> list[float]:
    """Every review's weight, for the density strip.

    Above the cap the strip is visually saturated anyway, so a deterministic
    even sample keeps the payload bounded without changing what it shows.
    """
    if len(w) <= MAX_STRIP_TICKS:
        return [round(float(v), 4) for v in w]
    idx = np.linspace(0, len(w) - 1, MAX_STRIP_TICKS).astype(int)
    return [round(float(v), 4) for v in np.sort(w)[idx]]


def _cluster_reviewers(
    neighbourhood: pd.DataFrame, min_shared: int, min_jaccard: float
) -> dict[str, int]:
    """Account groups for the network view.

    Uses the same edge rule as ``rel_coreview_group_size`` — at least
    ``min_shared`` products in common *and* substantially overlapping
    portfolios — so the groups highlighted in the graph are the groups the
    credibility model actually acted on. A looser rule here would show the
    reader rings the model never saw.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    # Only reviewers with at least two products can reach a shared-product
    # threshold of three, and a single-product account has a meaningless Jaccard
    # — it matches every other account on that one item. Filtering first is what
    # keeps the projection sparse when this runs over the whole corpus: without
    # it, every pair sharing one popular listing becomes a non-zero.
    degree_by_reviewer = neighbourhood.groupby("reviewer_id")["product_id"].nunique()
    candidates = degree_by_reviewer[degree_by_reviewer >= 2].index
    neighbourhood = neighbourhood[neighbourhood["reviewer_id"].isin(candidates)]

    reviewers = pd.Index(neighbourhood["reviewer_id"].unique())
    products = pd.Index(neighbourhood["product_id"].unique())
    if len(reviewers) < 2:
        return {}

    r = reviewers.get_indexer(neighbourhood["reviewer_id"])
    p = products.get_indexer(neighbourhood["product_id"])
    incidence = sp.coo_matrix(
        (np.ones(len(neighbourhood)), (r, p)), shape=(len(reviewers), len(products))
    ).tocsr()
    incidence.data[:] = 1.0
    incidence.sum_duplicates()
    incidence.data[:] = 1.0

    degree = np.asarray(incidence.sum(axis=1)).ravel()
    shared = (incidence @ incidence.T).tocoo()
    off_diagonal = shared.row != shared.col
    union = degree[shared.row] + degree[shared.col] - shared.data
    jaccard = np.divide(
        shared.data, union, out=np.zeros_like(shared.data, dtype="float64"), where=union > 0
    )

    mask = off_diagonal & (shared.data >= min_shared) & (jaccard >= min_jaccard)
    if not mask.any():
        return {}

    adjacency = sp.coo_matrix(
        (np.ones(int(mask.sum())), (shared.row[mask], shared.col[mask])),
        shape=(len(reviewers), len(reviewers)),
    ).tocsr()
    n_components, labels = connected_components(adjacency, directed=False)
    sizes = np.bincount(labels)

    # Only groups of two or more are meaningful; singletons get -1.
    return {
        reviewers[i]: int(labels[i]) if sizes[labels[i]] > 1 else -1 for i in range(len(reviewers))
    }

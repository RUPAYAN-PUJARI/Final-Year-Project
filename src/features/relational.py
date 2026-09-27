"""Relational / graph features (BUILD_SPEC §7.2.4).

The strongest family, and the hardest for an adversary to defeat: better prose
is cheap, but faking co-review structure means coordinating many accounts across
many products, which costs real money. Rayana & Akoglu (KDD 2015) is the
reference.

Performance is the whole game here. The naive versions of these features are
O(n²) and will not finish:

* **Similarity** — never materialise the n×n matrix. A FAISS ``IndexFlatIP``
  over L2-normalised vectors with ``search(k=50)`` gives exact top-k neighbours
  in one BLAS-backed pass; above ``ivf_threshold`` rows it switches to an IVF
  index and says so in the log. Without FAISS, sklearn's cosine
  ``NearestNeighbors`` takes over.
* **Graph projection** — the reviewer-projected graph is *not* built globally.
  Only reviewers whose product-degree could possibly reach
  ``coreview_min_shared`` can participate in a co-review group, so the
  projection is restricted to them before any multiplication happens. On a
  corpus where a handful of products carry most reviews, that is the difference
  between a few million edges and a few hundred million.
* **Caps** — ``relational.max_graph_nodes`` bounds the projection. When it
  binds, the degree threshold is raised and the event is logged, never silently
  swallowed.
"""

from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from src.compat import HAS_FAISS
from src.features.base import EmbeddingAwareExtractor, FeatureInputMissing
from src.logging_conf import get_logger, timed

log = get_logger(__name__)

FEATURES = [
    "rel_max_cosine",
    "rel_dup_cluster_size",
    "rel_sentence_reuse",
    "rel_sentence_spread",
    "rel_coreview_group_size",
    "rel_reviewer_jaccard_max",
    "rel_reviewer_degree",
    "rel_product_degree",
    "rel_clustering_coef",
]

IVF_THRESHOLD = 200_000


# ---------------------------------------------------------------------------
# Nearest neighbours
# ---------------------------------------------------------------------------


def top_k_neighbours(matrix: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact-ish top-k cosine neighbours. Returns (similarities, indices).

    Vectors must already be L2-normalised, so inner product *is* cosine.
    Column 0 of the result is the row itself and is dropped by the caller.
    """
    n = matrix.shape[0]
    k = min(k + 1, n)
    matrix = np.ascontiguousarray(matrix.astype("float32"))

    if HAS_FAISS:
        import faiss

        dim = matrix.shape[1]
        if n > IVF_THRESHOLD:
            nlist = int(np.sqrt(n))
            quantiser = faiss.IndexFlatIP(dim)
            index = faiss.IndexIVFFlat(quantiser, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(matrix)
            index.nprobe = max(8, nlist // 20)
            log.info("relational: %d rows > %d, using IVF index (nlist=%d)", n, IVF_THRESHOLD, nlist)
        else:
            index = faiss.IndexFlatIP(dim)
        index.add(matrix)
        return index.search(matrix, k)

    log.warning("relational: faiss unavailable, falling back to sklearn NearestNeighbors")
    from sklearn.neighbors import NearestNeighbors

    nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(matrix)
    distances, indices = nn.kneighbors(matrix)
    return (1.0 - distances).astype("float32"), indices


def duplicate_clusters(sims: np.ndarray, idx: np.ndarray, threshold: float) -> np.ndarray:
    """Connected components over edges with similarity ≥ threshold.

    Returns the cluster size for each row. A review with no near-duplicate sits
    in a cluster of one.
    """
    n = sims.shape[0]
    rows, cols = np.nonzero(sims >= threshold)
    targets = idx[rows, cols]
    keep = targets != rows  # drop self-edges
    rows, targets = rows[keep], targets[keep]

    if rows.size == 0:
        return np.ones(n, dtype="float64")

    graph = sp.coo_matrix((np.ones(rows.size), (rows, targets)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    return sizes[labels].astype("float64")


# ---------------------------------------------------------------------------
# Sentence reuse
# ---------------------------------------------------------------------------
#
# Near-duplicate detection compares whole reviews, so it catches a copy but not
# a recombination: a review assembled from four sentences of four other reviews
# is only about 0.9 similar to any one of them, which genuine reviews reach too.
# Template generators write exactly that way. Counting reused sentences sees it
# directly, and needs nothing but the text, so it serves text-only corpora that
# have no graph to lean on.
#
# The same functions back the run-level template diagnostic in
# `src.runs.analysis`, so the feature the model learns from and the warning the
# verdict shows cannot disagree about what "reused" means.

#: A sentence of fewer words is a stock phrase ("Love it!", "Great product.",
#: "Would buy again.") that genuine reviewers repeat constantly; its reuse says
#: nothing. Words, not characters: "Great product." is fourteen characters.
MIN_SENTENCE_WORDS = 5

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_SPACE = re.compile(r"\s+")


def split_sentences(text: object, *, original: bool = False) -> list[str]:
    """A review's sentences, normalised so case and spacing cannot hide a copy.

    `original=True` returns the same sentences as written, for display.
    """
    found = []
    for part in _SENTENCE_END.split(str(text or "")):
        written = _SPACE.sub(" ", part.strip())
        if len(written.split(" ")) >= MIN_SENTENCE_WORDS:
            found.append(written if original else written.casefold())
    return found


def _text_key(text: object) -> str:
    """A review's identity as text: case and spacing folded, so a re-cased copy
    of a review is the same text as the original."""
    return _SPACE.sub(" ", str(text or "")).strip().casefold()


def sentence_table(bodies: pd.Series) -> tuple[pd.Series, Counter]:
    """Each review's sentences, and how many *distinct texts* each appears in.

    Distinct texts, not reviews. The Datafiniti export lists one review once
    per product variant, so 28% of its reviews are exact copies; counted per
    review, every copy "reused" all its sentences and a genuine corpus lost
    credibility for how it was exported. Exact copying is what `rel_max_cosine`
    and the duplicate clusters measure. This measures recombination — the same
    sentences turning up across *different* reviews — so a text listed twice
    counts once. A sentence repeated inside one review counts once too.
    """
    per_review = bodies.apply(split_sentences)
    counts: Counter = Counter()
    seen: set[str] = set()
    for key, sentences in zip(bodies.map(_text_key), per_review):
        if key in seen:
            continue
        seen.add(key)
        counts.update(set(sentences))
    return per_review, counts


def sentence_reuse(bodies: pd.Series) -> pd.Series:
    """Per review: the share of its sentences that appear in another review.

    NaN when no sentence is long enough to judge: not measured, which is not
    the same as original.
    """
    per_review, counts = sentence_table(bodies)

    def share(sentences: list[str]) -> float:
        if not sentences:
            return np.nan
        return sum(counts[s] > 1 for s in sentences) / len(sentences)

    return per_review.apply(share).astype("float64")


def sentence_spread(bodies: pd.Series) -> pd.Series:
    """Per review: log1p of how many *other* texts its typical sentence is in.

    Separates coincidence from a template. Two genuine reviews sharing one
    ordinary sentence have a spread near log1p(0.5); a template sentence
    stamped across forty reviews sits near log1p(39). Median rather than mean,
    so a single common line in an otherwise original review does not dominate.
    """
    per_review, counts = sentence_table(bodies)

    def spread(sentences: list[str]) -> float:
        if not sentences:
            return np.nan
        return float(np.log1p(np.median([counts[s] - 1 for s in sentences])))

    return per_review.apply(spread).astype("float64")


# ---------------------------------------------------------------------------
# Bipartite projection
# ---------------------------------------------------------------------------


def build_bipartite(df: pd.DataFrame) -> tuple[sp.csr_matrix, pd.Index, pd.Index]:
    """Binary reviewer × product incidence matrix."""
    reviewers = pd.Index(df["reviewer_id"].unique(), name="reviewer_id")
    products = pd.Index(df["product_id"].unique(), name="product_id")
    r = reviewers.get_indexer(df["reviewer_id"])
    p = products.get_indexer(df["product_id"])

    incidence = sp.coo_matrix(
        (np.ones(len(df), dtype="float32"), (r, p)), shape=(len(reviewers), len(products))
    ).tocsr()
    incidence.data[:] = 1.0  # collapse repeat reviews of the same product
    incidence.sum_duplicates()
    incidence.data[:] = 1.0
    return incidence, reviewers, products


GRAPH = ("reviewer_id", "product_id")
GRAPH_FEATURES = (
    "rel_coreview_group_size",
    "rel_reviewer_jaccard_max",
    "rel_reviewer_degree",
    "rel_product_degree",
    "rel_clustering_coef",
)


class RelationalExtractor(EmbeddingAwareExtractor):
    family = "relational"
    feature_names = FEATURES
    # Text similarity and sentence reuse read only the review text, so they
    # survive a corpus with no reviewer ids. The graph does not.
    requirements = {feature: GRAPH for feature in GRAPH_FEATURES}

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.reset_index(drop=True)
        out = pd.DataFrame(index=range(len(df)))

        if self.wants_any("rel_max_cosine", "rel_dup_cluster_size"):
            max_cos, cluster_size = self._similarity(df)
            if self.wants("rel_max_cosine"):
                out["rel_max_cosine"] = max_cos
            if self.wants("rel_dup_cluster_size"):
                out["rel_dup_cluster_size"] = cluster_size

        if self.wants("rel_sentence_reuse"):
            out["rel_sentence_reuse"] = sentence_reuse(df["body"]).to_numpy()
        if self.wants("rel_sentence_spread"):
            out["rel_sentence_spread"] = sentence_spread(df["body"]).to_numpy()

        if self.wants_any(*GRAPH_FEATURES):
            for col, values in self._graph(df).items():
                if self.wants(col):
                    out[col] = values
        return out[self.active]

    # -- text similarity ---------------------------------------------------

    def _similarity(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        n = len(df)
        if self.embeddings is None or self.embedding_ids is None:
            raise FeatureInputMissing("relational: text-similarity features need review embeddings")

        positions = self.embedding_ids.get_indexer(pd.Index(df["review_id"].to_numpy()))
        valid = positions >= 0
        max_cos = np.full(n, np.nan)
        cluster = np.full(n, np.nan)
        if valid.sum() < 2:
            return max_cos, cluster

        matrix = self.embeddings[positions[valid]]
        with timed(log, "relational similarity") as meta:
            sims, idx = top_k_neighbours(matrix, self.cfg.relational.faiss_k)
            meta["n"] = matrix.shape[0]
            meta["k"] = self.cfg.relational.faiss_k
            meta["backend"] = "faiss" if HAS_FAISS else "sklearn"

        # Column 0 is the row itself; mask any other self-hit defensively.
        self_mask = idx == np.arange(idx.shape[0])[:, None]
        masked = np.where(self_mask, -1.0, sims)
        max_cos[valid] = np.clip(masked.max(axis=1), -1.0, 1.0)
        cluster[valid] = duplicate_clusters(masked, idx, self.cfg.relational.near_dup_threshold)
        return max_cos, cluster

    # -- graph -------------------------------------------------------------

    def _graph(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        incidence, reviewers, products = build_bipartite(df)
        reviewer_pos = reviewers.get_indexer(df["reviewer_id"])
        product_pos = products.get_indexer(df["product_id"])

        reviewer_degree = np.asarray(incidence.sum(axis=1)).ravel()
        product_degree = np.asarray(incidence.sum(axis=0)).ravel()

        group_size, jaccard_max, clustering = self._project(incidence, reviewer_degree)

        return {
            "rel_reviewer_degree": reviewer_degree[reviewer_pos].astype("float64"),
            "rel_product_degree": product_degree[product_pos].astype("float64"),
            "rel_coreview_group_size": group_size[reviewer_pos],
            "rel_reviewer_jaccard_max": jaccard_max[reviewer_pos],
            "rel_clustering_coef": clustering[reviewer_pos],
        }

    def _project(
        self, incidence: sp.csr_matrix, degree: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reviewer-projected graph, restricted to reviewers that can matter.

        A reviewer with fewer than `coreview_min_shared` products cannot be in a
        group defined by sharing that many, and a reviewer with one product has
        a meaningless Jaccard (they match every other single-product account on
        the same item). Excluding both keeps the projection sparse without
        discarding any reviewer who could have registered.
        """
        n_reviewers = incidence.shape[0]
        group_size = np.ones(n_reviewers, dtype="float64")
        jaccard_max = np.zeros(n_reviewers, dtype="float64")
        clustering = np.zeros(n_reviewers, dtype="float64")

        min_shared = self.cfg.relational.coreview_min_shared
        threshold = 2
        candidates = np.flatnonzero(degree >= threshold)

        cap = self.cfg.relational.max_graph_nodes
        while len(candidates) > cap and threshold < min_shared + 6:
            threshold += 1
            candidates = np.flatnonzero(degree >= threshold)
            log.warning(
                "relational: projection cap of %d nodes hit; raising the degree threshold to %d "
                "(%d reviewers remain)",
                cap,
                threshold,
                len(candidates),
            )
        if len(candidates) > cap:
            order = np.argsort(-degree[candidates])[:cap]
            candidates = candidates[order]
            log.warning("relational: still above the cap; keeping the %d highest-degree reviewers", cap)

        if len(candidates) < 2:
            return group_size, jaccard_max, clustering

        with timed(log, "relational projection") as meta:
            sub = incidence[candidates]
            shared = (sub @ sub.T).tocoo()
            meta["nodes"] = len(candidates)
            meta["edges"] = shared.nnz

            deg_sub = degree[candidates]
            off_diagonal = shared.row != shared.col

            # Jaccard over every pair that shares at least one product.
            r, c, v = shared.row[off_diagonal], shared.col[off_diagonal], shared.data[off_diagonal]
            union = deg_sub[r] + deg_sub[c] - v
            jaccard = np.divide(v, union, out=np.zeros_like(v, dtype="float64"), where=union > 0)
            np.maximum.at(jaccard_max, candidates[r], jaccard)

            # Co-review groups. An edge needs *both* a raw overlap of at least
            # k products and a substantial Jaccard overlap of the two accounts'
            # portfolios.
            #
            # The count alone is not enough. Where a few products carry most of
            # the reviews, two heavy reviewers with thirty products each will
            # share three by chance, and once those chance edges exist the graph
            # percolates: we measured a single group of 3,422 accounts out of
            # 8,678, which tells a reader nothing. Requiring the portfolios to
            # coincide — which is what "a ring" means — keeps the graph sparse
            # and keeps the feature informative.
            jaccard_full = np.zeros(shared.nnz, dtype="float64")
            jaccard_full[off_diagonal] = jaccard
            strong = (
                off_diagonal
                & (shared.data >= min_shared)
                & (jaccard_full >= self.cfg.relational.coreview_min_jaccard)
            )
            sr, sc = shared.row[strong], shared.col[strong]
            meta["strong_edges"] = int(strong.sum())

        if sr.size:
            adjacency = sp.coo_matrix(
                (np.ones(sr.size), (sr, sc)), shape=(len(candidates), len(candidates))
            ).tocsr()
            sizes, n_groups = self._group_sizes(adjacency)
            group_size[candidates] = sizes
            clustering[candidates] = self._clustering(adjacency)
            log.info(
                "relational: co-review graph has %d nodes, %d edges, %d groups (largest %d)",
                len(candidates),
                int(sr.size // 2),
                n_groups,
                int(sizes.max()),
            )

        return group_size, jaccard_max, clustering

    def _group_sizes(self, adjacency: sp.csr_matrix) -> tuple[np.ndarray, int]:
        """Size of each reviewer's co-review group.

        **Not** connected components. On any corpus where a few products carry
        most of the reviews, chance overlaps chain accounts together until a
        single component swallows most of the graph — we measured one of 4,912
        reviewers out of 8,678 — and a feature that reads "your group has 4,912
        members" for half the corpus carries no information.

        Louvain communities instead: a group is a set of accounts that are more
        densely connected to each other than to the rest of the graph, which is
        what "a ring" actually means. Isolated accounts fall out as groups of
        one. Seeded, so the partition is reproducible.
        """
        import networkx as nx

        graph = nx.from_scipy_sparse_array(adjacency)
        graph.remove_edges_from(nx.selfloop_edges(graph))

        n_nodes = adjacency.shape[0]
        sizes = np.ones(n_nodes, dtype="float64")
        try:
            communities = nx.community.louvain_communities(graph, seed=self.cfg.seed)
        except Exception as exc:  # pragma: no cover - networkx version fallback
            log.warning(
                "louvain unavailable (%s); falling back to connected components, which "
                "over-report group size on dense graphs",
                type(exc).__name__,
            )
            _, labels = connected_components(adjacency, directed=False)
            counts = np.bincount(labels)
            return counts[labels].astype("float64"), int(labels.max() + 1)

        for community in communities:
            members = np.fromiter(community, dtype="int64", count=len(community))
            sizes[members] = float(len(community))
        return sizes, len(communities)

    @staticmethod
    def _clustering(adjacency: sp.csr_matrix) -> np.ndarray:
        """Local clustering coefficient, via NetworkX on the thresholded graph."""
        import networkx as nx

        graph = nx.from_scipy_sparse_array(adjacency)
        graph.remove_edges_from(nx.selfloop_edges(graph))
        coefficients = nx.clustering(graph)
        return np.array([coefficients.get(i, 0.0) for i in range(adjacency.shape[0])], dtype="float64")

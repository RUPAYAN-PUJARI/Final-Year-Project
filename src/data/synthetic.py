"""Synthetic corpus construction.

No public review dataset carries verified fraud labels, which is the whole
reason BUILD_SPEC §8.1 exists. This module builds a corpus where manipulation
is known *by construction*, so every downstream number can be checked against
truth rather than against a platform's undisclosed filter.

What it models
--------------

* **Organic reviewers** — heavy-tailed activity (most people review once), a
  J-curve rating distribution whose shape depends on a latent per-product
  quality, arrival concentrated after launch, weekday/evening posting bias.
* **Coordinated rings** — a set of accounts that hit the same few products
  inside a short campaign window with paraphrases of one seed template. Members
  also post *camouflage* reviews on unrelated products, the behaviour Dou et al.
  (CIKM 2020) describe, so the detector cannot win on co-review structure alone.
* **Singleton shills** — lone paid accounts with exactly one glowing review.

The manipulation flag is ground truth, not a guess, and it is recorded as such:
rows carry ``is_synthetic=True`` and ``label_weak=1``. `label_provenance()`
supplies the caption every table built on this corpus must carry.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import Config
from src.data import schema
from src.data.textgen import CATEGORIES, TextGenerator
from src.logging_conf import get_logger, timed

log = get_logger(__name__)

LABEL_PROVENANCE = (
    "Labels on the synthetic corpus are ground truth by construction: a row is "
    "positive if and only if this generator emitted it as ring, camouflage or "
    "shill traffic. They are not platform-filter proxies and not human judgements."
)


def label_provenance() -> str:
    return LABEL_PROVENANCE


@dataclass
class CorpusStats:
    n_reviews: int
    n_products: int
    n_reviewers: int
    n_manipulated: int
    n_rings: int
    manipulation_rate: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "reviews": self.n_reviews,
            "products": self.n_products,
            "reviewers": self.n_reviewers,
            "manipulated": self.n_manipulated,
            "rings": self.n_rings,
            "manipulation_rate": round(self.manipulation_rate, 4),
        }


def _rating_matrix(quality: np.ndarray) -> np.ndarray:
    """Per-product rating distribution over 1..5, shaped by latent quality.

    Real rating histograms are J-shaped: a tall 5, a smaller 4, a thin middle
    and a secondary bump at 1. Quality slides mass between the two ends.
    """
    q = quality[:, None]
    probs = np.concatenate(
        [
            0.16 - 0.13 * q,  # 1 star
            0.09 - 0.06 * q,  # 2
            0.11 - 0.05 * q,  # 3
            0.20 + 0.02 * q,  # 4
            0.44 + 0.22 * q,  # 5
        ],
        axis=1,
    )
    return probs / probs.sum(axis=1, keepdims=True)


def _sample_ratings(probs_per_row: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorised categorical sampling: one draw per row of `probs_per_row`."""
    cdf = probs_per_row.cumsum(axis=1)
    u = rng.random(len(probs_per_row))[:, None]
    return (u > cdf).sum(axis=1) + 1


def _posting_times(
    base: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Add a plausible time of day to whole-day timestamps.

    Posting concentrates in the evening; the shape matters because
    ``tmp_hour`` is a feature and a flat distribution would make it useless.
    """
    hours = np.clip(rng.normal(19.5, 4.0, size=len(base)), 0, 23.999)
    minutes = rng.integers(0, 60, size=len(base))
    seconds = rng.integers(0, 60, size=len(base))
    offset = (hours * 3600).astype("int64") + minutes * 60 + seconds
    return base + offset.astype("timedelta64[s]")


def build_corpus(cfg: Config, seed: int | None = None) -> tuple[pd.DataFrame, CorpusStats]:
    """Generate the full synthetic corpus. Deterministic given `seed`."""
    sc = cfg.synthetic
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    tg = TextGenerator(rng)

    cat_names = [c for c in cfg.data.categories if c in CATEGORIES] or list(CATEGORIES)
    start = np.datetime64(sc.start_date, "s")
    end = np.datetime64(sc.end_date, "s")

    with timed(log, "synthetic corpus") as meta:
        products = _make_products(sc, rng, cat_names, start, end)
        organic = _make_organic(sc, cfg, rng, tg, products, end)
        rings, ring_count = _make_rings(sc, rng, tg, products, end, organic)
        shills = _make_shills(sc, rng, tg, products, end)

        df = pd.concat([organic, rings, shills], ignore_index=True)
        df = df.sample(frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))).reset_index(drop=True)
        df["review_id"] = [f"sr_{i:08d}" for i in range(len(df))]
        df = schema.coerce(df)
        meta["rows"] = len(df)

    n_manip = int((df["label_weak"] == 1).sum())
    stats = CorpusStats(
        n_reviews=len(df),
        n_products=int(df["product_id"].nunique()),
        n_reviewers=int(df["reviewer_id"].nunique()),
        n_manipulated=n_manip,
        n_rings=ring_count,
        manipulation_rate=n_manip / max(len(df), 1),
    )
    log.info(
        "synthetic: %d reviews, %d products, %d reviewers, %.1f%% manipulated across %d rings",
        stats.n_reviews,
        stats.n_products,
        stats.n_reviewers,
        100 * stats.manipulation_rate,
        stats.n_rings,
    )
    schema.validate(df, name="synthetic corpus")
    return df, stats


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------


def _make_products(sc, rng, cat_names, start, end) -> pd.DataFrame:
    n = sc.n_products
    # Zipf popularity: a handful of products carry most of the corpus.
    rank = np.arange(1, n + 1)
    popularity = 1.0 / rank**0.75
    rng.shuffle(popularity)
    popularity /= popularity.sum()

    span_days = int((end - start) / np.timedelta64(1, "D"))
    launch_offset = rng.integers(0, max(span_days - 120, 1), size=n)
    launch = start + launch_offset.astype("timedelta64[D]").astype("timedelta64[s]")

    return pd.DataFrame(
        {
            "product_id": [f"P{i:04d}" for i in range(n)],
            "category": [cat_names[i % len(cat_names)] for i in range(n)],
            "name": [
                CATEGORIES[cat_names[i % len(cat_names)]].products[(i // len(cat_names)) % 15]
                for i in range(n)
            ],
            "quality": rng.beta(2.4, 1.8, size=n),
            "popularity": popularity,
            "launch": launch,
        }
    )


def _budget(sc) -> tuple[int, int, int]:
    """Split the target volume between organic, ring and shill traffic."""
    ring_reviews = int(
        sc.fraud_ring_count
        * np.mean(sc.fraud_ring_size)
        * np.mean(sc.fraud_reviews_per_member)
    )
    shill_reviews = int(sc.target_reviews * sc.singleton_shill_rate)
    organic = max(sc.target_reviews - ring_reviews - shill_reviews, 1000)
    return organic, ring_reviews, shill_reviews


def _make_organic(sc, cfg, rng, tg, products, end) -> pd.DataFrame:
    n_org, _, _ = _budget(sc)
    n_reviewers = sc.n_organic_reviewers

    # Heavy-tailed activity: most reviewers post once, a few post dozens.
    activity = rng.pareto(1.5, size=n_reviewers) + 1.0
    activity /= activity.sum()
    reviewer_idx = rng.choice(n_reviewers, size=n_org, p=activity)

    product_idx = rng.choice(len(products), size=n_org, p=products["popularity"].to_numpy())

    launch = products["launch"].to_numpy()[product_idx]
    life = (np.datetime64(end) - launch) / np.timedelta64(1, "D")
    # Beta(1.3, 2.4): arrivals cluster after launch then taper, as real products do.
    frac = rng.beta(1.3, 2.4, size=n_org)
    day_offset = (frac * np.maximum(life, 1)).astype("int64")
    ts = _posting_times(launch + day_offset.astype("timedelta64[D]").astype("timedelta64[s]"), rng)
    ts = _apply_organic_bursts(ts, reviewer_idx, n_reviewers, rng)

    probs = _rating_matrix(products["quality"].to_numpy())[product_idx]
    ratings = _sample_ratings(probs, rng).astype(float)

    cats = products["category"].to_numpy()[product_idx]
    names = products["name"].to_numpy()[product_idx]

    bodies: list[str] = []
    titles: list[str] = []
    for r, cat, name in zip(ratings, cats, names):
        body, title = tg.organic(float(r), CATEGORIES[cat], name)
        bodies.append(body)
        titles.append(title)

    age_days = np.maximum((np.datetime64(end) - ts) / np.timedelta64(1, "D"), 1.0)
    votes = rng.poisson(np.clip(0.35 * np.log1p(age_days) * (0.5 + 0.5 * (ratings != 3)), 0.05, 12))

    return pd.DataFrame(
        {
            "product_id": products["product_id"].to_numpy()[product_idx],
            "reviewer_id": [f"R{i:06d}" for i in reviewer_idx],
            "rating": ratings,
            "title": titles,
            "body": bodies,
            "timestamp": ts,
            "verified_purchase": rng.random(n_org) < 0.84,
            "helpful_votes": votes,
            "product_category": cats,
            "source": "synthetic",
            "is_synthetic": False,
            "label_weak": 0,
        }
    )


def _apply_organic_bursts(
    ts: np.ndarray, reviewer_idx: np.ndarray, n_reviewers: int, rng: np.random.Generator, share: float = 0.14
) -> np.ndarray:
    """Let some genuine reviewers post several reviews at once.

    People do this: a delivery arrives, they sit down and review four things in
    an evening. Without it, a short minimum inter-arrival time belongs
    exclusively to ring accounts, `tmp_reviewer_min_iat` separates the classes
    perfectly, and the credibility model reports an AUC that says more about
    this generator than about the method.
    """
    out = ts.copy()
    bingers = set(np.flatnonzero(rng.random(n_reviewers) < share).tolist())
    if not bingers:
        return out

    order = np.argsort(reviewer_idx, kind="stable")
    boundaries = np.flatnonzero(np.diff(reviewer_idx[order])) + 1
    for group in np.split(order, boundaries):
        if group.size < 2 or int(reviewer_idx[group[0]]) not in bingers:
            continue
        anchor = out[group[0]]
        # Collapse the reviewer's history into one evening's session.
        offsets = rng.integers(0, 5 * 3600, size=group.size).astype("timedelta64[s]")
        out[group] = anchor + offsets
    return out


def _make_rings(sc, rng, tg, products, end, organic: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    rows: list[dict] = []
    n_products = len(products)
    # Rings target mid-to-high popularity products: obscure listings are not
    # worth buying reviews for.
    target_pool = products.sort_values("popularity", ascending=False).head(max(n_products // 2, 4))

    # Accounts available for hire: established reviewers with genuine history.
    # Buying reviews from throwaway accounts is the cheap, legible version of
    # this crime; buying them from aged accounts is the version that works, and
    # a corpus containing only the first kind produces a detector that looks
    # far better than it is. For these members the *review* is bought while the
    # *account* is real, so every reviewer-level aggregate reads as organic and
    # the model has to find the evidence in the review itself.
    history = organic.groupby("reviewer_id").size()
    for_hire = history[history >= 2].index.to_numpy()
    hired: set[str] = set()

    for ring_id in range(sc.fraud_ring_count):
        polarity = "negative" if rng.random() < 0.22 else "positive"
        seed_template = tg.ring_seed(polarity)

        # Two to four target products. A ring hitting a single listing can never
        # register against the spec's default co-review threshold of three
        # shared products, and an operator servicing a seller normally pushes
        # several SKUs at once anyway.
        n_targets = int(rng.integers(2, 5))
        targets = target_pool.sample(n=min(n_targets, len(target_pool)), random_state=int(rng.integers(0, 2**31 - 1)))

        size = int(rng.integers(sc.fraud_ring_size[0], sc.fraud_ring_size[1] + 1))
        n_aged = int(round(size * sc.aged_account_rate))
        members: list[tuple[str, bool]] = [
            (f"F{ring_id:02d}{m:04d}", False) for m in range(size - n_aged)
        ]

        available = [r for r in for_hire if r not in hired]
        if available and n_aged:
            picked = rng.choice(available, size=min(n_aged, len(available)), replace=False)
            hired.update(picked.tolist())
            members.extend((rid, True) for rid in picked.tolist())

        # Campaign window: a short burst, always after every target launched.
        earliest = max(targets["launch"].max(), products["launch"].min())
        latest = np.datetime64(end) - np.timedelta64(20, "D")
        if earliest >= latest:
            earliest = latest - np.timedelta64(40, "D")
        span = max(int((latest - earliest) / np.timedelta64(1, "D")), 1)
        campaign_start = earliest + np.timedelta64(int(rng.integers(0, span)), "D")
        campaign_days = int(rng.integers(2, 11))

        for member, is_aged in members:
            if is_aged:
                # A hired account posts a handful of paid reviews, not ten. Its
                # camouflage is its real history, which already exists in the
                # organic frame under label 0.
                n_reviews = int(rng.integers(2, 6))
            else:
                n_reviews = int(
                    rng.integers(sc.fraud_reviews_per_member[0], sc.fraud_reviews_per_member[1] + 1)
                )

            for k in range(n_reviews):
                camouflage = (not is_aged) and k > 0 and rng.random() < 0.32
                if camouflage:
                    # Innocuous review on an unrelated product, to blur the
                    # co-review signature. The account is still inauthentic.
                    p = products.iloc[int(rng.integers(n_products))]
                    rating = float(rng.integers(3, 6))
                    body, title = tg.organic(rating, CATEGORIES[p["category"]], p["name"])
                    ts_base = p["launch"] + np.timedelta64(
                        int(rng.integers(0, max(int((np.datetime64(end) - p["launch"]) / np.timedelta64(1, "D")), 1))),
                        "D",
                    )
                else:
                    p = targets.iloc[int(rng.integers(len(targets)))]
                    # Not every bought review is a five star. A campaign that
                    # posts nothing but 5s is trivially detectable from the
                    # reviewer's rating variance alone, and operators know it.
                    if polarity == "positive":
                        rating = 5.0 if rng.random() < 0.72 else 4.0
                    else:
                        rating = 1.0 if rng.random() < 0.75 else 2.0

                    if rng.random() < 0.40:
                        # A professionalised shill: text commissioned from a
                        # human writer, indistinguishable from a real review.
                        # Only the account behaviour and the co-review structure
                        # give these away, which is the case the relational
                        # family exists for.
                        body, title = tg.organic(rating, CATEGORIES[p["category"]], p["name"])
                    else:
                        body, title = tg.ring_variant(
                            seed_template, p["name"], CATEGORIES[p["category"]]
                        )
                    ts_base = campaign_start + np.timedelta64(int(rng.integers(0, campaign_days)), "D")

                rows.append(
                    {
                        "product_id": p["product_id"],
                        "reviewer_id": member,
                        "rating": rating,
                        "title": title,
                        "body": body,
                        "timestamp": ts_base,
                        # Incentivised reviews on genuine purchases are now the
                        # dominant form of review fraud, so the verified flag is
                        # informative rather than decisive.
                        "verified_purchase": bool(rng.random() < 0.50),
                        "helpful_votes": int(
                            rng.poisson(
                                np.clip(
                                    0.35
                                    * np.log1p(
                                        max((np.datetime64(end) - ts_base) / np.timedelta64(1, "D"), 1.0)
                                    )
                                    * 0.6,
                                    0.05,
                                    12,
                                )
                            )
                        ),
                        "product_category": p["category"],
                        "source": "synthetic",
                        "is_synthetic": True,
                        "label_weak": 1,
                    }
                )

    df = pd.DataFrame(rows)
    if not df.empty:
        df["timestamp"] = _posting_times(df["timestamp"].to_numpy().astype("datetime64[s]"), rng)
    return df, sc.fraud_ring_count


def _make_shills(sc, rng, tg, products, end) -> pd.DataFrame:
    _, _, n_shill = _budget(sc)
    if n_shill <= 0:
        return pd.DataFrame()

    idx = rng.choice(len(products), size=n_shill, p=products["popularity"].to_numpy())
    rows = []
    for j, i in enumerate(idx):
        p = products.iloc[int(i)]
        polarity = "negative" if rng.random() < 0.15 else "positive"
        rating = 5.0 if polarity == "positive" else 1.0
        if rng.random() < 0.45:
            # Not every lone shill outsources the writing to a model. Some sit
            # down and write the thing, and those are the ones worth measuring
            # against — the machine-generated half is the easy case.
            body, title = tg.organic(rating, CATEGORIES[p["category"]], p["name"])
        else:
            body, title = tg.machine(p["name"], polarity)
        life = max(int((np.datetime64(end) - p["launch"]) / np.timedelta64(1, "D")), 1)
        rows.append(
            {
                "product_id": p["product_id"],
                "reviewer_id": f"S{j:06d}",
                "rating": rating,
                "title": title,
                "body": body,
                "timestamp": p["launch"] + np.timedelta64(int(rng.integers(0, life)), "D"),
                "verified_purchase": bool(rng.random() < 0.15),
                "helpful_votes": int(rng.poisson(0.1)),
                "product_category": p["category"],
                "source": "synthetic",
                "is_synthetic": True,
                "label_weak": 1,
            }
        )
    df = pd.DataFrame(rows)
    df["timestamp"] = _posting_times(df["timestamp"].to_numpy().astype("datetime64[s]"), rng)
    return df


# ---------------------------------------------------------------------------
# Contamination pool (BUILD_SPEC §8.1)
# ---------------------------------------------------------------------------


def generate_injection(
    n: int,
    *,
    product_id: str,
    product_name: str,
    category: str,
    polarity: str,
    seed: int,
    window: tuple[pd.Timestamp, pd.Timestamp],
    id_prefix: str = "inj",
) -> pd.DataFrame:
    """Machine-generated reviews to inject into a product's corpus.

    These carry ``is_synthetic=True`` and ``label_weak=1`` because injection is
    ground truth: we know exactly which rows we added. `id_prefix` keeps
    injected ids distinct across seeds so a contaminated corpus never collides
    with the clean one.
    """
    rng = np.random.default_rng(seed)
    tg = TextGenerator(rng)

    lo, hi = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    span_s = max(int((hi - lo).total_seconds()), 3600)
    # Injected campaigns cluster rather than spreading evenly — that clustering
    # is exactly what the temporal family should notice.
    centre = rng.random()
    offsets = np.clip(rng.normal(centre, 0.08, size=n), 0, 1) * span_s
    ts = pd.to_datetime(lo) + pd.to_timedelta(offsets.astype("int64"), unit="s")

    bodies, titles = [], []
    for _ in range(n):
        body, title = tg.machine(product_name, polarity)
        bodies.append(body)
        titles.append(title)

    return schema.coerce(
        pd.DataFrame(
            {
                "review_id": [f"{id_prefix}_{seed}_{i:06d}" for i in range(n)],
                "product_id": product_id,
                "reviewer_id": [f"{id_prefix.upper()}{seed}_{i:06d}" for i in range(n)],
                "rating": 5.0 if polarity == "positive" else 1.0,
                "title": titles,
                "body": bodies,
                "timestamp": ts,
                "verified_purchase": rng.random(n) < 0.08,
                "helpful_votes": rng.poisson(0.1, n),
                "product_category": category,
                "source": "synthetic",
                "is_synthetic": True,
                "label_weak": 1,
            }
        )
    )

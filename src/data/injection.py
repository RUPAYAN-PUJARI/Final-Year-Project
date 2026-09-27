"""Manipulation campaigns injected into a real corpus (BUILD_SPEC §7.3.1, §8.1).

No public e-commerce corpus carries verified fraud labels. The instrument
therefore learns from, and is tested against, manipulation whose every row is
known because this module put it there:

``ring``
    A group of new accounts hits three to five products inside a short window.
    Half the time they post light rewordings of one seed text; this is what the
    relational family exists to catch. Rayana & Akoglu (KDD 2015) is the model.
``shill``
    One new account, one extreme review. Account history gives nothing away,
    so only the text and its timing can.
``hired``
    An established reviewer from the host corpus paid to post a few reviews.
    Every reviewer-level aggregate reads as organic, which is the camouflage
    Dou et al. (CIKM 2020) describe. Without these, a detector could win on
    account age alone and report a number that says more about this module than
    about the method.
``template``
    Many reviews stitched together from one small bank of stock sentences, each
    review a different combination. No review is a copy of another, so
    whole-review similarity reads them as ordinary; only sentence reuse gives
    them away. Added after the model scored a fully templated corpus as mostly
    credible: it had never seen one. Each campaign draws its own bank, so what
    is learnable is the reuse pattern, not a particular set of sentences.

Text comes from the Salminen corpus's injection pool, never from the host:
machine-generated (``CG``) or human-written (``OR``), at a configurable mix,
and preferring the product categories closest to the host's domain. Copying the
host's own reviews would plant an exact twin beside every injected row, and the
model would learn "has a twin" instead of anything about manipulation.

Every injected row carries ``is_synthetic=True``, ``source='injection'`` and
``label_weak=1``, and respects the host's capability declaration: nothing is
injected into a field the host lacks, and on a day-resolution corpus injected
timestamps are day-resolution too, so they cannot stand out by time of day.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.config import InjectionConfig
from src.data import schema
from src.datasets.base import DatasetCapabilities
from src.logging_conf import get_logger

log = get_logger(__name__)

KINDS = ("ring", "shill", "hired", "template")
#: Campaigns that need no accounts: their signal is in the text alone.
TEXT_ONLY_KINDS = ("shill", "template")

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
#: Word swaps that keep meaning, so a ring's copies stay near-duplicates of the
#: seed rather than drifting into independent reviews.
_SWAPS = {
    "great": "excellent", "excellent": "great", "good": "nice", "nice": "good",
    "love": "really like", "really": "truly", "very": "really", "product": "item",
    "item": "product", "bought": "purchased", "purchased": "bought", "works": "functions",
    "recommend": "suggest", "happy": "pleased", "pleased": "happy", "price": "cost",
    "quality": "build", "perfect": "ideal", "awesome": "fantastic", "bad": "poor", "poor": "bad",
}


#: How strongly a text must read to count as a campaign of that polarity.
POLARITY_CUT = 0.2


@dataclass
class TextPool:
    """Texts that may be injected, drawn without replacement until exhausted."""

    machine: pd.DataFrame  # text, rating
    human: pd.DataFrame  # text, rating
    rng: np.random.Generator
    _used: set[str] = field(default_factory=set)
    reuses: int = 0
    polarity_fallbacks: int = 0
    #: Host review lengths to imitate, and how far the draw actually got.
    targets: np.ndarray | None = None
    length_error: float | None = None
    _lengths: dict[int, np.ndarray] = field(default_factory=dict)

    def match_lengths(self, lengths) -> None:
        """Draw texts whose lengths follow `lengths` rather than the pool's own.

        Without this the generator leaves a signature. The machine-written pool
        is short — 1.6% of it is ten words or fewer against 0.03% of the Amazon
        Fine Food corpus — so drawing uniformly made "very short" almost a
        synonym for "injected" (87.5% of the shortest reference reviews), and
        the credibility model learned that instead of learning manipulation.
        Matching the host distribution removes the artefact, so what remains to
        separate the two classes is what the campaign actually did.
        """
        arr = np.asarray(list(lengths), dtype="float64")
        arr = arr[np.isfinite(arr) & (arr > 0)]
        self.targets = arr if arr.size else None

    @classmethod
    def from_corpus(cls, corpus: pd.DataFrame, categories: list[str] | None, seed: int) -> "TextPool":
        pool = corpus[corpus["pool"] == "injection"]
        if categories:
            preferred = pool[pool["category"].isin(categories)]
            pool = preferred if len(preferred) >= 200 else pool
        columns = ["text", "rating"] + (["polarity"] if "polarity" in pool.columns else [])
        return cls(
            machine=pool[pool["machine"] == 1][columns].reset_index(drop=True),
            human=pool[pool["machine"] == 0][columns].reset_index(drop=True),
            rng=np.random.default_rng(seed),
        )

    def _candidates(self, kind: str, polarity: str, n: int) -> pd.Series:
        """Pool texts of one kind that read with the wanted polarity."""
        frame = self.machine if kind == "machine" else self.human
        if frame.empty:
            frame = self.human if kind == "machine" else self.machine
        # Select on what the text says, not on the label it arrived with. Of the
        # pool's one- and two-star texts only 42% read as negative and the set
        # averages neutral, so a "review bombing" campaign chosen by rating
        # injects praise under a one-star rating and pushes Δ the wrong way.
        if "polarity" in frame.columns:
            wanted = frame["polarity"] >= POLARITY_CUT if polarity == "positive" else frame["polarity"] <= -POLARITY_CUT
        else:
            wanted = frame["rating"] >= 4 if polarity == "positive" else frame["rating"] <= 2
        candidates = frame.loc[wanted, "text"]
        if candidates.empty:
            # No text of that polarity in the pool. Using the rest is better
            # than failing, but the injected rating then disagrees with its
            # text, which is itself a signal, so the count is recorded.
            candidates = frame["text"]
            self.polarity_fallbacks += n
        if candidates.empty:
            raise ValueError("the injection text pool is empty")
        return candidates

    def draw(self, kind: str, polarity: str, n: int) -> list[str]:
        if n <= 0:
            return []
        candidates = self._candidates(kind, polarity, n)
        fresh = candidates[~candidates.isin(self._used)]
        if self.targets is not None and len(fresh):
            take = self._draw_matched(fresh, n)
        else:
            take = fresh.sample(n=min(n, len(fresh)), random_state=int(self.rng.integers(2**31 - 1))).tolist()
        self._used.update(take)
        shortfall = n - len(take)
        if shortfall:
            # Pool exhausted: reuse, reworded, rather than repeat verbatim.
            extra = candidates.sample(n=shortfall, replace=True, random_state=int(self.rng.integers(2**31 - 1)))
            take += [perturb(t, self.rng) for t in extra]
            self.reuses += shortfall
        return take

    def sentences(self, kind: str, polarity: str, n: int) -> list[str]:
        """A bank of `n` distinct sentences, harvested from unused pool texts.

        Texts are taken whole and marked used, so no sentence in a bank also
        arrives elsewhere inside the text it came from. Sentences shorter than
        the reuse measure's minimum are skipped: a bank of stock phrases would
        be invisible to the very feature these campaigns exist to teach.
        """
        from src.features.relational import split_sentences

        candidates = self._candidates(kind, polarity, n)
        fresh = candidates[~candidates.isin(self._used)]
        if fresh.empty:
            fresh = candidates
        order = self.rng.permutation(len(fresh))
        bank: list[str] = []
        seen: set[str] = set()
        for position in order:
            text = fresh.iloc[int(position)]
            self._used.add(text)
            for sentence in split_sentences(text, original=True):
                key = sentence.casefold()
                if key not in seen:
                    seen.add(key)
                    bank.append(sentence)
            if len(bank) >= n:
                break
        return bank[:n]

    def target_length(self) -> float | None:
        """One review length drawn from the host corpus, if one was given."""
        if self.targets is None or not len(self.targets):
            return None
        return float(self.rng.choice(self.targets))

    def _draw_matched(self, fresh: pd.Series, n: int) -> list[str]:
        """Sample texts so their lengths follow the host distribution.

        Importance weighting, not nearest-match: a text is drawn in proportion
        to how much more often the *host* produces reviews of its length than
        the pool does. Picking the nearest available length each time corrects
        the average but not the shape — it still empties the pool's crowded
        short end into the corpus, which is the tell we are removing.

        Weighted sampling without replacement via the Gumbel top-k trick, which
        is exact and needs one pass.
        """
        lengths = _word_count(fresh)
        # Log-spaced over the host's own range. Quantile bins are too coarse at
        # the short end — exactly where the pool is crowded and the host is not —
        # so a six-word text would inherit the weight of a bin spanning twenty.
        low = max(float(self.targets.min()), 1.0)
        high = max(float(self.targets.max()), low + 1.0)
        edges = np.unique(np.geomspace(low, high, 41))
        if edges.size < 2:
            edges = np.array([low, high + 1.0])
        host_share, _ = np.histogram(self.targets, bins=edges)
        pool_share, _ = np.histogram(lengths, bins=edges)
        host_share = host_share / max(host_share.sum(), 1)
        pool_share = pool_share / max(pool_share.sum(), 1)

        # Outside the host's observed range the host density is zero, so those
        # texts must not be drawn at all: injecting a length the corpus never
        # produces is itself a signature.
        inside = (lengths >= edges[0]) & (lengths <= edges[-1])
        bucket = np.clip(np.digitize(lengths, edges) - 1, 0, len(host_share) - 1)
        # Where the pool is empty the ratio is undefined; where the host never
        # goes the weight is zero, which is the point.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(pool_share[bucket] > 0, host_share[bucket] / pool_share[bucket], 0.0)
        weights = np.where(np.isfinite(ratio) & inside, ratio, 0.0)
        if weights.sum() <= 0:  # nothing overlaps: fall back to uniform
            weights = np.ones(len(fresh))

        take = min(n, len(fresh))
        keys = np.log(weights + 1e-12) + self.rng.gumbel(size=len(fresh))
        picked = np.argpartition(-keys, take - 1)[:take] if take < len(fresh) else np.arange(len(fresh))

        chosen = lengths[picked]
        gap = float(np.abs(np.median(chosen) - np.median(self.targets)))
        seen, count = self.length_error or 0.0, getattr(self, "_matched", 0)
        self.length_error = (seen * count + gap * len(picked)) / (count + len(picked))
        self._matched = count + len(picked)
        return fresh.iloc[picked].tolist()


def _word_count(texts: pd.Series) -> np.ndarray:
    return texts.str.split().str.len().to_numpy(dtype="float64")


def perturb(text: str, rng: np.random.Generator) -> str:
    """A light rewording: sentence order and a few word swaps. Stays a near-duplicate."""
    sentences = [s for s in _SENTENCE_RE.split(text.strip()) if s]
    if len(sentences) > 2 and rng.random() < 0.6:
        head, rest = sentences[0], sentences[1:]
        rng.shuffle(rest)
        sentences = [head, *rest]
    words = " ".join(sentences).split(" ")
    for i, word in enumerate(words):
        key = word.lower().strip(".,!?")
        if key in _SWAPS and rng.random() < 0.35:
            words[i] = word.replace(word.strip(".,!?"), _SWAPS[key])
    return " ".join(words)


def _title(text: str) -> str:
    first = _SENTENCE_RE.split(text.strip())[0]
    return " ".join(first.split()[:6]).rstrip(".,!?")


@dataclass
class _Context:
    host: pd.DataFrame
    caps: DatasetCapabilities
    cfg: InjectionConfig
    pool: TextPool
    rng: np.random.Generator
    seed: int
    targets: pd.DataFrame  # product_id, weight, first, last, category
    rows: list[dict] = field(default_factory=list)

    def account(self, tag: str) -> str:
        return f"inj{self.seed}-{tag}"

    def when(self, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.Timestamp:
        span = max((hi - lo).total_seconds(), 3600.0)
        ts = lo + pd.Timedelta(seconds=float(self.rng.uniform(0, span)))
        return ts.normalize() if self.caps.timestamp_resolution == "day" else ts

    def rating(self, polarity: str) -> float:
        if polarity == "positive":
            return 5.0 if self.rng.random() < 0.72 else 4.0
        return 1.0 if self.rng.random() < 0.75 else 2.0

    def emit(self, *, product: pd.Series, reviewer: str | None, text: str, polarity: str, ts, kind: str) -> None:
        row = {
            "product_id": product["product_id"],
            "rating": self.rating(polarity),
            "title": _title(text),
            "body": text,
            "_campaign": kind,
        }
        if self.caps.has_reviewer_id:
            row["reviewer_id"] = reviewer
        if self.caps.has_timestamp:
            row["timestamp"] = ts
        if self.caps.has_verified_flag:
            # Incentivised reviews on genuine purchases are now the dominant
            # form of review fraud, so the flag is informative, not decisive.
            row["verified_purchase"] = bool(self.rng.random() < 0.5)
        if self.caps.has_helpful_votes:
            row["helpful_votes"] = int(self.rng.poisson(0.2))
        if self.caps.has_category:
            row["product_category"] = product["category"]
        self.rows.append(row)

    def window(self, products: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
        """A short campaign window inside the targets' shared active period."""
        if not self.caps.has_timestamp:
            return pd.NaT, pd.NaT
        lo, hi = products["first"].max(), products["last"].min()
        if lo >= hi:
            lo, hi = products["first"].min(), products["last"].max()
        start = self.when(lo, hi)
        days = int(self.rng.integers(self.cfg.campaign_days[0], self.cfg.campaign_days[1] + 1))
        return start, start + pd.Timedelta(days=days)


def _targets(host: pd.DataFrame, caps: DatasetCapabilities, min_reviews: int) -> pd.DataFrame:
    grouped = host.groupby("product_id")
    out = pd.DataFrame({"count": grouped.size()})
    if caps.has_timestamp:
        out["first"] = grouped["timestamp"].min()
        out["last"] = grouped["timestamp"].max()
    out["category"] = grouped["product_category"].first() if caps.has_category else pd.NA
    out = out[out["count"] >= min_reviews]
    if out.empty:
        raise ValueError(f"no product has {min_reviews}+ reviews to host an injected campaign")
    # Campaigns go where the attention is: an obscure listing is not worth buying reviews for.
    out["weight"] = out["count"] / out["count"].sum()
    return out.reset_index()


def _ring(ctx: _Context, budget: int, polarity: str) -> int:
    k = int(ctx.rng.integers(ctx.cfg.ring_targets[0], ctx.cfg.ring_targets[1] + 1))
    idx = ctx.rng.choice(len(ctx.targets), size=min(k, len(ctx.targets)), replace=False, p=ctx.targets["weight"])
    products = ctx.targets.iloc[idx]
    lo, hi = ctx.window(products)

    size = int(ctx.rng.integers(ctx.cfg.ring_size[0], ctx.cfg.ring_size[1] + 1))
    per_member = [
        int(ctx.rng.integers(ctx.cfg.ring_reviews_per_member[0], ctx.cfg.ring_reviews_per_member[1] + 1))
        for _ in range(size)
    ]
    total = min(sum(per_member), budget)
    kind = "machine" if ctx.rng.random() < ctx.cfg.machine_text_share else "human"
    if ctx.rng.random() < ctx.cfg.near_duplicate_share:
        seed_text = ctx.pool.draw(kind, polarity, 1)[0]
        texts = [perturb(seed_text, ctx.rng) for _ in range(total)]
    else:
        texts = ctx.pool.draw(kind, polarity, total)

    campaign = len(ctx.rows)
    written = 0
    for member, n in enumerate(per_member):
        order = ctx.rng.permutation(len(products))
        for j in range(n):
            if written >= total:
                return written
            ctx.emit(
                product=products.iloc[order[j % len(products)]],
                reviewer=ctx.account(f"ring{campaign}-{member}"),
                text=texts[written],
                polarity=polarity,
                ts=ctx.when(lo, hi) if ctx.caps.has_timestamp else pd.NaT,
                kind="ring",
            )
            written += 1
    return written


def _shill(ctx: _Context, polarity: str) -> int:
    product = ctx.targets.iloc[int(ctx.rng.choice(len(ctx.targets), p=ctx.targets["weight"]))]
    kind = "machine" if ctx.rng.random() < ctx.cfg.machine_text_share else "human"
    ts = ctx.when(product["first"], product["last"]) if ctx.caps.has_timestamp else pd.NaT
    ctx.emit(
        product=product,
        reviewer=ctx.account(f"shill{len(ctx.rows)}"),
        text=ctx.pool.draw(kind, polarity, 1)[0],
        polarity=polarity,
        ts=ts,
        kind="shill",
    )
    return 1


def _hired(ctx: _Context, budget: int, polarity: str, for_hire: np.ndarray) -> int:
    if not len(for_hire):
        return 0
    k = int(ctx.rng.integers(ctx.cfg.ring_targets[0], ctx.cfg.ring_targets[1] + 1))
    idx = ctx.rng.choice(len(ctx.targets), size=min(k, len(ctx.targets)), replace=False, p=ctx.targets["weight"])
    products = ctx.targets.iloc[idx]
    lo, hi = ctx.window(products)
    accounts = ctx.rng.choice(for_hire, size=min(len(for_hire), int(ctx.rng.integers(3, 9))), replace=False)
    written = 0
    for account in accounts:
        for j in range(int(ctx.rng.integers(1, 3))):
            if written >= budget:
                return written
            # Hired writers mostly write their own copy; that is what they are paid for.
            kind = "human" if ctx.rng.random() < 0.8 else "machine"
            ctx.emit(
                product=products.iloc[j % len(products)],
                reviewer=str(account),
                text=ctx.pool.draw(kind, polarity, 1)[0],
                polarity=polarity,
                ts=ctx.when(lo, hi) if ctx.caps.has_timestamp else pd.NaT,
                kind="hired",
            )
            written += 1
    return written


def _template(ctx: _Context, budget: int, polarity: str) -> int:
    """A template campaign: one bank of stock sentences, many recombinations.

    Each review picks sentences from the bank until it reaches a length drawn
    from the host corpus, so the campaign follows the host's length
    distribution as every other campaign does. Accounts are mostly single-use,
    as on the storefronts that prompted this; the reuse is in the text.
    """
    k = int(ctx.rng.integers(ctx.cfg.ring_targets[0], ctx.cfg.ring_targets[1] + 1))
    idx = ctx.rng.choice(len(ctx.targets), size=min(k, len(ctx.targets)), replace=False, p=ctx.targets["weight"])
    products = ctx.targets.iloc[idx]
    lo, hi = ctx.window(products)

    kind = "machine" if ctx.rng.random() < ctx.cfg.machine_text_share else "human"
    size = int(ctx.rng.integers(ctx.cfg.template_bank[0], ctx.cfg.template_bank[1] + 1))
    bank = ctx.pool.sentences(kind, polarity, size)
    if len(bank) < 3:
        return 0  # nothing to recombine: the caller falls back to shills

    total = min(budget, int(ctx.rng.integers(ctx.cfg.template_size[0], ctx.cfg.template_size[1] + 1)))
    campaign = len(ctx.rows)
    accounts: list[str] = []
    for i in range(total):
        target = ctx.pool.target_length()
        wanted = 4 if target is None else None
        order = ctx.rng.permutation(len(bank))
        chosen: list[str] = []
        words = 0
        for position in order:
            chosen.append(bank[int(position)])
            words += len(bank[int(position)].split())
            if len(chosen) < 2:
                continue
            if (wanted is not None and len(chosen) >= wanted) or (target is not None and words >= target):
                break
        # Mostly one review per account; now and then an account posts twice.
        if accounts and ctx.rng.random() < 0.2:
            account = accounts[int(ctx.rng.integers(len(accounts)))]
        else:
            account = ctx.account(f"template{campaign}-{len(accounts)}")
            accounts.append(account)
        ctx.emit(
            product=products.iloc[i % len(products)],
            reviewer=account,
            text=" ".join(chosen),
            polarity=polarity,
            ts=ctx.when(lo, hi) if ctx.caps.has_timestamp else pd.NaT,
            kind="template",
        )
    return total


def inject(
    host: pd.DataFrame,
    caps: DatasetCapabilities,
    *,
    n: int,
    pool: TextPool,
    cfg: InjectionConfig,
    seed: int,
    polarity: str | None = None,
    kinds: tuple[str, ...] = KINDS,
) -> pd.DataFrame:
    """Generate `n` injected reviews against products in `host`.

    Returns only the injected rows, in contract dtypes, each labelled 1. With
    `polarity` unset, a campaign is review bombing with probability
    ``cfg.negative_campaign_share`` and promotional otherwise.
    """
    if n <= 0:
        return schema.empty_frame().assign(_campaign=pd.Series(dtype="string"))
    unknown = set(kinds) - set(KINDS)
    if unknown:
        raise ValueError(f"unknown campaign kinds {sorted(unknown)}")
    if not caps.has_reviewer_id:
        # Without accounts there is no ring and nobody to hire. Lone reviews
        # and templates need none: their signal is in the text.
        kinds = tuple(k for k in kinds if k in TEXT_ONLY_KINDS) or ("shill",)
    rng = np.random.default_rng(seed)
    ctx = _Context(host, caps, cfg, pool, rng, seed, _targets(host, caps, cfg.min_target_reviews))

    shares = {
        "ring": cfg.ring_share, "shill": cfg.shill_share,
        "hired": cfg.hired_share, "template": cfg.template_share,
    }
    weights = np.array([shares[k] for k in kinds], dtype="float64")
    budgets = np.floor(n * weights / weights.sum()).astype(int)
    budgets[0] += n - budgets.sum()

    for_hire = np.array([])
    if "hired" in kinds:
        history = host.groupby("reviewer_id").size()
        for_hire = history[history >= 2].index.to_numpy()

    def side() -> str:
        return polarity or ("negative" if rng.random() < cfg.negative_campaign_share else "positive")

    for kind, budget in zip(kinds, budgets):
        written = 0
        while written < budget:
            if kind == "ring":
                written += _ring(ctx, budget - written, side())
            elif kind == "hired":
                got = _hired(ctx, budget - written, side(), for_hire)
                if got == 0:  # nobody to hire: make up the shortfall with shills
                    kind = "shill"
                written += got
            elif kind == "template":
                got = _template(ctx, budget - written, side())
                if got == 0:  # no bank could be built: make up the shortfall with shills
                    kind = "shill"
                written += got
            else:
                written += _shill(ctx, side())

    out = pd.DataFrame(ctx.rows)
    out["review_id"] = [f"inj{seed}_{i:06d}" for i in range(len(out))]
    out["source"] = schema.INJECTION_SOURCE
    out["is_synthetic"] = True
    out["label_weak"] = 1
    campaign = out.pop("_campaign").astype("string")
    out = schema.coerce(out)
    out["_campaign"] = campaign
    if pool.reuses:
        log.info("injection: text pool exhausted; %d texts reused with rewording", pool.reuses)
    if pool.polarity_fallbacks:
        log.warning(
            "injection: %d reviews took text of the opposite polarity; the pool had none of theirs",
            pool.polarity_fallbacks,
        )
    log.info(
        "injection: %d reviews (%s)",
        len(out),
        ", ".join(f"{k}={int((campaign == k).sum())}" for k in KINDS if (campaign == k).any()),
    )
    return out

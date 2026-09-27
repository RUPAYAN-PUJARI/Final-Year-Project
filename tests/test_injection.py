"""Injected campaigns must not be separable by an artefact of how they were made.

The contamination experiment (BUILD_SPEC §8.1) is only evidence about
manipulation if the injected reviews differ from real ones the way manipulation
does — not the way *this generator* does. The first version failed that: the
machine-written pool skews short, so 87.5% of reference-corpus reviews of ten
words or fewer were injected against an 8% base rate, and the credibility model
learned "short" as a near-certain tell. It then applied that rule to a corpus of
genuinely terse human reviews and marked them as its least credible.

These tests pin the property that prevents it: the length distribution of what
is injected follows the corpus it is injected into.
"""

from __future__ import annotations

import numpy as np
import pytest
import pandas as pd

from src.data import injection
from src.datasets.base import DatasetCapabilities


def _pool(seed: int = 7) -> injection.TextPool:
    """A pool shaped like the real one: it spans the host's lengths but skews short.

    That is the situation that produced the bug — the generator *can* supply a
    review of any plausible length, it simply supplies short ones far too often
    when asked uniformly.
    """
    rng = np.random.default_rng(seed)
    texts, ratings = [], []
    for _ in range(900):
        n = int(min(max(rng.lognormal(mean=2.9, sigma=0.9), 4), 260))
        texts.append(" ".join(f"w{rng.integers(0, 4000)}" for _ in range(n)))
        ratings.append(float(rng.choice([1.0, 5.0])))
    frame = pd.DataFrame({"text": texts, "rating": ratings})
    return injection.TextPool(machine=frame, human=frame.copy(), rng=np.random.default_rng(seed))


def _host(n: int = 400, words: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "review_id": [f"h{i}" for i in range(n)],
            "product_id": [f"p{i % 8}" for i in range(n)],
            "reviewer_id": [f"u{i % 120}" for i in range(n)],
            "rating": rng.choice([1.0, 3.0, 5.0], size=n),
            "title": [None] * n,
            "body": [
                " ".join(f"t{j}" for j in range(int(min(max(rng.lognormal(np.log(words), 0.6), 3), 400))))
                for _ in range(n)
            ],
            "timestamp": pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC"),
            "verified_purchase": [True] * n,
            "helpful_votes": [0] * n,
            "product_category": ["c"] * n,
            "source": ["fixture"] * n,
            "is_synthetic": [False] * n,
            "label_weak": [0] * n,
        }
    )


CAPS = DatasetCapabilities(
    has_reviewer_id=True, has_timestamp=True, has_verified_flag=True, has_weak_labels=False,
    has_product_id=True, rating_scale="1-5", approx_size=400,
    timestamp_resolution="second",
)


def _words(series: pd.Series) -> np.ndarray:
    return series.str.split().str.len().to_numpy(dtype=float)


class TestLengthIsNotATell:
    def test_injected_lengths_follow_the_host_corpus(self, tmp_cfg) -> None:
        host = _host()
        pool = _pool()
        pool.match_lengths(_words(host["body"]))
        out = injection.inject(
            host, CAPS, n=120, pool=pool, cfg=tmp_cfg.injection, seed=11, polarity="positive"
        )
        unmatched = injection.inject(
            _host(), CAPS, n=120, pool=_pool(), cfg=tmp_cfg.injection, seed=11, polarity="positive"
        )
        host_median = float(np.median(_words(host["body"])))
        matched_gap = abs(float(np.median(_words(out["body"]))) - host_median)
        unmatched_gap = abs(float(np.median(_words(unmatched["body"]))) - host_median)
        # The pool cannot always oblige exactly, so the property under test is
        # that matching closes most of the gap the generator would leave.
        assert matched_gap < unmatched_gap / 2, (
            f"matched gap {matched_gap} vs unmatched {unmatched_gap}"
        )

    def test_without_matching_the_tell_is_obvious(self, tmp_cfg) -> None:
        """The guard is load-bearing: unmatched drawing really does diverge."""
        host = _host()
        out = injection.inject(
            host, CAPS, n=120, pool=_pool(), cfg=tmp_cfg.injection, seed=11, polarity="positive"
        )
        host_median = float(np.median(_words(host["body"])))
        injected_median = float(np.median(_words(out["body"])))
        assert abs(injected_median - host_median) > host_median * 0.3

    def test_a_short_review_detector_learns_little(self, tmp_cfg) -> None:
        """The concrete failure: short text must not imply injected.

        Measured the way it bit us — the share of the shortest reviews that are
        injected, against the base rate.
        """
        host = _host()
        pool = _pool()
        pool.match_lengths(_words(host["body"]))
        out = injection.inject(
            host, CAPS, n=120, pool=pool, cfg=tmp_cfg.injection, seed=11, polarity="positive"
        )
        both = pd.concat(
            [host.assign(_inj=False), out.assign(_inj=True)], ignore_index=True
        )
        both["_w"] = _words(both["body"])
        shortest = both.nsmallest(max(int(len(both) * 0.1), 10), "_w")
        base = both["_inj"].mean()
        assert shortest["_inj"].mean() <= base * 2.5, (
            f"{shortest['_inj'].mean():.1%} of the shortest decile is injected, base rate {base:.1%}"
        )

    def test_matching_is_recorded(self, tmp_cfg) -> None:
        """However well it matched, the number is reported rather than assumed."""
        host = _host()
        pool = _pool()
        pool.match_lengths(_words(host["body"]))
        injection.inject(host, CAPS, n=60, pool=pool, cfg=tmp_cfg.injection, seed=5, polarity="positive")
        assert pool.length_error is not None
        assert pool.length_error >= 0.0


def test_match_lengths_tolerates_an_empty_target(tmp_cfg) -> None:
    pool = _pool()
    pool.match_lengths(np.array([]))
    assert pool.draw("machine", "positive", 3), "an empty target must fall back, not fail"


class TestPolarityIsWhatTheTextSays:
    """A review-bombing campaign has to inject text that actually reads negative.

    The pool's own `rating` label does not track its text: of the texts it
    labels 1-2 stars, only 42% read negative and the set averages neutral. The
    negative track of §8.1 was therefore injecting positively-worded reviews
    under a one-star rating, and Δ moved the wrong way — review bombing that
    raises the visible average is not review bombing.
    """

    @staticmethod
    def _frame() -> pd.DataFrame:
        rows = [("this is wonderful, i love it, excellent quality", 1.0, 0.9),
                ("terrible, broke immediately, awful and useless", 1.0, -0.9),
                ("dreadful waste of money, hated every moment", 2.0, -0.8),
                ("fantastic product, delighted, superb", 5.0, 0.95),
                ("fine, nothing special either way", 3.0, 0.0)]
        return pd.DataFrame(rows, columns=["text", "rating", "polarity"])

    def test_negative_campaigns_draw_negative_text(self) -> None:
        frame = self._frame()
        pool = injection.TextPool(machine=frame, human=frame.copy(), rng=np.random.default_rng(0))
        drawn = pool.draw("machine", "negative", 2)
        assert drawn, "nothing drawn"
        for text in drawn:
            assert frame.loc[frame["text"] == text, "polarity"].iloc[0] < 0, (
                f"a negative campaign drew positively-worded text: {text!r}"
            )

    def test_positive_campaigns_draw_positive_text(self) -> None:
        frame = self._frame()
        pool = injection.TextPool(machine=frame, human=frame.copy(), rng=np.random.default_rng(0))
        for text in pool.draw("machine", "positive", 2):
            assert frame.loc[frame["text"] == text, "polarity"].iloc[0] > 0

    def test_the_rating_label_is_not_trusted_over_the_text(self) -> None:
        """The first row is rated one star but worded as praise: not review bombing."""
        frame = self._frame()
        pool = injection.TextPool(machine=frame, human=frame.copy(), rng=np.random.default_rng(0))
        drawn = pool.draw("machine", "negative", 3)
        assert "this is wonderful, i love it, excellent quality" not in drawn


# ---------------------------------------------------------------------------
# Template campaigns
# ---------------------------------------------------------------------------

def _sentence_pool(seed: int = 11) -> injection.TextPool:
    """A pool of multi-sentence texts, each sentence distinct, both polarities."""
    rng = np.random.default_rng(seed)
    good = ["works really well for daily use", "arrived quickly and well packed", "the battery lasts all week",
            "setup took under five minutes", "feels solid and well made", "my family uses it every day"]
    bad = ["stopped working after two weeks", "the battery drains far too fast", "support never answered my emails",
           "the casing cracked on day three", "it overheats during normal use", "the manual is useless and vague"]
    texts, ratings, polarity = [], [], []
    for i in range(400):
        positive = i % 2 == 0
        phrases = good if positive else bad
        picks = rng.choice(len(phrases), size=4, replace=False)
        texts.append(" ".join(f"Item {i} note {j}: {phrases[k]} honestly." for j, k in enumerate(picks)))
        ratings.append(5.0 if positive else 1.0)
        polarity.append(0.8 if positive else -0.8)
    frame = pd.DataFrame({"text": texts, "rating": ratings, "polarity": polarity})
    return injection.TextPool(machine=frame, human=frame.copy(), rng=np.random.default_rng(seed))


def _sentence_host(n: int = 400) -> pd.DataFrame:
    host = _host(n)
    host["body"] = [f"Host review {i} says something of its own here. It is sentence two for host {i}." for i in range(n)]
    return host


class TestTemplateCampaigns:
    """Reviews assembled from a small bank of stock sentences, as the synthetic
    storefronts are. Without these in training the model has never seen the
    pattern, and it scored a fully templated corpus as mostly credible."""

    def inject(self, tmp_cfg, n: int = 300, **kw) -> pd.DataFrame:
        pool = _sentence_pool()
        host = kw.pop("host", _sentence_host())
        pool.match_lengths(host["body"].str.split().str.len())
        return injection.inject(host, kw.pop("caps", CAPS), n=n, pool=pool, cfg=tmp_cfg.injection,
                                seed=5, kinds=("template",), **kw)

    def test_template_reviews_are_recombinations_of_a_bank(self, tmp_cfg) -> None:
        from src.features.relational import sentence_reuse

        out = self.inject(tmp_cfg)
        assert (out["_campaign"] == "template").all()
        reuse = sentence_reuse(out["body"])
        assert reuse.mean() > 0.9, f"template reviews barely reuse sentences ({reuse.mean():.2f})"

    def test_each_campaign_writes_from_its_own_bank(self, tmp_cfg) -> None:
        """Otherwise every template review in training shares one bank, and the
        model learns those sentences instead of the reuse pattern."""
        from src.features.relational import split_sentences

        out = self.inject(tmp_cfg, n=400)
        accounts = out["reviewer_id"].str.extract(r"template(\d+)-")[0]
        banks = {
            campaign: {s for body in group["body"] for s in split_sentences(body)}
            for campaign, group in out.groupby(accounts)
        }
        assert len(banks) >= 2, "expected several campaigns"
        first, *rest = banks.values()
        assert all(first != other for other in rest)

    def test_no_host_sentence_is_planted(self, tmp_cfg) -> None:
        """Copying the host would put a twin beside real reviews, and the model
        would learn "has a twin" instead of anything about templates."""
        from src.features.relational import split_sentences

        host = _sentence_host()
        host_sentences = {s for body in host["body"] for s in split_sentences(body)}
        out = self.inject(tmp_cfg, host=host)
        planted = {s for body in out["body"] for s in split_sentences(body)}
        assert not planted & host_sentences

    def test_lengths_follow_the_host(self, tmp_cfg) -> None:
        """The length lesson applies here too: a template review must not be
        recognisable by how long it is."""
        host = _host(400, words=40)
        host["body"] = [" ".join(f"Host line {i}." for i in range(int(max(2, n / 3))))
                        for n in host["body"].str.split().str.len()]
        out = self.inject(tmp_cfg, host=host, n=300)
        injected = np.median(_words(out["body"]))
        target = np.median(_words(host["body"]))
        assert abs(injected - target) / target < 0.5, (injected, target)

    def test_polarity_follows_the_campaign(self, tmp_cfg) -> None:
        out = self.inject(tmp_cfg, polarity="negative")
        assert out["body"].str.contains("stopped|drains|never|cracked|overheats|useless").mean() > 0.9
        assert (out["rating"] <= 2).all()

    def test_a_text_only_host_still_gets_template_campaigns(self, tmp_cfg) -> None:
        """Their signal is in the text, so they need no accounts — and text-only
        corpora are exactly where the graph cannot help."""
        caps = DatasetCapabilities(
            has_reviewer_id=False, has_timestamp=False, has_verified_flag=False, has_weak_labels=False,
            has_product_id=True, rating_scale="1-5", approx_size=400,
        )
        host = _sentence_host().drop(columns=["reviewer_id", "timestamp"])
        pool = _sentence_pool()
        out = injection.inject(host, caps, n=200, pool=pool, cfg=tmp_cfg.injection, seed=5)
        assert set(out["_campaign"]) <= {"shill", "template"}
        assert (out["_campaign"] == "template").any()

    def test_template_rows_are_labelled_like_every_injection(self, tmp_cfg) -> None:
        out = self.inject(tmp_cfg)
        assert out["is_synthetic"].all()
        assert (out["label_weak"] == 1).all()
        assert (out["source"] == "injection").all()

    def test_the_default_mix_includes_templates(self, tmp_cfg) -> None:
        pool = _sentence_pool()
        host = _sentence_host()
        pool.match_lengths(host["body"].str.split().str.len())
        out = injection.inject(host, CAPS, n=400, pool=pool, cfg=tmp_cfg.injection, seed=5)
        share = (out["_campaign"] == "template").mean()
        assert share == pytest.approx(tmp_cfg.injection.template_share / (
            tmp_cfg.injection.ring_share + tmp_cfg.injection.shill_share
            + tmp_cfg.injection.hired_share + tmp_cfg.injection.template_share), abs=0.08)

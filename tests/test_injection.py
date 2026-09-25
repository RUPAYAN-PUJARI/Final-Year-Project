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

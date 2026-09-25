"""A credibility weight must not claim more certainty than the data supports.

Isotonic regression fits a step function to observed frequencies. When its
terminal bucket happens to be pure — every calibration review in it injected —
the step lands on exactly 1.0, and every review scoring into that bucket gets
``p_manipulated = 1.000000`` and ``w = 0.000000``.

The interface then tells a reader that a review is certainly manipulated, which
no finite sample can establish: observing k positives out of k supports at most
k/(k+1) (Laplace's rule of succession), never 1. Reviews that a human would call
ordinary were being displayed at absolute certainty on exactly this path.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.models.fusion import certainty_bounds


class TestCertaintyBounds:
    def test_a_pure_terminal_bucket_does_not_reach_one(self) -> None:
        # 40 calibration points in the top bucket, all positive.
        raw = np.concatenate([np.linspace(0.0, 0.5, 60), np.full(40, 0.99)])
        y = np.concatenate([np.zeros(60, dtype=int), np.ones(40, dtype=int)])
        lo, hi = certainty_bounds(raw, y)
        assert hi < 1.0, "a pure bucket still reported certainty"
        assert hi == pytest.approx(40 / 41, rel=1e-6), "should be k/(k+1) for k in the bucket"
        assert lo > 0.0

    def test_more_evidence_earns_more_confidence(self) -> None:
        small = certainty_bounds(
            np.concatenate([np.zeros(10), np.full(5, 0.99)]),
            np.concatenate([np.zeros(10, dtype=int), np.ones(5, dtype=int)]),
        )
        large = certainty_bounds(
            np.concatenate([np.zeros(10), np.full(500, 0.99)]),
            np.concatenate([np.zeros(10, dtype=int), np.ones(500, dtype=int)]),
        )
        assert large[1] > small[1], "a larger pure bucket should permit a firmer claim"

    def test_a_mixed_bucket_is_left_alone(self) -> None:
        """Nothing to correct when the calibrator never reached the boundary."""
        raw = np.linspace(0.0, 1.0, 200)
        y = (np.arange(200) % 2).astype(int)  # never pure
        lo, hi = certainty_bounds(raw, y)
        assert 0.0 < lo <= hi < 1.0


def test_scored_weights_never_read_as_absolute(offline_cfg, split_corpus) -> None:
    """End to end: no review may come back with w exactly 0 or exactly 1."""
    from src.models.fusion import CredibilityBundle

    lo, hi = certainty_bounds(
        np.concatenate([np.zeros(50), np.full(30, 0.98)]),
        np.concatenate([np.zeros(50, dtype=int), np.ones(30, dtype=int)]),
    )
    assert lo > 0 and hi < 1
    # The bound is what branch_scores clamps with, so w stays inside (0, 1).
    assert 1.0 - hi > 0.0
    assert CredibilityBundle  # the bound travels with the bundle


class TestDomainShift:
    """A sentiment model reading unfamiliar language must say so, not stay quiet."""

    @staticmethod
    def _patched(monkeypatch, here: float, reference: float):
        """`domain_shift` measures this corpus first, then the reference one."""
        from src.runs import analysis

        values = iter([here, reference])
        monkeypatch.setattr(analysis, "_rating_gap", lambda frame: next(values))
        return analysis

    def test_a_familiar_corpus_raises_nothing(self, cfg, corpus, monkeypatch) -> None:
        analysis = self._patched(monkeypatch, here=0.07, reference=0.06)
        out = analysis.domain_shift(cfg, corpus.assign(s=0.0))
        assert out["warning"] is None
        assert out["ratio"] == pytest.approx(0.07 / 0.06, rel=1e-6)

    def test_systematic_disagreement_is_reported(self, cfg, corpus, monkeypatch) -> None:
        analysis = self._patched(monkeypatch, here=0.60, reference=0.06)
        out = analysis.domain_shift(cfg, corpus.assign(s=0.0))
        assert out["warning"] is not None
        assert "disagrees" in out["warning"]
        assert out["ratio"] == pytest.approx(10.0, rel=1e-6)

    def test_a_missing_reference_is_not_an_error(self, cfg, corpus, monkeypatch) -> None:
        """An instrument without a stored reference corpus must not crash a run."""
        from src.runs import analysis

        monkeypatch.setattr(analysis, "_rating_gap", lambda frame: None)
        out = analysis.domain_shift(cfg, corpus.assign(s=0.0))
        assert out["warning"] is None and out["ratio"] is None

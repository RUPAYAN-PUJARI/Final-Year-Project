"""Out-of-fold sentiment for the reference corpus's training rows.

``ling_rating_text_mismatch`` = |normalised rating − s|. If ``s`` on a training
review comes from a sentiment model that was fitted on that same review, the
model has partly memorised its rating, so the mismatch reads artificially low —
0.35% of genuine training reviews disagreed with their stars against about 5%
on unseen reviews. The credibility model then learned "stars and words
disagree" as near-proof of manipulation and flagged ordinary reviews whose text
the sentiment model merely misread.

The fix is cross-fitting, the same discipline the fusion layer already applies
to the tabular branch: every training row is scored by a model that never saw
it, so the feature means the same thing in training as it does in an audit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import get_config
from src.models import sentiment as sm


def _frame(n_reviewers: int = 12, per_reviewer: int = 4) -> pd.DataFrame:
    """Reviews whose text names their reviewer, so a spy can see who a model saw."""
    words = {1: "awful broken refund", 2: "poor disappointing", 3: "okay average fine",
             4: "good tasty nice", 5: "excellent love perfect"}
    rows = []
    for r in range(n_reviewers):
        for k in range(per_reviewer):
            rating = float(1 + (r + k) % 5)
            rows.append({
                "review_id": f"rv{r}_{k}",
                "reviewer_id": f"acct{r}",
                "rating": rating,
                "title": f"acct{r} says",
                "body": f"{words[int(rating)]} snack from acct{r} batch {k}",
            })
    return pd.DataFrame(rows)


@pytest.fixture
def spy(monkeypatch):
    """Records, per model instance, which texts it was fitted on and which it scored."""
    seen: dict[int, dict[str, list[str]]] = {}
    real_fit, real_proba = sm.SentimentModel.fit, sm.SentimentModel.predict_proba

    def fit(self, texts, y, *, seed=42):
        seen.setdefault(id(self), {"fit": [], "scored": []})["fit"] += list(texts)
        return real_fit(self, texts, y, seed=seed)

    def predict_proba(self, texts, batch_size=64):
        seen.setdefault(id(self), {"fit": [], "scored": []})["scored"] += list(texts)
        return real_proba(self, texts, batch_size)

    monkeypatch.setattr(sm.SentimentModel, "fit", fit)
    monkeypatch.setattr(sm.SentimentModel, "predict_proba", predict_proba)
    return seen


def test_no_review_is_scored_by_a_model_that_was_fitted_on_it(spy) -> None:
    frame = _frame()
    sm.out_of_fold_scores(get_config(), frame, folds=4)
    assert len(spy) == 4, "one model per fold"
    for record in spy.values():
        assert record["scored"], "every fold scores its held-out rows"
        assert not set(record["fit"]) & set(record["scored"])


def test_folds_are_reviewer_disjoint(spy) -> None:
    """Reviewer-level memorisation leaks too: a reviewer's other reviews share their wording."""
    frame = _frame()
    sm.out_of_fold_scores(get_config(), frame, folds=4)
    who = lambda texts: {t.split(" says")[0] for t in texts}  # noqa: E731 - the title is "acctN says"
    for record in spy.values():
        assert not who(record["fit"]) & who(record["scored"])


def test_every_row_comes_back_once_in_its_original_order() -> None:
    frame = _frame().sample(frac=1.0, random_state=3).reset_index(drop=True)
    out = sm.out_of_fold_scores(get_config(), frame, folds=4)
    assert out["review_id"].tolist() == frame["review_id"].tolist()
    assert list(out.columns) == ["review_id", "p_negative", "p_neutral", "p_positive", "s"]
    probs = out[["p_negative", "p_neutral", "p_positive"]].to_numpy()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(out["s"], out["p_positive"] - out["p_negative"])
    assert out["s"].between(-1, 1).all()


def test_it_is_deterministic() -> None:
    frame = _frame()
    first = sm.out_of_fold_scores(get_config(), frame, folds=4)
    second = sm.out_of_fold_scores(get_config(), frame, folds=4)
    pd.testing.assert_frame_equal(first, second)


def test_too_few_reviewers_to_cross_fit_is_refused_rather_than_leaked() -> None:
    """Scoring in-sample is exactly the bug; with one reviewer there is no honest option."""
    with pytest.raises(ValueError, match="reviewer"):
        sm.out_of_fold_scores(get_config(), _frame(n_reviewers=1), folds=5)


def test_a_fold_missing_a_class_still_returns_three_probabilities() -> None:
    """Small folds can lack the neutral class; `s` must not silently read the wrong column."""
    # Each phrase three times: the vectorisers keep only terms seen in two (words) and three (characters) texts.
    texts = ["great love", "great love yes", "great love ok", "awful refund", "awful refund no", "awful refund meh"]
    y = np.array([sm.POSITIVE] * 3 + [sm.NEGATIVE] * 3)
    model = sm.SentimentModel(backend="linear").fit(texts, y)
    proba = model.predict_proba(["great love", "awful refund"])
    assert proba.shape == (2, 3)
    np.testing.assert_allclose(proba[:, sm.NEUTRAL], 0.0)
    s = sm.polarity_from_proba(proba)
    assert s[0] > 0 > s[1]

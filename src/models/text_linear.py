"""The linear text backend both text models share.

Sentiment and the credibility text branch each need the same shape: word
n-grams for topic and phrasing, character n-grams for the habits that survive
paraphrasing — punctuation, casing, spacing — and a logistic regression over
the union. They differ only in capacity and regularisation, so those are
arguments rather than a second copy of the pipeline.

This is the fallback path that runs without torch, and on this corpus it is
also the default: see `models.sentiment_backend` in `config/config.yaml`.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def tfidf_logistic(*, max_features: int, C: float, seed: int | None = None) -> Pipeline:
    """Word + character TF-IDF into a logistic regression.

    `max_features` applies to each vectoriser separately. `seed` is passed to
    the classifier so a fit is reproducible; sentiment leaves it None because
    its solver is deterministic on this data.
    """
    return Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                analyzer="word",
                                ngram_range=(1, 2),
                                min_df=2,
                                max_features=max_features,
                                sublinear_tf=True,
                                strip_accents="unicode",
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                min_df=3,
                                max_features=max_features,
                                sublinear_tf=True,
                                lowercase=False,
                            ),
                        ),
                    ]
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=C, max_iter=2000, class_weight="balanced", random_state=seed, n_jobs=-1
                ),
            ),
        ]
    )

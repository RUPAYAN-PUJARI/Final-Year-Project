"""Trust-weighted aggregation: the project's headline output."""

from src.aggregation.scores import (
    AggregateResult,
    aggregate,
    hard_filter_sentiment,
    manipulation_exposure,
    manipulation_index,
    naive_sentiment,
    trust_weighted_sentiment,
)

__all__ = [
    "AggregateResult",
    "aggregate",
    "naive_sentiment",
    "trust_weighted_sentiment",
    "manipulation_index",
    "manipulation_exposure",
    "hard_filter_sentiment",
]

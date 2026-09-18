"""Pydantic v2 response models.

These exist to make the contract explicit and to give the frontend a generated
OpenAPI schema to work against. The store returns plain dicts; FastAPI validates
them against these on the way out, so a shape change breaks a test rather than a
dashboard.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    corpus_loaded: bool
    reviews: int = 0
    products: int = 0
    configuration: str | None = None
    message: str | None = None


class DateRange(BaseModel):
    start: str | None = None
    end: str | None = None


class CorpusOverview(BaseModel):
    reviews: int
    products: int
    reviewers: int
    mean_weight: float | None
    low_credibility_share: float | None
    mean_naive: float | None
    date_range: DateRange
    loaded_at: str | None
    configuration: str


class ProductListItem(BaseModel):
    product_id: str
    category: str | None = None
    review_count: int
    reviewer_count: int
    mean_rating: float | None
    naive: float | None
    trust_weighted: float | None
    manipulation_index: float | None
    manipulation_exposure: float | None
    low_credibility_share: float | None
    first_review: str | None
    last_review: str | None


class Page(BaseModel):
    total: int
    page: int
    page_size: int
    pages: int


class ProductPage(Page):
    items: list[ProductListItem]


class SentimentBlock(BaseModel):
    naive: float | None
    trust_weighted: float | None
    manipulation_index: float | None
    manipulation_exposure: float | None
    hard_filtered: float | None = None
    ci_95: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    confidence: Literal["high", "medium", "low", "none"]
    note: str | None = None


class FlaggedCluster(BaseModel):
    cluster_id: int
    size: int
    mean_weight: float | None
    reason: str
    sample: str | None = None
    review_ids: list[str] = Field(default_factory=list)


class TemporalAnomaly(BaseModel):
    window_start: str | None
    z_score: float | None
    review_count: int
    mean_rating: float | None = None


class HistogramBin(BaseModel):
    bin_start: float
    bin_end: float
    count: int


class RatingBin(BaseModel):
    rating: int
    count: int


class ProductReport(BaseModel):
    product_id: str
    category: str | None = None
    review_count: int
    reviewer_count: int
    mean_rating: float | None
    rating_histogram: list[RatingBin]
    sentiment: SentimentBlock
    weights: list[float]
    weight_histogram: list[HistogramBin]
    weight_stats: dict[str, float | None]
    flagged_clusters: list[FlaggedCluster]
    temporal_anomalies: list[TemporalAnomaly]
    bootstrap: dict[str, Any] | None = None
    date_range: DateRange
    computed_at: str


class ReviewItem(BaseModel):
    review_id: str
    reviewer_ref: str
    rating: float | None
    title: str | None
    body: str
    timestamp: str | None
    verified_purchase: bool | None
    helpful_votes: int
    s: float | None
    w: float | None
    p_manipulated: float | None
    band: Literal["credible", "uncertain", "doubtful", "low"]


class ReviewPage(Page):
    items: list[ReviewItem]


class Contribution(BaseModel):
    feature: str
    value: float
    shap_value: float


class ReasonDetail(BaseModel):
    feature: str
    value: float
    shap_value: float
    text: str
    direction: str


class Explanation(BaseModel):
    review_id: str
    product_id: str | None = None
    rating: float | None = None
    sentiment: float | None = None
    weight: float
    p_manipulated: float
    p_tabular: float
    p_text: float
    summary: str
    reasons: list[str]
    reason_detail: list[ReasonDetail]
    contributions: list[Contribution]
    backend: str
    disclaimer: str


class NetworkNode(BaseModel):
    id: str
    kind: Literal["product", "reviewer"]
    label: str
    focus: bool
    reviews: int
    degree: int
    mean_weight: float | None
    cluster: int


class NetworkEdge(BaseModel):
    source: str
    target: str
    weight: float | None
    rating: float | None


class NetworkCluster(BaseModel):
    cluster_id: int
    size: int


class Network(BaseModel):
    product_id: str
    nodes: list[NetworkNode]
    edges: list[NetworkEdge]
    truncated: bool
    clusters: list[NetworkCluster]


class TimelinePoint(BaseModel):
    date: str | None
    review_count: int
    mean_rating: float | None
    mean_sentiment: float | None
    mean_weight: float | None
    arrival_zscore: float | None
    in_burst: bool


class BurstWindow(BaseModel):
    start: str | None
    z_score: float | None
    review_count: int


class Timeline(BaseModel):
    product_id: str
    points: list[TimelinePoint]
    burst_windows: list[BurstWindow]
    change_points: list[str | None]


class IngestJob(BaseModel):
    job_id: str
    status: Literal["pending", "running", "completed", "failed"]
    filename: str | None = None
    rows_in: int = 0
    rows_accepted: int = 0
    message: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

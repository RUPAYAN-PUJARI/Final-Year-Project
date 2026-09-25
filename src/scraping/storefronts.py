"""Finding a product by name across review APIs, and pulling its reviews.

The three storefronts this ships with all expose their reviews as JSON, and all
three disagree about how. One calls the page size `page_size`, the next `limit`,
the third `per_page`; one filters by product name, the others by product id; the
review body is `text`, `review_body`, or `text` again, and the reviewer is
`username` or `user_name`. None of that is interesting enough to justify three
near-identical classes, so a :class:`Dialect` states the differences as data and
one engine walks all of them.

What a storefront gives us that a public dataset usually cannot is a **reviewer
id and a timestamp on every row**, which means the behavioural, temporal and
relational families are all computable. SPEC_v3 §2.1 notes those are the two
strongest families and the ones most public corpora lack.

Nothing in the analysis pipeline imports this. A search writes a stored corpus
and every later step reads that copy, so a site that goes down, changes shape,
or answers differently tomorrow cannot alter a result already taken.
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

from src.logging_conf import get_logger
from src.scraping.http import HttpClient, HttpError

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# What one site's API looks like
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dialect:
    """How one storefront spells things.

    `fields` maps a contract column to the key the site uses for it. A column
    absent from the map stays absent on the row, because a field the site does
    not carry must not be invented — the capability system has to be able to
    refuse a family rather than compute it on filler (SPEC_v3 §2.1).
    """

    name: str
    #: Endpoint returning the product list, if the site has one.
    products_path: str | None
    #: Key holding the product array, or None when the response *is* the array.
    products_key: str | None
    #: StoreProduct fields: (id, display name, review count or None).
    product_id_field: str
    product_name_field: str
    product_count_field: str | None

    reviews_path: str
    reviews_key: str
    page_param: str
    size_param: str
    max_page_size: int
    #: Query parameter that narrows reviews to one product, and which product
    #: attribute to send in it.
    product_param: str
    product_param_source: str  # 'id' | 'name'
    fields: dict[str, str]
    #: Key holding the total, when the site reports one. Absent means the walk
    #: stops on the first short or empty page instead.
    total_key: str | None = None
    #: Sites with no product endpoint are indexed by reading the review feed
    #: and then filling the gaps; see `_index_by_sampling`.
    id_template: str | None = None
    id_range: tuple[int, int] | None = None


#: Keys are the `dialect` field of a storefront in config.yaml.
DIALECTS: dict[str, Dialect] = {
    "novacart": Dialect(
        name="novacart",
        products_path="/products",
        products_key="products",
        product_id_field="slug",
        product_name_field="name",
        product_count_field="reviewCount",
        reviews_path="/reviews",
        reviews_key="reviews",
        page_param="page",
        size_param="page_size",
        max_page_size=200,
        product_param="product",
        product_param_source="name",
        total_key="total",
        fields={
            "review_id": "id",
            "reviewer_id": "username",
            "rating": "rating",
            "title": "title",
            "body": "text",
            "timestamp": "date",
            "verified_purchase": "didPurchase",
            "helpful_votes": "numHelpful",
            "product_category": "primaryCategory",
        },
    ),
    "marketplace": Dialect(
        name="marketplace",
        products_path=None,  # no catalogue endpoint; indexed from the feed
        products_key=None,
        product_id_field="product_id",
        product_name_field="product_name",
        product_count_field=None,
        reviews_path="/reviews",
        reviews_key="data",
        page_param="page",
        size_param="limit",
        max_page_size=100,
        product_param="product_id",
        product_param_source="id",
        total_key="total_records",
        id_template="PROD-{:04d}",
        id_range=(1, 500),
        fields={
            "review_id": "id",
            "reviewer_id": "user_id",
            "rating": "rating",
            "title": "review_title",
            "body": "review_body",
            "timestamp": "created_at",
            "verified_purchase": "verified_purchase",
            "helpful_votes": "helpful_votes",
            "product_category": "product_category",
        },
    ),
    "circuitloop": Dialect(
        name="circuitloop",
        products_path="/products",
        products_key=None,  # the response is the array itself
        product_id_field="product_id",
        product_name_field="name",
        product_count_field="review_count",
        reviews_path="/reviews",
        reviews_key="reviews",
        page_param="page",
        size_param="per_page",
        max_page_size=100,
        product_param="product",
        product_param_source="id",
        total_key=None,  # no total; the walk stops on a short page
        fields={
            "review_id": "id",
            "reviewer_id": "username",
            "rating": "rating",
            "title": "title",
            "body": "text",
            "timestamp": "date",
            "verified_purchase": "did_purchase",
            "helpful_votes": "num_helpful",
            "product_category": "category",
        },
    ),
}


@dataclass(frozen=True)
class StoreProduct:
    """One product on one storefront."""

    site_id: str
    site_name: str
    product_id: str
    name: str
    review_count: int | None = None
    brand: str = ""
    category: str = ""

    @property
    def key(self) -> str:
        return f"{self.site_id}:{self.product_id}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "site_name": self.site_name,
            "product_id": self.product_id,
            "name": self.name,
            "review_count": self.review_count,
            "brand": self.brand,
            "category": self.category,
            "key": self.key,
        }


@dataclass
class SearchHit:
    product: StoreProduct
    score: float

    def as_dict(self) -> dict[str, Any]:
        return {**self.product.as_dict(), "score": round(self.score, 4)}


@dataclass
class SiteOutcome:
    """What one site contributed, including when it contributed nothing.

    A site that timed out and a site with no matching product are different
    facts, and a search that quietly conflated them would let a dead host look
    like an honest empty result.
    """

    site_id: str
    site_name: str
    products_seen: int = 0
    matches: int = 0
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "site_id": self.site_id,
            "site_name": self.site_name,
            "products_seen": self.products_seen,
            "matches": self.matches,
            "error": self.error,
        }


@dataclass
class SearchResult:
    query: str
    hits: list[SearchHit] = field(default_factory=list)
    sites: list[SiteOutcome] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "hits": [h.as_dict() for h in self.hits],
            "sites": [s.as_dict() for s in self.sites],
        }


# ---------------------------------------------------------------------------
# Matching a typed name against a catalogue
# ---------------------------------------------------------------------------

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text or "").casefold()
    return _WORD.findall(folded)


#: Below this a query word is treated as a stub rather than a word, so "mo"
#: cannot drag in every monitor.
MIN_STEM = 4


def _matches_a_word(token: str, words: list[str]) -> bool:
    """Whether a query word matches any catalogue word, plurals included.

    Nobody types "monitors" when looking for a monitor, and a category reading
    "Monitors" should still answer "monitor". A full stemmer would be a
    dependency and a black box for the sake of a trailing s; a prefix test in
    either direction covers the plural, the possessive and most abbreviations,
    and stays explainable when someone asks why a result ranked where it did.
    """
    for word in words:
        if token == word:
            return True
        longer, shorter = (token, word) if len(token) > len(word) else (word, token)
        if len(shorter) >= MIN_STEM and longer.startswith(shorter) and len(longer) - len(shorter) <= 2:
            return True
    return False


def match_score(query: str, product: StoreProduct) -> float:
    """How well a product answers a typed query, in [0, 1].

    Deliberately simple and explainable: a phrase hit beats scattered word
    hits, every query word must appear somewhere, and a shorter name wins ties
    so "PowerBank 20K" outranks "PowerBank 20K Travel Bundle Case". A fuzzy
    matcher would score more things, but a search that cannot say why it
    ranked something is a poor instrument, and this one can.
    """
    q_tokens = _tokens(query)
    if not q_tokens:
        return 0.0

    haystack = " ".join(_tokens(f"{product.name} {product.brand} {product.category}"))
    name = " ".join(_tokens(product.name))
    if not haystack:
        return 0.0

    phrase = " ".join(q_tokens)
    if phrase == name:
        return 1.0

    words = haystack.split()
    hit = sum(1 for token in q_tokens if _matches_a_word(token, words))
    partial = sum(
        1 for token in q_tokens if not _matches_a_word(token, words) and token in haystack
    )
    covered = (hit + 0.5 * partial) / len(q_tokens)
    if covered < 1.0 and hit == 0:
        return 0.0

    score = 0.55 * covered
    if phrase in name:
        score += 0.35
    elif phrase in haystack:
        score += 0.2
    if name.startswith(phrase):
        score += 0.05
    # Prefer the tighter name when two products both contain the phrase.
    score += 0.05 * min(1.0, len(phrase) / max(len(name), 1))
    return min(score, 0.999)


# ---------------------------------------------------------------------------
# Talking to a storefront
# ---------------------------------------------------------------------------


def _url(base: str, path: str, params: dict[str, Any] | None = None) -> str:
    from urllib.parse import quote

    url = f"{base.rstrip('/')}{path}"
    if params:
        pairs = [f"{k}={quote(str(v), safe='')}" for k, v in params.items() if v is not None]
        if pairs:
            url = f"{url}?{'&'.join(pairs)}"
    return url


def _rows_of(payload: Any, key: str | None) -> list[dict]:
    """The array of records, whether it is nested under a key or is the body."""
    if key is None:
        return payload if isinstance(payload, list) else []
    if isinstance(payload, dict):
        value = payload.get(key)
        return value if isinstance(value, list) else []
    return []


def catalogue(
    client: HttpClient,
    *,
    site_id: str,
    site_name: str,
    base_url: str,
    dialect: Dialect,
    cache_dir: Path | None = None,
    refresh: bool = False,
    delay: float = 0.0,
) -> list[StoreProduct]:
    """Every product a storefront sells, read once and cached.

    Cached because a search hits every configured site and a catalogue does not
    change between two searches a minute apart. The cache is a plain JSON file
    so it can be deleted without ceremony when a site does change.
    """
    cache_path = None if cache_dir is None else Path(cache_dir) / f"{site_id}.json"
    if cache_path and cache_path.exists() and not refresh:
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            # `as_dict` carries the derived `key` too, and older caches may hold
            # fields since renamed, so read only what the dataclass declares.
            allowed = {f.name for f in dataclasses.fields(StoreProduct)}
            return [StoreProduct(**{k: v for k, v in p.items() if k in allowed}) for p in raw["products"]]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:  # pragma: no cover
            log.warning("storefront %s: unreadable catalogue cache (%s); refetching", site_id, exc)

    if dialect.products_path:
        products = _index_from_endpoint(client, site_id, site_name, base_url, dialect)
    else:
        products = _index_by_sampling(client, site_id, site_name, base_url, dialect, delay=delay)

    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "site_id": site_id,
                    "fetched_at": pd.Timestamp.utcnow().isoformat(),
                    "products": [p.as_dict() for p in products],
                },
                indent=1,
            ),
            encoding="utf-8",
        )
    return products


def _product_from(row: dict, dialect: Dialect, site_id: str, site_name: str) -> StoreProduct | None:
    product_id = row.get(dialect.product_id_field)
    name = row.get(dialect.product_name_field)
    if not product_id or not name:
        return None
    count = row.get(dialect.product_count_field) if dialect.product_count_field else None
    return StoreProduct(
        site_id=site_id,
        site_name=site_name,
        product_id=str(product_id),
        name=str(name),
        review_count=int(count) if isinstance(count, (int, float)) else None,
        brand=str(row.get("brand") or ""),
        # The specific category first: a site that sends both "Monitors" and
        # "Computers" is more searchable by the former, and taking the broad
        # one made every monitor invisible to a search for "monitor".
        category=str(
            row.get("category")
            or row.get("categories")
            or row.get("primary_category")
            or row.get("primaryCategories")
            or ""
        ),
    )


def _index_from_endpoint(
    client: HttpClient, site_id: str, site_name: str, base_url: str, dialect: Dialect
) -> list[StoreProduct]:
    payload = client.get_json(_url(base_url, dialect.products_path or ""))
    rows = _rows_of(payload, dialect.products_key)
    products = [_product_from(r, dialect, site_id, site_name) for r in rows]
    found = [p for p in products if p is not None]
    log.info("storefront %s: %d products from %s", site_id, len(found), dialect.products_path)
    return found


def _index_by_sampling(
    client: HttpClient,
    site_id: str,
    site_name: str,
    base_url: str,
    dialect: Dialect,
    *,
    max_pages: int = 30,
    delay: float = 0.0,
) -> list[StoreProduct]:
    """Index a site that has no product endpoint.

    Read the review feed until the rate of new products dies away, then, since
    the id space is a known contiguous range, ask directly for whichever ids
    were never seen. Sampling alone would leave a rarely-reviewed product
    invisible and the search would wrongly report it absent; probing alone
    would cost one request per product. Together they cost a few dozen.
    """
    found: dict[str, StoreProduct] = {}
    for page in range(1, max_pages + 1):
        url = _url(
            base_url,
            dialect.reviews_path,
            {dialect.size_param: dialect.max_page_size, dialect.page_param: page},
        )
        rows = _rows_of(client.get_json(url), dialect.reviews_key)
        if not rows:
            break
        before = len(found)
        for row in rows:
            product = _product_from(row, dialect, site_id, site_name)
            if product and product.product_id not in found:
                found[product.product_id] = product
        if page >= 5 and len(found) == before:
            break  # the feed has stopped showing us anything new
        if delay:
            time.sleep(delay)

    if dialect.id_template and dialect.id_range:
        low, high = dialect.id_range
        missing = [
            dialect.id_template.format(n)
            for n in range(low, high + 1)
            if dialect.id_template.format(n) not in found
        ]
        log.info("storefront %s: %d products sampled, probing %d gaps", site_id, len(found), len(missing))
        for product_id in missing:
            url = _url(
                base_url,
                dialect.reviews_path,
                {dialect.product_param: product_id, dialect.size_param: 1},
            )
            try:
                rows = _rows_of(client.get_json(url), dialect.reviews_key)
            except HttpError as exc:  # pragma: no cover - a gap probe may 404
                log.debug("storefront %s: probe %s failed (%s)", site_id, product_id, exc)
                continue
            if rows:
                product = _product_from(rows[0], dialect, site_id, site_name)
                if product:
                    found[product.product_id] = product
            if delay:
                time.sleep(delay)

    return sorted(found.values(), key=lambda p: p.product_id)


def fetch_reviews(
    client: HttpClient,
    product: StoreProduct,
    *,
    base_url: str,
    dialect: Dialect,
    limit: int,
    delay: float = 0.0,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> list[dict]:
    """Every review for one product, up to `limit`.

    Stops on a short page, an empty page, a repeated page, or the site's own
    reported total — whichever comes first. The repeat check matters: a site
    that ignores `page` would otherwise serve page one forever.
    """
    selector = product.product_id if dialect.product_param_source == "id" else product.name
    size = min(dialect.max_page_size, max(1, limit))
    collected: list[dict] = []
    seen_ids: set[str] = set()
    total: int | None = None

    page = 1
    while len(collected) < limit:
        url = _url(
            base_url,
            dialect.reviews_path,
            {
                dialect.product_param: selector,
                dialect.size_param: size,
                dialect.page_param: page,
            },
        )
        payload = client.get_json(url)
        rows = _rows_of(payload, dialect.reviews_key)
        if total is None and dialect.total_key and isinstance(payload, dict):
            reported = payload.get(dialect.total_key)
            total = int(reported) if isinstance(reported, (int, float)) else None

        if not rows:
            break

        fresh = 0
        for row in rows:
            identifier = str(row.get(dialect.fields.get("review_id", "id"), ""))
            if identifier and identifier in seen_ids:
                continue
            seen_ids.add(identifier)
            collected.append(row)
            fresh += 1
            if len(collected) >= limit:
                break

        if on_progress:
            on_progress(len(collected), total)
        if fresh == 0:
            break  # the site is repeating itself; stop rather than loop
        if len(rows) < size:
            break  # a short page is the last page
        if total is not None and len(collected) >= total:
            break
        page += 1
        if delay:
            time.sleep(delay)

    return collected


# ---------------------------------------------------------------------------
# Onto the review contract
# ---------------------------------------------------------------------------

_CONTRACT = [
    "review_id", "product_id", "reviewer_id", "rating", "title", "body", "timestamp",
    "verified_purchase", "helpful_votes", "product_category", "source", "is_synthetic",
    "label_weak",
]


def _as_bool(value: Any) -> bool | None:
    """`1`, `true`, `"yes"` all mean verified; anything unrecognised stays None."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().casefold()
    if text in {"true", "yes", "y", "1"}:
        return True
    if text in {"false", "no", "n", "0"}:
        return False
    return None


def reviews_to_contract(product: StoreProduct, rows: Iterable[dict], dialect: Dialect) -> pd.DataFrame:
    """Map a storefront's reviews onto the §5 contract.

    Ids are namespaced by site and product so two storefronts that both number
    their reviews from one cannot collide when a corpus draws on both. Fields
    the site does not carry are left null rather than filled, so the capability
    system can refuse a family instead of computing it on invented values.
    """
    fields = dialect.fields
    records = []
    for row in rows:
        body = str(row.get(fields.get("body", ""), "") or "").strip()
        if not body:
            continue
        raw_id = str(row.get(fields.get("review_id", "id"), "") or len(records))
        rating = row.get(fields.get("rating", ""))
        helpful = row.get(fields.get("helpful_votes", ""))
        records.append(
            {
                "review_id": f"{product.site_id}-{product.product_id}-{raw_id}",
                "product_id": f"{product.site_id}:{product.product_id}",
                # Namespaced too: the same username on two sites is not
                # evidence of one person, and merging them would invent a
                # cross-site reviewer that does not exist.
                "reviewer_id": _namespaced_reviewer(product.site_id, row.get(fields.get("reviewer_id", ""))),
                "rating": _as_float(rating),
                "title": _as_text(row.get(fields.get("title", ""))),
                "body": body,
                "timestamp": _as_text(row.get(fields.get("timestamp", ""))),
                "verified_purchase": _as_bool(row.get(fields.get("verified_purchase", ""))),
                "helpful_votes": int(helpful) if isinstance(helpful, (int, float)) else None,
                "product_category": _as_text(row.get(fields.get("product_category", ""))) or product.category or None,
                "source": product.site_id,
                "is_synthetic": False,
                "label_weak": None,
            }
        )
    frame = pd.DataFrame(records, columns=_CONTRACT)
    return frame


def _namespaced_reviewer(site_id: str, value: Any) -> str | None:
    text = _as_text(value)
    return f"{site_id}:{text}" if text else None


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _as_float(value: Any) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Searching every configured storefront
# ---------------------------------------------------------------------------


def dialect_for(name: str) -> Dialect:
    try:
        return DIALECTS[name]
    except KeyError:
        raise ValueError(
            f"unknown storefront dialect {name!r}; known dialects: {sorted(DIALECTS)}"
        ) from None


def catalogue_cache_dir(cfg) -> Path:
    return Path(cfg.paths.cache) / "storefronts"


def load_catalogue(cfg, site, client: HttpClient, *, refresh: bool = False) -> list[StoreProduct]:
    """One storefront's products, cached under `data/cache/storefronts/`."""
    return catalogue(
        client,
        site_id=site.id,
        site_name=site.name,
        base_url=site.url,
        dialect=dialect_for(site.dialect),
        cache_dir=catalogue_cache_dir(cfg),
        refresh=refresh,
        delay=cfg.scraping.delay,
    )


def search(
    cfg,
    query: str,
    *,
    client: HttpClient | None = None,
    limit: int = 20,
    min_score: float = 0.3,
    refresh: bool = False,
    on_site: Callable[[str], None] | None = None,
) -> SearchResult:
    """Look a product name up across every enabled storefront.

    One site being down must not sink the search: its failure is recorded
    against that site and the others still answer. A silent drop would make a
    dead host indistinguishable from a site that simply does not stock the
    product, and the user would draw the wrong conclusion about both.
    """
    from src.scraping.ingest import default_client

    client = client or default_client(timeout=cfg.scraping.timeout)
    result = SearchResult(query=query)

    for site in cfg.scraping.active_storefronts:
        outcome = SiteOutcome(site_id=site.id, site_name=site.name)
        if on_site:
            on_site(site.name)
        try:
            products = load_catalogue(cfg, site, client, refresh=refresh)
        except (HttpError, ValueError, OSError) as exc:
            outcome.error = f"{type(exc).__name__}: {exc}"
            log.warning("storefront %s unreachable: %s", site.id, exc)
            result.sites.append(outcome)
            continue

        outcome.products_seen = len(products)
        for product in products:
            score = match_score(query, product)
            if score >= min_score:
                result.hits.append(SearchHit(product=product, score=score))
                outcome.matches += 1
        result.sites.append(outcome)

    result.hits.sort(key=lambda h: (-h.score, -(h.product.review_count or 0), h.product.name))
    result.hits = interleave_by_site(result.hits, limit=limit)
    return result


def interleave_by_site(hits: list[SearchHit], *, limit: int) -> list[SearchHit]:
    """Take the best from each site in turn, best-scoring site first.

    A plain score sort lets one storefront fill the whole list — a site whose
    generated names happen to contain the query word can outscore the other
    sites' actual products and push them past the cut. The point of searching
    across storefronts is seeing what each one has, so each gets its best match
    in before any site gets its second.

    Order within a site is untouched, and the single-site case is exactly a
    score sort, so nothing is reordered that did not need to be.
    """
    if not hits:
        return []

    by_site: dict[str, list[SearchHit]] = {}
    for hit in hits:  # `hits` arrives in score order, so each list is too
        by_site.setdefault(hit.product.site_id, []).append(hit)

    # Sites ranked by their own best hit, so the strongest match is still first.
    queues = sorted(by_site.values(), key=lambda q: -q[0].score)
    taken: list[SearchHit] = []
    round_index = 0
    while len(taken) < limit and any(len(q) > round_index for q in queues):
        for queue in queues:
            if len(queue) > round_index:
                taken.append(queue[round_index])
                if len(taken) == limit:
                    return taken
        round_index += 1
    return taken

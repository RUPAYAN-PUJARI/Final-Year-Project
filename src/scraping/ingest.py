"""Turn scraped pages into reviews that meet the §5 contract.

This is the join between :mod:`src.scraping` — which knows how to fetch and
parse HTML — and :mod:`src.datasets`, which knows what a review has to look
like before it can be audited.

**Nothing in the analysis pipeline depends on this.** BUILD_SPEC §12.4 allows an
optional scraper so long as nothing requires it, and that is the arrangement
here: a scrape produces a stored corpus, registered exactly like an uploaded
CSV, and every later step reads the stored copy. A site that blocks the scraper,
changes its markup, or disappears cannot break an audit that has already run,
and cannot break the demo.

What a scraped corpus can support is decided by what the pages actually carry.
Review markup rarely includes a date, so the temporal family is usually
unavailable; where an author is named the behavioural family becomes possible.
That is inferred from the rows, never assumed — the same rule as every other
adapter (SPEC_v3 §2.1).
"""

from __future__ import annotations

import hashlib
import pathlib
import time
from dataclasses import dataclass, field
from typing import Callable
from urllib.parse import urlparse

import pandas as pd

from src.logging_conf import get_logger
from src.scraping.crawl import Paginator, rel_next
from src.scraping.extract import ScrapedReview, extract_reviews
from src.scraping.http import HttpClient, HttpError
from src.scraping.robots import USER_AGENT, RobotsPolicy

log = get_logger(__name__)

#: Seconds between requests when the site asks for nothing in particular.
DEFAULT_DELAY = 1.0
DEFAULT_MAX_PAGES = 25
#: Sent on every request. It names the project and how to stop it, and it is
#: the same agent string `robots.py` evaluates robots.txt against — announcing
#: one name and obeying another's rules would make the politeness a pretence.
DEFAULT_UA = f"{USER_AGENT}/1.0 (+academic project; honours robots.txt)"
#: A scrape crosses the network, so it gets a longer budget than a local call.
DEFAULT_TIMEOUT = 30.0


def default_client(timeout: float = DEFAULT_TIMEOUT) -> HttpClient:
    """The client used when a caller does not inject one.

    Kept as a named function rather than inlined so the default path is
    reachable from a test without opening a socket — it was once broken
    precisely because every test injected its own transport.
    """
    from src.scraping.http import RequestsTransport

    return HttpClient(RequestsTransport(DEFAULT_UA), timeout=timeout)


@dataclass
class ScrapeReport:
    """What the scrape did, in enough detail to put in a report."""

    start_url: str
    pages_fetched: int = 0
    reviews_found: int = 0
    pages_blocked: int = 0
    pages_failed: int = 0
    stop_reason: str = "finished"
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "start_url": self.start_url,
            "pages_fetched": self.pages_fetched,
            "reviews_found": self.reviews_found,
            "pages_blocked": self.pages_blocked,
            "pages_failed": self.pages_failed,
            "stop_reason": self.stop_reason,
            "notes": list(self.notes),
        }


def _review_id(url: str, index: int, body: str) -> str:
    """Stable across re-scrapes: the same review keeps the same id."""
    digest = hashlib.blake2b(f"{url}|{index}|{body}".encode(), digest_size=6).hexdigest()
    return f"scr_{digest}"


def _product_id(url: str) -> str:
    """The page a review was found on, minus the paging parameters."""
    parts = urlparse(url)
    path = parts.path.rstrip("/") or "/"
    return f"{parts.netloc}{path}"


def to_contract(reviews: list[tuple[str, ScrapedReview]], source: str = "scraped") -> pd.DataFrame:
    """Map scraped reviews onto the review contract.

    Fields the markup does not carry are left absent rather than invented: a
    missing date stays missing, so the capability system can refuse the
    temporal family instead of computing it on zeros.
    """
    rows = []
    for index, (url, review) in enumerate(reviews):
        body = (review.body or "").strip()
        if not body:
            continue
        rating = review.rating
        if rating is not None and review.best_rating and review.best_rating != 5:
            # A site scoring out of 10 (or 100) still has to land on 1-5.
            rating = 1.0 + (float(rating) / float(review.best_rating)) * 4.0
        rows.append(
            {
                "review_id": _review_id(url, index, body),
                "product_id": _product_id(url),
                "reviewer_id": (review.author or "").strip() or None,
                "rating": None if rating is None else float(rating),
                "title": None,
                "body": body,
                "timestamp": None,
                "verified_purchase": None,
                "helpful_votes": None,
                "product_category": None,
                "source": source,
                "is_synthetic": False,
                "label_weak": None,
            }
        )
    return pd.DataFrame(rows)


def scrape_reviews(
    start_url: str,
    *,
    client: HttpClient,
    max_pages: int = DEFAULT_MAX_PAGES,
    delay: float = DEFAULT_DELAY,
    next_url: Callable[[object, str, int], str | None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    robots: RobotsPolicy | None = None,
) -> tuple[pd.DataFrame, ScrapeReport]:
    """Walk a paginated review listing and return its reviews and a report.

    Politeness is not optional: robots.txt is consulted before each page and
    the site's own crawl delay is respected where it states one.
    """
    policy = robots if robots is not None else RobotsPolicy(client)
    report = ScrapeReport(start_url=start_url)
    collected: list[tuple[str, ScrapedReview]] = []

    def extract(payload: object, url: str) -> list[ScrapedReview]:
        if not policy.allowed(url):
            report.pages_blocked += 1
            report.notes.append(f"robots.txt disallows {url}")
            log.warning("scrape: robots.txt disallows %s; skipping", url)
            return []
        html = payload if isinstance(payload, str) else str(payload)
        found = extract_reviews(html)
        collected.extend((url, review) for review in found)
        report.pages_fetched += 1
        wait = policy.crawl_delay(url, delay)
        if wait:
            sleep(wait)
        return found

    paginator = Paginator(client, max_pages=max_pages, key=lambda r: (r.author, r.body))
    try:
        result = paginator.walk(start_url, extract, next_url or rel_next)
        report.stop_reason = getattr(result.stop_reason, "value", str(result.stop_reason))
    except HttpError as exc:
        report.pages_failed += 1
        report.stop_reason = f"fetch failed: {type(exc).__name__}"
        report.notes.append(str(exc))
        log.warning("scrape: stopped after a fetch failure: %s", exc)

    frame = to_contract(collected)
    report.reviews_found = len(frame)
    log.info(
        "scrape: %d reviews from %d pages of %s (%s)",
        report.reviews_found, report.pages_fetched, start_url, report.stop_reason,
    )
    return frame, report


def scrape_to_dataset(
    cfg,
    start_url: str,
    *,
    display_name: str,
    licence: str,
    licence_source: str,
    max_pages: int = DEFAULT_MAX_PAGES,
    delay: float = DEFAULT_DELAY,
    client: HttpClient | None = None,
    next_url: Callable[[object, str, int], str | None] | None = None,
) -> tuple[object, ScrapeReport]:
    """Scrape a listing and register the result as a dataset.

    The scrape is written to a CSV and registered through the same path an
    uploaded file takes, so everything downstream — capability inference,
    the parquet cache, runs, the audit — treats it as an ordinary stored
    corpus and never reaches for the network again. Re-running an audit of a
    scraped corpus reads the copy, which is what makes the result reproducible
    after the site has changed.

    Scraped reviews are somebody else's words, so the terms they are held under
    are required, exactly as for any third-party corpus (SPEC_v3 §3.2).
    """
    import csv as _csv
    import tempfile

    from src.datasets.adapters.user_upload import THIRD_PARTY, register

    client = client or default_client()
    frame, report = scrape_reviews(
        start_url, client=client, max_pages=max_pages, delay=delay, next_url=next_url
    )
    if frame.empty:
        raise ValueError(
            f"no reviews found at {start_url} ({report.stop_reason}). "
            "Check the page carries review markup, or point at the review listing itself."
        )

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "scraped.csv"
        frame.to_csv(path, index=False, quoting=_csv.QUOTE_MINIMAL)
        entry = register(
            cfg,
            path,
            display_name=display_name,
            provenance=THIRD_PARTY,
            licence=licence,
            licence_source=licence_source,
            citation=f"Scraped from {start_url}",
        )
    log.info("scrape registered as %s", entry.id)
    return entry, report


# ---------------------------------------------------------------------------
# Storefront product -> stored corpus
# ---------------------------------------------------------------------------


@dataclass
class ProductScrapeReport:
    """What a product search actually pulled, per site."""

    query: str
    reviews_found: int = 0
    products: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "query": self.query,
            "reviews_found": self.reviews_found,
            "products": self.products,
            "notes": self.notes,
            # Named as the URL scrape names them so one panel can render both.
            "pages_fetched": len(self.products),
            "pages_blocked": 0,
            "pages_failed": sum(1 for p in self.products if p.get("error")),
            "stop_reason": "finished",
            "start_url": "",
        }


def product_to_dataset(
    cfg,
    selections: list[dict],
    *,
    query: str = "",
    display_name: str = "",
    max_reviews: int | None = None,
    client: "HttpClient | None" = None,
    on_progress: Callable[[str, int], None] | None = None,
) -> tuple[object, ProductScrapeReport]:
    """Pull the selected products' reviews and register them as one corpus.

    Each selection is `{"site_id": ..., "product_id": ...}`. Several may be
    given: a shopper thinks of "this product", not "this product on this site",
    and the reviews for one thing scattered across three storefronts are one
    corpus worth auditing.

    Rows keep their origin. `source` holds the site id, and both review and
    reviewer ids are namespaced by site, so combining storefronts cannot invent
    a reviewer who posted in two places or collide two sites' review numbering.
    """
    import csv as _csv
    import tempfile

    from src.datasets.adapters.user_upload import THIRD_PARTY, register
    from src.scraping import storefronts as sf

    if not selections:
        raise ValueError("no products selected")

    client = client or default_client(timeout=cfg.scraping.timeout)
    cap = max_reviews or cfg.scraping.max_reviews_per_product
    report = ProductScrapeReport(query=query)
    frames: list[pd.DataFrame] = []
    licences: list[str] = []

    for selection in selections:
        site = cfg.scraping.storefront(selection["site_id"])
        if site is None:
            report.notes.append(f"no storefront configured with id {selection['site_id']!r}")
            continue
        dialect = sf.dialect_for(site.dialect)

        product = _find_product(cfg, site, client, selection["product_id"])
        if product is None:
            report.products.append(
                {"site_id": site.id, "site_name": site.name,
                 "product_id": selection["product_id"], "name": selection["product_id"],
                 "reviews": 0, "error": "product not found in that storefront's catalogue"}
            )
            continue

        if on_progress:
            on_progress(f"{site.name}: {product.name}", report.reviews_found)
        try:
            raw = sf.fetch_reviews(
                client, product, base_url=site.url, dialect=dialect, limit=cap,
                delay=cfg.scraping.delay,
                on_progress=(
                    lambda got, total, p=product, s=site: on_progress(
                        f"{s.name}: {p.name}", report.reviews_found + got
                    )
                ) if on_progress else None,
            )
        except HttpError as exc:
            report.products.append(
                {"site_id": site.id, "site_name": site.name, "product_id": product.product_id,
                 "name": product.name, "reviews": 0, "error": f"{type(exc).__name__}: {exc}"}
            )
            report.notes.append(f"{site.name} failed: {exc}")
            continue

        frame = sf.reviews_to_contract(product, raw, dialect)
        frames.append(frame)
        report.reviews_found += len(frame)
        report.products.append(
            {"site_id": site.id, "site_name": site.name, "product_id": product.product_id,
             "name": product.name, "reviews": len(frame), "error": None}
        )
        if site.licence:
            licences.append(f"{site.name}: {site.licence}")

    if not frames or all(f.empty for f in frames):
        raise ValueError(
            f"no reviews found for {query or 'that selection'}. "
            + (report.notes[0] if report.notes else "The storefronts returned nothing for it.")
        )

    combined = pd.concat(frames, ignore_index=True)
    if combined["review_id"].duplicated().any():  # pragma: no cover - ids are namespaced
        combined = combined.drop_duplicates(subset="review_id", keep="first")

    sites = sorted({p["site_name"] for p in report.products if not p.get("error")})
    if len(sites) > 1:
        report.notes.append(
            f"Reviews combined from {len(sites)} storefronts ({', '.join(sites)}). "
            "Each row records which one it came from."
        )

    name = display_name or (query.strip() or "StoreProduct") + f" ({', '.join(sites)})"
    citation = "; ".join(
        f"{p['site_name']} — {p['name']} ({p['reviews']} reviews) at {cfg.scraping.storefront(p['site_id']).url}"
        for p in report.products if not p.get("error")
    )

    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "storefront.csv"
        combined.to_csv(path, index=False, quoting=_csv.QUOTE_MINIMAL)
        entry = register(
            cfg,
            path,
            display_name=name,
            provenance=THIRD_PARTY,
            licence=" | ".join(dict.fromkeys(licences)) or "Synthetic demo storefront",
            licence_source="config/config.yaml: scraping.storefronts",
            citation=f"Searched for {query!r}. {citation}",
        )
    log.info("product scrape registered as %s (%d reviews)", entry.id, report.reviews_found)
    return entry, report


def _find_product(cfg, site, client, product_id: str):
    """Look one product up in a storefront's cached catalogue."""
    from src.scraping import storefronts as sf

    for product in sf.load_catalogue(cfg, site, client):
        if product.product_id == product_id:
            return product
    return None

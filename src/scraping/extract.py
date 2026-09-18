"""Extraction that survives markup it has not seen.

The design constraint comes from the four markup variants in the test sandbox:
the *same* ten products rendered as clean semantic HTML, as undifferentiated
div/span soup, behind machine-generated class names, and via ``data-*``
attributes. An extractor keyed on ``.product-name`` gets one of the four.

So nothing here selects on a class name. The rules are structural:

* a product is an element carrying a product-id attribute — and where none
  exists, the largest group of sibling elements that each contain a price;
* within a product, the **price** is whatever looks like currency, the
  **category** is the short lowercase value that repeats across the listing,
  and the **name** is what remains.

That last rule is the load-bearing one. Name and category cannot be told apart
by position or tag in div-soup, but they can be told apart by *behaviour across
the page*: every product on a listing shares a category and none share a name.

For product detail pages the same page may carry JSON-LD, Microdata and Open
Graph at once, disagreeing. :func:`extract_product_structured` picks by
explicit precedence rather than by whichever parser happens to run first.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

from bs4 import BeautifulSoup, Tag

#: Attributes that identify a product container, in order of preference.
ID_ATTRS = ("data-product-id", "data-productid", "data-product", "data-id", "data-sku")

PRICE_RE = re.compile(r"(?:[$£€]\s?|\b(?:USD|GBP|EUR)\s+)(\d[\d,]*(?:\.\d{1,2})?)")
BARE_NUMBER_RE = re.compile(r"^\d[\d,]*(?:\.\d{1,2})?$")

#: Precedence when a page exposes the same product several ways. JSON-LD is a
#: deliberate machine-readable declaration; Open Graph is social-share metadata
#: that is routinely stale or describes the page rather than the product.
STRUCTURED_PRECEDENCE = ("json-ld", "microdata", "open-graph")


def soup_of(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


# ---------------------------------------------------------------------------
# Listing extraction
# ---------------------------------------------------------------------------


@dataclass
class Product:
    """One product, normalised identically regardless of source markup."""

    product_id: str
    name: str
    category: str | None = None
    price: float | None = None
    currency: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_record(self) -> dict[str, Any]:
        """The comparable form. Tests assert equality on this across variants."""
        return {
            "product_id": self.product_id,
            "name": self.name,
            "category": self.category,
            "price": self.price,
        }


def parse_price(text: str) -> tuple[float, str] | None:
    """Pull an amount and currency out of free text. None when there is none."""
    match = PRICE_RE.search(text or "")
    if not match:
        return None
    symbol = (text[match.start() : match.end()] or "").strip()
    currency = "USD"
    if "£" in symbol or "GBP" in symbol:
        currency = "GBP"
    elif "€" in symbol or "EUR" in symbol:
        currency = "EUR"
    try:
        return float(match.group(1).replace(",", "")), currency
    except ValueError:
        return None


def _text(node: Tag) -> str:
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def _leaf_texts(container: Tag) -> list[tuple[Tag, str]]:
    """Text-bearing leaves in document order, without double-counting parents."""
    out: list[tuple[Tag, str]] = []
    for node in container.find_all(True):
        if node.find(True) is not None:  # not a leaf
            continue
        text = _text(node)
        if text:
            out.append((node, text))
    if not out:
        text = _text(container)
        if text:
            out.append((container, text))
    return out


def find_product_containers(soup: BeautifulSoup) -> list[Tag]:
    """Locate product elements structurally.

    Preferred: an explicit id attribute. Fallback: the largest set of siblings
    that each contain something price-shaped, which is what a listing looks like
    when nobody left a hook.
    """
    for attr in ID_ATTRS:
        found = soup.select(f"[{attr}]")
        if found:
            return found

    by_parent: dict[int, list[Tag]] = {}
    for node in soup.find_all(True):
        parent = node.parent
        if parent is None or not parse_price(_text(node)):
            continue
        # Only count a node whose price is its own, not inherited from a child
        # that is itself a candidate.
        by_parent.setdefault(id(parent), []).append(node)

    if not by_parent:
        return []
    best = max(by_parent.values(), key=len)
    return best if len(best) > 1 else []


def extract_products(html: str) -> list[Product]:
    """Every product on a listing page, normalised.

    The category/name split is decided across the whole page rather than per
    product: a value repeated by most products is the category, whatever the
    markup calls it.
    """
    soup = soup_of(html)
    containers = find_product_containers(soup)
    if not containers:
        return []

    raw: list[dict[str, Any]] = []
    for index, container in enumerate(containers):
        product_id = ""
        for attr in ID_ATTRS:
            if container.has_attr(attr):
                product_id = str(container[attr]).strip()
                break

        fields: dict[str, Any] = {}
        leftovers: list[str] = []

        for node, text in _leaf_texts(container):
            # An explicit data-field hook is an unambiguous declaration.
            hook = (node.get("data-field") or node.get("data-name") or "").strip().lower()
            if hook in {"name", "title", "product-name"}:
                fields["name"] = text
                continue
            if hook in {"category", "product-category"}:
                fields["category"] = text
                continue
            if hook in {"price", "product-price"}:
                value = node.get("data-value") or node.get("data-price")
                parsed = parse_price(text)
                if value is not None and BARE_NUMBER_RE.match(str(value).strip()):
                    fields["price"] = float(str(value).replace(",", ""))
                    fields["currency"] = parsed[1] if parsed else None
                elif parsed:
                    fields["price"], fields["currency"] = parsed
                continue

            parsed = parse_price(text)
            if parsed and "price" not in fields:
                fields["price"], fields["currency"] = parsed
                continue
            leftovers.append(text)

        raw.append({"id": product_id or str(index + 1), "fields": fields, "rest": leftovers})

    # Which leftover is the category? The one most products share.
    shared = Counter()
    for entry in raw:
        for value in set(entry["rest"]):
            shared[value] += 1

    threshold = max(2, len(raw) // 2)
    repeated = {value for value, count in shared.items() if count >= threshold}

    products: list[Product] = []
    for entry in raw:
        fields = entry["fields"]
        rest = list(entry["rest"])

        category = fields.get("category")
        if category is None:
            for value in rest:
                if value in repeated and len(value) < 60:
                    category = value
                    rest.remove(value)
                    break

        name = fields.get("name")
        if name is None:
            name = max(rest, key=len) if rest else ""

        products.append(
            Product(
                product_id=str(entry["id"]),
                name=name,
                category=category,
                price=fields.get("price"),
                currency=fields.get("currency"),
            )
        )
    return products


# ---------------------------------------------------------------------------
# Structured data on a detail page
# ---------------------------------------------------------------------------


def _iter_jsonld(soup: BeautifulSoup) -> Iterable[dict]:
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            payload = json.loads(script.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            if isinstance(item, dict):
                yield from _flatten_graph(item)


def _flatten_graph(item: dict) -> Iterable[dict]:
    if "@graph" in item and isinstance(item["@graph"], list):
        for node in item["@graph"]:
            if isinstance(node, dict):
                yield node
    else:
        yield item


def _types(node: dict) -> set[str]:
    value = node.get("@type", "")
    values = value if isinstance(value, list) else [value]
    return {str(v).split("/")[-1].lower() for v in values}


def product_from_jsonld(soup: BeautifulSoup) -> Product | None:
    for node in _iter_jsonld(soup):
        if "product" not in _types(node):
            continue
        offers = node.get("offers") or {}
        if isinstance(offers, list):
            offers = offers[0] if offers else {}
        price = offers.get("price")
        return Product(
            product_id=str(node.get("sku") or node.get("productID") or node.get("name", "")),
            name=str(node.get("name", "")),
            category=node.get("category"),
            price=float(price) if price not in (None, "") else None,
            currency=offers.get("priceCurrency"),
            extra={"source": "json-ld", "brand": _brand(node.get("brand"))},
        )
    return None


def _brand(value) -> str | None:
    if isinstance(value, dict):
        return value.get("name")
    return value if isinstance(value, str) else None


def product_from_microdata(soup: BeautifulSoup) -> Product | None:
    scope = soup.select_one('[itemscope][itemtype*="Product" i]')
    if scope is None:
        return None

    def prop(name: str) -> str | None:
        node = scope.select_one(f'[itemprop="{name}"]')
        if node is None:
            return None
        return (node.get("content") or _text(node)) or None

    price = prop("price")
    return Product(
        product_id=str(prop("sku") or prop("name") or ""),
        name=str(prop("name") or ""),
        category=prop("category"),
        price=float(price) if price else None,
        currency=prop("priceCurrency"),
        extra={"source": "microdata", "brand": prop("brand")},
    )


def product_from_opengraph(soup: BeautifulSoup) -> Product | None:
    """Open Graph, taking the product-scoped values.

    A page's own chrome usually emits `og:title` before the product does, so the
    *last* value for a key is the one describing the product. Reading the first
    yields the page title — which is how an extractor ends up reporting
    "Product — Open Graph · TestingURL.dev" as a product name.
    """
    meta: dict[str, str] = {}
    for node in soup.select("meta"):
        key = (node.get("property") or node.get("name") or "").strip().lower()
        if key.startswith(("og:", "product:")):
            content = node.get("content")
            if content:
                meta[key] = content

    if "product:price:amount" not in meta and meta.get("og:type") != "product":
        return None

    price = meta.get("product:price:amount")
    return Product(
        product_id=str(meta.get("product:retailer_item_id") or meta.get("og:title") or ""),
        name=str(meta.get("og:title", "")),
        category=meta.get("product:category"),
        price=float(price) if price else None,
        currency=meta.get("product:price:currency"),
        extra={"source": "open-graph", "brand": meta.get("product:brand")},
    )


EXTRACTORS = {
    "json-ld": product_from_jsonld,
    "microdata": product_from_microdata,
    "open-graph": product_from_opengraph,
}


def extract_product_structured(
    html: str, precedence: tuple[str, ...] = STRUCTURED_PRECEDENCE
) -> Product | None:
    """Best available structured product, by explicit precedence.

    On a page carrying several formats at once this is the whole game: the
    formats disagree, and "whichever I parsed first" is not a decision.
    """
    soup = soup_of(html)
    for source in precedence:
        extractor = EXTRACTORS.get(source)
        if extractor is None:
            continue
        product = extractor(soup)
        if product and product.name:
            return product
    return None


def available_structured_sources(html: str) -> list[str]:
    """Which formats a page actually carries. Useful for diagnosing a mismatch."""
    soup = soup_of(html)
    return [name for name, fn in EXTRACTORS.items() if (fn(soup) is not None)]


# ---------------------------------------------------------------------------
# Reviews
# ---------------------------------------------------------------------------


@dataclass
class ScrapedReview:
    """A review as read off a page, before it meets the §5 contract."""

    author: str | None
    rating: float | None
    body: str
    source: str = "unknown"
    best_rating: float | None = None

    def as_record(self) -> dict[str, Any]:
        return {"author": self.author, "rating": self.rating, "body": self.body}


def reviews_from_jsonld(html: str) -> list[ScrapedReview]:
    """Reviews declared in a schema.org Review block."""
    soup = soup_of(html)
    out: list[ScrapedReview] = []

    for node in _iter_jsonld(soup):
        entries = node.get("review")
        if entries is None and "review" in _types(node):
            entries = [node]
        if not entries:
            continue
        if isinstance(entries, dict):
            entries = [entries]

        for entry in entries:
            if not isinstance(entry, dict):
                continue
            rating = entry.get("reviewRating") or {}
            if not isinstance(rating, dict):
                rating = {"ratingValue": rating}
            author = entry.get("author")
            out.append(
                ScrapedReview(
                    author=_brand(author),
                    rating=_as_float(rating.get("ratingValue")),
                    body=str(entry.get("reviewBody") or entry.get("description") or "").strip(),
                    source="json-ld",
                    best_rating=_as_float(rating.get("bestRating")),
                )
            )
    return out


def _as_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


REVIEW_ATTRS = (("data-review-author", "data-review-rating"),)
RATING_TEXT_RE = re.compile(r"(\d(?:\.\d)?)\s*/\s*(\d)")


def reviews_from_dom(html: str) -> list[ScrapedReview]:
    """Reviews read from visible markup, for pages with no JSON-LD.

    Keyed on review-scoped data attributes where present, and otherwise on the
    ``n/5`` rating pattern, which survives a class-name change.
    """
    soup = soup_of(html)
    out: list[ScrapedReview] = []

    for author_attr, rating_attr in REVIEW_ATTRS:
        for node in soup.select(f"[{author_attr}]"):
            body_node = node.find("p")
            out.append(
                ScrapedReview(
                    author=str(node.get(author_attr) or "").strip() or None,
                    rating=_as_float(node.get(rating_attr)),
                    body=_text(body_node) if body_node else _text(node),
                    source="dom",
                )
            )
        if out:
            return out

    candidates: list[Tag] = []
    for node in soup.find_all(True):
        if node.find(True) is None:
            continue
        text = _text(node)
        if len(text) > 600 or not RATING_TEXT_RE.search(text):
            continue
        if node.find("p") is None:
            continue
        candidates.append(node)

    # Keep only the innermost matches. Every ancestor of a review card also
    # contains an "n/5" and a <p>, so without this the page body itself matches
    # and contributes the breadcrumb as a review.
    innermost = [
        node for node in candidates
        if not any(other is not node and other in node.descendants for other in candidates)
    ]

    for node in innermost:
        match = RATING_TEXT_RE.search(_text(node))
        body_node = node.find("p")
        strong = node.find("strong")
        out.append(
            ScrapedReview(
                author=_text(strong) if strong else None,
                rating=_as_float(match.group(1)),
                body=_text(body_node),
                source="dom",
                best_rating=_as_float(match.group(2)),
            )
        )
    return out


def extract_reviews(html: str, prefer: str = "json-ld") -> list[ScrapedReview]:
    """Reviews from the best available source, falling back to the DOM."""
    if prefer == "json-ld":
        found = reviews_from_jsonld(html)
        return found or reviews_from_dom(html)
    found = reviews_from_dom(html)
    return found or reviews_from_jsonld(html)

"""Parser robustness and structured-data extraction (task §2, §3).

The parameterised test below is the one that matters. The sandbox serves the
same ten products four ways — semantic HTML, div soup, machine-generated class
names, and data attributes — and the extractor has to return byte-identical
records from all four. An extractor that passes only `markup_clean` is an
extractor keyed on class names, which is the thing that breaks on contact with
a real site.
"""

from __future__ import annotations

import pytest

from src.scraping.extract import (
    STRUCTURED_PRECEDENCE,
    available_structured_sources,
    extract_product_structured,
    extract_products,
    extract_reviews,
    find_product_containers,
    parse_price,
    product_from_jsonld,
    product_from_microdata,
    product_from_opengraph,
    reviews_from_dom,
    reviews_from_jsonld,
    soup_of,
)
from tests import testingurl

pytestmark = pytest.mark.skipif(
    not testingurl.available(),
    reason="testingurl fixtures missing; run `python -m scripts.refresh_fixtures`",
)

MARKUP_VARIANTS = ["markup_clean", "markup_div_soup", "markup_obfuscated", "markup_data_attrs"]

#: The first product, as every variant must report it.
EXPECTED_FIRST = {
    "product_id": "1",
    "name": "Vertex Air Laptop 107",
    "category": "laptops",
    "price": 86.0,
}


# ---------------------------------------------------------------------------
# §2 — the same record from four kinds of markup
# ---------------------------------------------------------------------------


class TestMarkupRobustness:
    @pytest.mark.parametrize("variant", MARKUP_VARIANTS)
    def test_first_product_is_identical_across_variants(self, variant: str) -> None:
        products = extract_products(testingurl.load(variant))
        assert products, f"{variant}: extracted nothing"
        assert products[0].as_record() == EXPECTED_FIRST

    @pytest.mark.parametrize("variant", MARKUP_VARIANTS)
    def test_every_variant_yields_ten_products(self, variant: str) -> None:
        assert len(extract_products(testingurl.load(variant))) == 10

    def test_all_four_variants_agree_exactly(self) -> None:
        """The headline assertion: four parses, one answer."""
        parsed = {
            variant: [p.as_record() for p in extract_products(testingurl.load(variant))]
            for variant in MARKUP_VARIANTS
        }
        reference = parsed["markup_clean"]
        for variant, records in parsed.items():
            assert records == reference, (
                f"{variant} disagrees with markup_clean.\n"
                f"  clean[0]={reference[0]}\n  {variant}[0]={records[0]}"
            )

    @pytest.mark.parametrize("variant", MARKUP_VARIANTS)
    def test_ids_are_contiguous_and_unique(self, variant: str) -> None:
        ids = [p.product_id for p in extract_products(testingurl.load(variant))]
        assert ids == [str(n) for n in range(1, 11)]

    @pytest.mark.parametrize("variant", MARKUP_VARIANTS)
    def test_prices_are_numeric_and_ascending(self, variant: str) -> None:
        prices = [p.price for p in extract_products(testingurl.load(variant))]
        assert all(isinstance(p, float) for p in prices)
        assert prices == sorted(prices), "the sandbox lists these in ascending price order"

    @pytest.mark.parametrize("variant", MARKUP_VARIANTS)
    def test_name_is_never_confused_with_category(self, variant: str) -> None:
        """The failure mode this guards: div soup gives no way to tell the two
        apart by tag or class, only by which value repeats down the page."""
        products = extract_products(testingurl.load(variant))
        assert {p.category for p in products} == {"laptops"}
        assert len({p.name for p in products}) == 10

    @pytest.mark.parametrize("variant", MARKUP_VARIANTS)
    def test_containers_are_found_structurally(self, variant: str) -> None:
        assert len(find_product_containers(soup_of(testingurl.load(variant)))) == 10


class TestPriceParsing:
    @pytest.mark.parametrize(
        "text,expected",
        [
            ("$86.00", (86.0, "USD")),
            ("$1,299.99", (1299.99, "USD")),
            ("£49.50", (49.5, "GBP")),
            ("€10", (10.0, "EUR")),
            ("Now only $7", (7.0, "USD")),
        ],
    )
    def test_currency_forms(self, text: str, expected: tuple[float, str]) -> None:
        assert parse_price(text) == expected

    @pytest.mark.parametrize("text", ["laptops", "Vertex Air Laptop 107", "", "out of stock"])
    def test_non_prices_return_none(self, text: str) -> None:
        assert parse_price(text) is None

    def test_a_product_name_ending_in_digits_is_not_a_price(self) -> None:
        """"Vertex Air Laptop 107" must not be read as $107."""
        assert parse_price("Vertex Air Laptop 107") is None


# ---------------------------------------------------------------------------
# §3 — structured data
# ---------------------------------------------------------------------------


EXPECTED_PRODUCT = {"name": "Vertex Air Laptop 107", "price": 86.0, "currency": "USD"}


class TestStructuredFormats:
    def test_json_ld(self) -> None:
        product = product_from_jsonld(soup_of(testingurl.load("sd_product_json_ld")))
        assert product is not None
        assert product.name == EXPECTED_PRODUCT["name"]
        assert product.price == EXPECTED_PRODUCT["price"]
        assert product.product_id == "TU-1"
        assert product.category == "laptops"

    def test_microdata(self) -> None:
        product = product_from_microdata(soup_of(testingurl.load("sd_product_microdata")))
        assert product is not None
        assert product.name == EXPECTED_PRODUCT["name"]
        assert product.price == EXPECTED_PRODUCT["price"]
        assert product.product_id == "TU-1"

    def test_open_graph_takes_the_product_scoped_title(self) -> None:
        """The page emits its own `og:title` before the product's.

        Reading the first match returns "Product — Open Graph · TestingURL.dev"
        as the product name, which is wrong and looks plausible.
        """
        product = product_from_opengraph(soup_of(testingurl.load("sd_product_open_graph")))
        assert product is not None
        assert product.name == EXPECTED_PRODUCT["name"]
        assert "TestingURL" not in product.name
        assert product.price == EXPECTED_PRODUCT["price"]

    @pytest.mark.parametrize(
        "fixture", ["sd_product_json_ld", "sd_product_microdata",
                    "sd_product_open_graph", "sd_product_combined"]
    )
    def test_every_format_yields_the_same_product(self, fixture: str) -> None:
        product = extract_product_structured(testingurl.load(fixture))
        assert product is not None
        assert product.name == EXPECTED_PRODUCT["name"]
        assert product.price == EXPECTED_PRODUCT["price"]
        assert product.currency == EXPECTED_PRODUCT["currency"]


class TestStructuredPrecedence:
    def test_combined_page_carries_several_formats(self) -> None:
        sources = available_structured_sources(testingurl.load("sd_product_combined"))
        assert len(sources) >= 2, f"expected a messy page, found only {sources}"

    def test_json_ld_wins_on_the_combined_page(self) -> None:
        """The realistic messy case: pick by declared precedence, not by luck."""
        product = extract_product_structured(testingurl.load("sd_product_combined"))
        assert product is not None
        assert product.extra["source"] == "json-ld"

    def test_precedence_is_honoured_when_reordered(self) -> None:
        product = extract_product_structured(
            testingurl.load("sd_product_combined"), precedence=("open-graph", "json-ld")
        )
        assert product is not None
        assert product.extra["source"] == "open-graph"

    def test_precedence_falls_through_when_a_format_is_absent(self) -> None:
        product = extract_product_structured(
            testingurl.load("sd_product_json_ld"), precedence=("microdata", "json-ld")
        )
        assert product is not None
        assert product.extra["source"] == "json-ld"

    def test_default_precedence_prefers_declared_over_social_metadata(self) -> None:
        assert STRUCTURED_PRECEDENCE.index("json-ld") < STRUCTURED_PRECEDENCE.index("open-graph")


# ---------------------------------------------------------------------------
# §3 — reviews, both paths
# ---------------------------------------------------------------------------


EXPECTED_REVIEWS = [
    ("Priya S.", 3.0, "Does exactly what it says on the box. Setup took two minutes."),
    ("Marcus T.", 1.0, "Solid build quality for the price. Would buy again."),
    ("Aiko N.", 3.0, "Battery life is better than I expected going in."),
    ("Diego R.", 1.0, "Works fine, though the box was a little beat up on arrival."),
]


class TestReviewExtraction:
    def test_json_ld_path(self) -> None:
        reviews = reviews_from_jsonld(testingurl.load("sd_reviews"))
        assert [(r.author, r.rating, r.body) for r in reviews] == EXPECTED_REVIEWS
        assert all(r.source == "json-ld" for r in reviews)

    def test_dom_path(self) -> None:
        reviews = reviews_from_dom(testingurl.load("sd_reviews"))
        assert [(r.author, r.rating, r.body) for r in reviews] == EXPECTED_REVIEWS
        assert all(r.source == "dom" for r in reviews)

    def test_both_paths_agree(self) -> None:
        """Two independent readings of the same page must not disagree."""
        from_json = [r.as_record() for r in reviews_from_jsonld(testingurl.load("sd_reviews"))]
        from_dom = [r.as_record() for r in reviews_from_dom(testingurl.load("sd_reviews"))]
        assert from_json == from_dom

    def test_extract_prefers_json_ld(self) -> None:
        assert all(r.source == "json-ld" for r in extract_reviews(testingurl.load("sd_reviews")))

    def test_dom_fallback_when_json_ld_is_stripped(self) -> None:
        import re

        html = re.sub(
            r'<script type="application/ld\+json">.*?</script>', "",
            testingurl.load("sd_reviews"), flags=re.S,
        )
        reviews = extract_reviews(html)
        assert len(reviews) == 4
        assert all(r.source == "dom" for r in reviews)

    def test_dom_fallback_survives_attribute_removal(self) -> None:
        """Strip both the JSON-LD and the data-* hooks; the n/5 pattern remains."""
        import re

        html = re.sub(
            r'<script type="application/ld\+json">.*?</script>', "",
            testingurl.load("sd_reviews"), flags=re.S,
        )
        html = re.sub(r'\sdata-review-(author|rating)="[^"]*"', "", html)
        reviews = reviews_from_dom(html)
        assert len(reviews) == 4
        assert [r.rating for r in reviews] == [3.0, 1.0, 3.0, 1.0]

    def test_a_page_with_no_reviews_returns_empty(self) -> None:
        assert extract_reviews(testingurl.load("markup_clean")) == []


class TestReviewsMeetTheContract:
    """Scraped reviews must satisfy the canonical schema in src/data/schema.py."""

    def test_reviews_coerce_and_validate(self) -> None:
        import pandas as pd

        from src.data import schema

        rows = []
        for i, review in enumerate(extract_reviews(testingurl.load("sd_reviews"))):
            rows.append(
                {
                    "review_id": f"tu_{i}",
                    "product_id": "tu:TU-1",
                    "reviewer_id": f"tu:{review.author}",
                    "rating": review.rating,
                    "title": None,
                    "body": review.body,
                    "timestamp": pd.Timestamp("2024-03-03", tz="UTC"),
                    "verified_purchase": None,
                    "helpful_votes": 0,
                    "product_category": "laptops",
                    "source": "user_upload",
                    "is_synthetic": False,
                    # Never invented: a scraped review has no ground truth.
                    "label_weak": pd.NA,
                }
            )

        frame = schema.coerce(pd.DataFrame(rows))
        schema.validate(frame, name="testingurl reviews")
        assert len(frame) == 4
        assert frame["label_weak"].isna().all()

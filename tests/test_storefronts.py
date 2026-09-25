"""Searching storefronts by product name, and pulling that product's reviews.

Offline. A fake transport answers in each site's own dialect, driving the real
`HttpClient` so retries and error handling are exercised as they would be on
the network. The dialects are pinned against captured real responses in
`TestTheShippedDialectsMatchReality`, so a fake that drifts from the sites
cannot quietly make these tests meaningless.
"""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from src.scraping.http import HttpClient, NotFound, Response
from src.scraping.storefronts import (
    DIALECTS,
    Dialect,
    StoreProduct,
    catalogue,
    fetch_reviews,
    match_score,
    reviews_to_contract,
)

# ---------------------------------------------------------------------------
# A storefront that answers from memory
# ---------------------------------------------------------------------------


class FakeStore:
    """Serves a product list and reviews in a given dialect.

    `page_param_honoured=False` reproduces a site that ignores paging and
    serves page one forever, which is the failure the walk has to survive.
    """

    def __init__(self, dialect: Dialect, products: dict[str, str], per_product: int = 5,
                 page_param_honoured: bool = True, report_total: bool = True):
        self.dialect = dialect
        self.products = products
        self.per_product = per_product
        self.page_param_honoured = page_param_honoured
        self.report_total = report_total
        self.requests: list[str] = []

    def _review(self, product_id: str, n: int) -> dict:
        f = self.dialect.fields
        return {
            f["review_id"]: f"{product_id}-r{n}",
            self.dialect.product_id_field: product_id,
            self.dialect.product_name_field: self.products[product_id],
            f["reviewer_id"]: f"user{n % 3}",
            f["rating"]: (n % 5) + 1,
            f["title"]: f"Review {n}",
            f["body"]: f"This is review number {n} and it is long enough to keep.",
            f["timestamp"]: "2026-01-0%d" % ((n % 9) + 1),
            f["verified_purchase"]: n % 2 == 0,
            f["helpful_votes"]: n,
            f["product_category"]: "Widgets",
        }

    def send(self, url: str, *, timeout: float) -> Response:
        self.requests.append(url)
        parsed = urlparse(url)
        query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        d = self.dialect

        if d.products_path and parsed.path == d.products_path:
            rows = [
                {d.product_id_field: pid, d.product_name_field: name, **(
                    {d.product_count_field: self.per_product} if d.product_count_field else {})}
                for pid, name in self.products.items()
            ]
            body = rows if d.products_key is None else {d.products_key: rows}
            return Response(url=url, status=200, text=json.dumps(body))

        if parsed.path == d.reviews_path:
            selector = query.get(d.product_param)
            if selector is None:
                wanted = list(self.products)
            elif d.product_param_source == "id":
                wanted = [selector] if selector in self.products else []
            else:
                wanted = [p for p, n in self.products.items() if n == selector]

            pool = [self._review(pid, n) for pid in wanted for n in range(1, self.per_product + 1)]
            size = int(query.get(d.size_param, 20))
            page = int(query.get(d.page_param, 1)) if self.page_param_honoured else 1
            start = (page - 1) * size
            window = pool[start:start + size]

            body: dict = {d.reviews_key: window}
            if self.report_total and d.total_key:
                body[d.total_key] = len(pool)
            return Response(url=url, status=200, text=json.dumps(body))

        raise NotFound(f"no route {parsed.path}", url=url, status=404)


def client_for(store: FakeStore) -> HttpClient:
    return HttpClient(store, timeout=5, sleep=lambda _: None)


BASE = "https://store.test"
CATALOGUE = {"P1": "Corevolt PowerBank 20K", "P2": "Sonave Air Buds 2", "P3": "Corevolt 65W GaN Charger"}


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------


def product(name: str, **kw) -> StoreProduct:
    return StoreProduct(site_id="s", site_name="S", product_id="p", name=name, **kw)


class TestMatching:
    def test_an_exact_name_scores_top(self) -> None:
        assert match_score("Corevolt PowerBank 20K", product("Corevolt PowerBank 20K")) == 1.0

    def test_case_and_punctuation_do_not_matter(self) -> None:
        assert match_score("corevolt powerbank 20k", product("Corevolt PowerBank 20K")) == 1.0

    def test_a_partial_name_still_matches(self) -> None:
        assert match_score("powerbank", product("Corevolt PowerBank 20K")) > 0.5

    def test_an_unrelated_query_scores_zero(self) -> None:
        assert match_score("lawnmower", product("Corevolt PowerBank 20K")) == 0.0

    def test_the_tighter_name_outranks_the_padded_one(self) -> None:
        """Otherwise a bundle listing buries the product itself."""
        tight = match_score("powerbank 20k", product("Corevolt PowerBank 20K"))
        padded = match_score("powerbank 20k", product("Corevolt PowerBank 20K Travel Bundle With Case"))
        assert tight > padded

    def test_brand_and_category_are_searchable(self) -> None:
        assert match_score("sonave", product("Air Buds 2", brand="Sonave")) > 0
        assert match_score("headphones", product("Air Buds 2", category="Headphones")) > 0

    def test_a_singular_query_matches_a_plural_name(self) -> None:
        """Nobody types "monitors" when looking for a monitor."""
        assert match_score("monitor", product("Lumacore View 25", category="Monitors")) > 0
        assert match_score("headphone", product("Air Buds 2", category="Headphones")) > 0

    def test_a_plural_query_matches_a_singular_name(self) -> None:
        assert match_score("chargers", product("Corevolt 65W GaN Charger")) > 0

    def test_a_prefix_is_not_a_free_pass_for_anything_shorter(self) -> None:
        """"Mon" should not drag in every monitor; a stub is not a search."""
        assert match_score("mo", product("Lumacore View 25", category="Monitors")) == 0.0

    def test_an_empty_query_matches_nothing(self) -> None:
        assert match_score("", product("Anything")) == 0.0


# ---------------------------------------------------------------------------
# Catalogue
# ---------------------------------------------------------------------------


class TestCatalogue:
    @pytest.mark.parametrize("dialect_name", ["novacart", "circuitloop"])
    def test_a_site_with_a_product_endpoint_is_read_in_one_request(self, dialect_name) -> None:
        store = FakeStore(DIALECTS[dialect_name], CATALOGUE)
        found = catalogue(
            client_for(store), site_id="s", site_name="S", base_url=BASE,
            dialect=DIALECTS[dialect_name],
        )
        assert {p.name for p in found} == set(CATALOGUE.values())
        assert len(store.requests) == 1

    def test_a_site_without_one_is_indexed_from_its_review_feed(self) -> None:
        """The marketplace has no /products, so the feed has to supply it."""
        dialect = DIALECTS["marketplace"]
        store = FakeStore(dialect, {"PROD-0001": "Alpha", "PROD-0002": "Beta"})
        found = catalogue(
            client_for(store), site_id="m", site_name="M", base_url=BASE, dialect=dialect,
        )
        assert {p.name for p in found} == {"Alpha", "Beta"}

    def test_a_product_missing_from_the_feed_is_still_found_by_probing(self) -> None:
        """A rarely-reviewed product must not be reported as non-existent.

        The feed here only ever shows PROD-0001; PROD-0002 exists but never
        appears in it, and sampling alone would miss it entirely.
        """
        dialect = DIALECTS["marketplace"]

        class Sparse(FakeStore):
            def send(self, url, *, timeout):
                parsed = urlparse(url)
                query = {k: v[0] for k, v in parse_qs(parsed.query).items()}
                if dialect.product_param not in query:
                    # the unfiltered feed only ever mentions the first product
                    self.requests.append(url)
                    row = self._review("PROD-0001", 1)
                    return Response(url=url, status=200, text=json.dumps({dialect.reviews_key: [row]}))
                return super().send(url, timeout=timeout)

        store = Sparse(dialect, {"PROD-0001": "Alpha", "PROD-0002": "Hidden Gem"})
        found = catalogue(
            client_for(store), site_id="m", site_name="M", base_url=BASE, dialect=dialect,
        )
        assert "Hidden Gem" in {p.name for p in found}

    def test_the_catalogue_is_cached_and_the_second_read_is_free(self, tmp_path) -> None:
        dialect = DIALECTS["novacart"]
        store = FakeStore(dialect, CATALOGUE)
        args = dict(site_id="s", site_name="S", base_url=BASE, dialect=dialect, cache_dir=tmp_path)
        first = catalogue(client_for(store), **args)
        calls = len(store.requests)
        second = catalogue(client_for(store), **args)
        assert len(store.requests) == calls, "a cached catalogue must not hit the network"
        assert [p.name for p in first] == [p.name for p in second]

    def test_refresh_bypasses_the_cache(self, tmp_path) -> None:
        dialect = DIALECTS["novacart"]
        store = FakeStore(dialect, CATALOGUE)
        args = dict(site_id="s", site_name="S", base_url=BASE, dialect=dialect, cache_dir=tmp_path)
        catalogue(client_for(store), **args)
        before = len(store.requests)
        catalogue(client_for(store), refresh=True, **args)
        assert len(store.requests) > before

    def test_a_corrupt_cache_is_refetched_not_raised(self, tmp_path) -> None:
        dialect = DIALECTS["novacart"]
        (tmp_path / "s.json").write_text("{not json", encoding="utf-8")
        store = FakeStore(dialect, CATALOGUE)
        found = catalogue(
            client_for(store), site_id="s", site_name="S", base_url=BASE,
            dialect=dialect, cache_dir=tmp_path,
        )
        assert len(found) == len(CATALOGUE)


# ---------------------------------------------------------------------------
# Fetching one product's reviews
# ---------------------------------------------------------------------------


class TestFetchReviews:
    @pytest.mark.parametrize("dialect_name", list(DIALECTS))
    def test_every_dialect_pages_through_one_product(self, dialect_name) -> None:
        dialect = DIALECTS[dialect_name]
        pid = "PROD-0001" if dialect_name == "marketplace" else "P1"
        store = FakeStore(dialect, {pid: "Corevolt PowerBank 20K"}, per_product=250)
        target = StoreProduct(site_id="s", site_name="S", product_id=pid, name="Corevolt PowerBank 20K")

        rows = fetch_reviews(
            client_for(store), target, base_url=BASE, dialect=dialect, limit=250,
        )
        assert len(rows) == 250, f"{dialect_name} did not page to the end"
        assert len({r[dialect.fields['review_id']] for r in rows}) == 250, "duplicate reviews"

    def test_the_limit_is_respected(self) -> None:
        dialect = DIALECTS["novacart"]
        store = FakeStore(dialect, {"P1": "Thing"}, per_product=500)
        target = StoreProduct(site_id="s", site_name="S", product_id="P1", name="Thing")
        rows = fetch_reviews(client_for(store), target, base_url=BASE, dialect=dialect, limit=30)
        assert len(rows) == 30

    def test_only_the_requested_product_comes_back(self) -> None:
        dialect = DIALECTS["circuitloop"]
        store = FakeStore(dialect, CATALOGUE, per_product=4)
        target = StoreProduct(site_id="s", site_name="S", product_id="P2", name="Sonave Air Buds 2")
        rows = fetch_reviews(client_for(store), target, base_url=BASE, dialect=dialect, limit=100)
        assert {r[dialect.product_id_field] for r in rows} == {"P2"}

    def test_a_site_that_ignores_paging_does_not_loop_forever(self) -> None:
        """Otherwise the walk repeats page one until it hits the limit."""
        dialect = DIALECTS["circuitloop"]
        store = FakeStore(dialect, {"P1": "Thing"}, per_product=300, page_param_honoured=False)
        target = StoreProduct(site_id="s", site_name="S", product_id="P1", name="Thing")
        rows = fetch_reviews(client_for(store), target, base_url=BASE, dialect=dialect, limit=300)
        assert len(rows) == 100, "should stop once a page repeats what we already hold"
        assert len(store.requests) <= 3

    def test_a_product_with_no_reviews_returns_nothing_without_erroring(self) -> None:
        dialect = DIALECTS["novacart"]
        store = FakeStore(dialect, {"P1": "Thing"}, per_product=0)
        target = StoreProduct(site_id="s", site_name="S", product_id="P1", name="Thing")
        assert fetch_reviews(client_for(store), target, base_url=BASE, dialect=dialect, limit=50) == []

    def test_progress_is_reported_as_pages_land(self) -> None:
        dialect = DIALECTS["novacart"]
        store = FakeStore(dialect, {"P1": "Thing"}, per_product=450)
        target = StoreProduct(site_id="s", site_name="S", product_id="P1", name="Thing")
        seen: list[tuple[int, int | None]] = []
        fetch_reviews(
            client_for(store), target, base_url=BASE, dialect=dialect, limit=450,
            on_progress=lambda got, total: seen.append((got, total)),
        )
        assert len(seen) >= 2 and seen[-1][0] == 450
        assert seen[-1][1] == 450, "the site's reported total should be passed through"


# ---------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------


class TestContract:
    def rows_for(self, dialect_name: str) -> pd.DataFrame:
        dialect = DIALECTS[dialect_name]
        store = FakeStore(dialect, {"P1": "Thing"}, per_product=6)
        target = StoreProduct(site_id="novacart", site_name="N", product_id="P1", name="Thing")
        raw = fetch_reviews(client_for(store), target, base_url=BASE, dialect=dialect, limit=6)
        return reviews_to_contract(target, raw, dialect)

    @pytest.mark.parametrize("dialect_name", list(DIALECTS))
    def test_every_contract_column_is_present(self, dialect_name) -> None:
        frame = self.rows_for(dialect_name)
        for column in ("review_id", "product_id", "reviewer_id", "rating", "body",
                       "timestamp", "verified_purchase", "helpful_votes", "source"):
            assert column in frame.columns

    @pytest.mark.parametrize("dialect_name", list(DIALECTS))
    def test_the_fields_that_make_a_full_capability_corpus_are_populated(self, dialect_name) -> None:
        """Reviewer id and timestamp are what let the behavioural, relational
        and temporal families run at all (SPEC_v3 §2.1)."""
        frame = self.rows_for(dialect_name)
        assert frame["reviewer_id"].notna().all()
        assert frame["timestamp"].notna().all()
        assert frame["rating"].notna().all()

    def test_review_ids_are_unique_and_namespaced_by_site(self) -> None:
        frame = self.rows_for("novacart")
        assert frame["review_id"].is_unique
        assert frame["review_id"].str.startswith("novacart-P1-").all()

    def test_reviewers_are_namespaced_so_two_sites_cannot_be_merged_into_one_person(self) -> None:
        """The same username on two storefronts is not evidence of one person."""
        frame = self.rows_for("novacart")
        assert frame["reviewer_id"].str.startswith("novacart:").all()

    def test_the_source_column_records_which_site_each_row_came_from(self) -> None:
        assert set(self.rows_for("novacart")["source"]) == {"novacart"}

    def test_an_empty_body_is_dropped_rather_than_kept_as_a_blank(self) -> None:
        dialect = DIALECTS["novacart"]
        target = StoreProduct(site_id="s", site_name="S", product_id="P1", name="T")
        frame = reviews_to_contract(target, [{"id": "1", "text": "   ", "rating": 5}], dialect)
        assert frame.empty

    def test_a_missing_field_stays_null_rather_than_becoming_a_zero(self) -> None:
        """Silent zeros are what SPEC_v3 §2.1 forbids: they would let a family
        be computed on values the site never supplied."""
        dialect = DIALECTS["novacart"]
        target = StoreProduct(site_id="s", site_name="S", product_id="P1", name="T")
        frame = reviews_to_contract(target, [{"id": "1", "text": "A real enough body here."}], dialect)
        assert frame["rating"].isna().all()
        assert frame["timestamp"].isna().all()
        assert frame["helpful_votes"].isna().all()

    def test_verified_flags_are_read_in_whichever_spelling_the_site_uses(self) -> None:
        dialect = DIALECTS["marketplace"]  # this one sends 1/0, not true/false
        target = StoreProduct(site_id="s", site_name="S", product_id="P1", name="T")
        frame = reviews_to_contract(
            target,
            [{"id": 1, "review_body": "Body text that is long enough.", "verified_purchase": 1},
             {"id": 2, "review_body": "Another body, also long enough.", "verified_purchase": 0}],
            dialect,
        )
        assert list(frame["verified_purchase"]) == [True, False]


# ---------------------------------------------------------------------------
# The dialects against reality
# ---------------------------------------------------------------------------


class TestTheShippedDialectsMatchReality:
    """Pinned to responses actually captured from the three sites.

    A fake that drifts from the real API would make every test above pass
    while the feature fails against the network, so the field names are
    checked against genuine payloads.
    """

    SAMPLES = {
        "novacart": {
            "products": {"count": 1, "products": [
                {"name": "Ampera 20K PowerBank", "slug": "ampera-20k-powerbank",
                 "reviewCount": 411, "brand": "Ampera", "avgRating": 3.56,
                 "primaryCategories": "Electronics"}]},
            "reviews": {"page": 1, "page_size": 1, "total": 8000, "total_pages": 8000, "reviews": [
                {"id": "syn2-0000001", "productName": "Halcyon Cam Outdoor", "rating": 4,
                 "title": "Highly recommended", "text": "The device handles everyday use without any trouble.",
                 "username": "ishitachopra716", "date": "2023-01-29", "didPurchase": True,
                 "numHelpful": 3, "primaryCategory": "Electronics", "brand": "Halcyon"}]},
        },
        "marketplace": {
            "reviews": {"page": 1, "limit": 1, "total_records": 150000, "total_pages": 150000, "data": [
                {"id": 150000, "product_id": "PROD-0352", "product_name": "Up-sized user-facing array",
                 "product_category": "Home & Kitchen", "user_id": "USER-46250", "user_name": "John White",
                 "rating": 2, "review_title": "Million point", "review_body": "Not as advertised.",
                 "helpful_votes": 0, "verified_purchase": 1, "created_at": "2026-05-05T23:23:52.981212"}]},
        },
        "circuitloop": {
            "products": [{"product_id": "P0001", "name": "Corevolt 65W GaN Charger",
                          "review_count": 1569, "brand": "Corevolt", "category": "Chargers & Power",
                          "avg_rating": 3.63, "primary_category": "Electronics"}],
            "reviews": {"page": 1, "per_page": 1, "reviews": [
                {"id": "syn2-0000001", "product_id": "P0013", "product_name": "Sonave Air Buds 2",
                 "rating": 4, "title": "Solid product", "text": "The device handles normal use without lag.",
                 "username": "ananyajain814", "date": "2026-08-03", "did_purchase": True,
                 "num_helpful": 2, "category": "Headphones", "brand": "Sonave"}]},
        },
    }

    @pytest.mark.parametrize("dialect_name", list(DIALECTS))
    def test_every_review_field_exists_in_a_real_response(self, dialect_name) -> None:
        dialect = DIALECTS[dialect_name]
        payload = self.SAMPLES[dialect_name]["reviews"]
        rows = payload if isinstance(payload, list) else payload[dialect.reviews_key]
        real = set(rows[0])
        missing = {col: key for col, key in dialect.fields.items() if key not in real}
        assert not missing, f"{dialect_name} maps fields the site does not send: {missing}"

    @pytest.mark.parametrize("dialect_name", ["novacart", "circuitloop"])
    def test_every_product_field_exists_in_a_real_response(self, dialect_name) -> None:
        dialect = DIALECTS[dialect_name]
        payload = self.SAMPLES[dialect_name]["products"]
        rows = payload if isinstance(payload, list) else payload[dialect.products_key]
        real = set(rows[0])
        wanted = {dialect.product_id_field, dialect.product_name_field}
        if dialect.product_count_field:
            wanted.add(dialect.product_count_field)
        assert wanted <= real, f"{dialect_name} expects {wanted - real} which the site does not send"

    @pytest.mark.parametrize("dialect_name", list(DIALECTS))
    def test_the_total_key_is_right_where_one_is_claimed(self, dialect_name) -> None:
        dialect = DIALECTS[dialect_name]
        payload = self.SAMPLES[dialect_name]["reviews"]
        if dialect.total_key:
            assert dialect.total_key in payload, f"{dialect_name}: no {dialect.total_key} in the response"

    @pytest.mark.parametrize("dialect_name", list(DIALECTS))
    def test_a_real_payload_maps_onto_the_contract(self, dialect_name) -> None:
        dialect = DIALECTS[dialect_name]
        payload = self.SAMPLES[dialect_name]["reviews"]
        rows = payload if isinstance(payload, list) else payload[dialect.reviews_key]
        target = StoreProduct(site_id=dialect_name, site_name=dialect_name, product_id="X", name="X")
        frame = reviews_to_contract(target, rows, dialect)
        assert len(frame) == 1
        row = frame.iloc[0]
        assert row["body"] and row["reviewer_id"] and row["timestamp"]
        assert 1 <= row["rating"] <= 5


class TestCategoryExtraction:
    """The specific category is what people search by, not the broad one.

    NovaCart sends both: `categories` reads "Monitors; Electronics &
    Accessories" while `primaryCategories` reads only "Computers". Taking the
    broad one made a search for "monitor" miss every monitor it sells.
    """

    def test_the_specific_category_wins_over_the_broad_one(self) -> None:
        from src.scraping.storefronts import _product_from

        row = {
            "name": "Lumacore View 25", "slug": "lumacore-view-25", "reviewCount": 400,
            "categories": "Monitors; Electronics & Accessories",
            "primaryCategories": "Computers",
        }
        found = _product_from(row, DIALECTS["novacart"], "novacart", "NovaCart")
        assert found is not None
        assert "Monitors" in found.category

    def test_that_product_is_then_findable_by_its_category(self) -> None:
        from src.scraping.storefronts import _product_from

        row = {
            "name": "Lumacore View 25", "slug": "lumacore-view-25",
            "categories": "Monitors; Electronics & Accessories",
            "primaryCategories": "Computers",
        }
        found = _product_from(row, DIALECTS["novacart"], "novacart", "NovaCart")
        assert match_score("monitor", found) > 0


class TestRankingAcrossSites:
    """One site must not crowd the others out of the visible results.

    Searching "monitor" turned up eighteen Marketplace products whose generated
    names happen to contain "Monitored", which outscored the actual monitors
    the other two sites sell and pushed them past the cut. The point of a
    cross-site search is seeing what each site has.
    """

    def make(self, cfg_sites: dict[str, int]):
        from src.scraping.storefronts import SearchHit, StoreProduct

        hits = []
        for site, n in cfg_sites.items():
            for i in range(n):
                hits.append(
                    SearchHit(
                        product=StoreProduct(
                            site_id=site, site_name=site, product_id=f"{site}-{i}",
                            name=f"{site} product {i}",
                        ),
                        # The crowding site scores highest on every one of its hits.
                        score=0.95 if site == "loud" else 0.75,
                    )
                )
        return hits

    def test_each_site_reaches_the_visible_results(self) -> None:
        from src.scraping.storefronts import interleave_by_site

        hits = self.make({"loud": 18, "quiet": 2, "other": 2})
        top = interleave_by_site(hits, limit=6)
        assert {h.product.site_id for h in top} == {"loud", "quiet", "other"}

    def test_the_best_match_overall_is_still_first(self) -> None:
        from src.scraping.storefronts import interleave_by_site

        hits = self.make({"loud": 3, "quiet": 2})
        top = interleave_by_site(hits, limit=5)
        assert top[0].score == 0.95

    def test_a_single_site_search_is_left_in_score_order(self) -> None:
        from src.scraping.storefronts import interleave_by_site

        hits = self.make({"only": 4})
        top = interleave_by_site(hits, limit=10)
        assert [h.product.product_id for h in top] == [f"only-{i}" for i in range(4)]

    def test_the_limit_is_respected(self) -> None:
        from src.scraping.storefronts import interleave_by_site

        assert len(interleave_by_site(self.make({"a": 10, "b": 10}), limit=7)) == 7

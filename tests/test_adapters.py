"""Per-source adapters (SPEC_v3 §3, phases V1 and V3).

Offline tests read the handwritten fixtures in ``tests/fixtures/datasets/``;
each asserts the field mapping and that the capability declaration in
``catalogue.yaml`` matches what the adapter actually emits. The ``live`` tests
download real data and are deselected by default.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.compat import has

from src.data import schema
from src.datasets import cache
from src.datasets.base import capability_mismatches
from src.datasets.registry import registry_for

FIXTURES = Path(__file__).parent / "fixtures" / "datasets"


def load_all(adapter, slice_id: str) -> pd.DataFrame:
    return pd.concat(list(adapter.load(slice_id)), ignore_index=True)


# ---------------------------------------------------------------------------
# V1 — Amazon Reviews 2023 (HuggingFace, streamed)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not has("datasets"), reason="the optional `datasets` package is not installed")
class TestAmazon2023:
    @pytest.fixture
    def adapter(self, cfg, monkeypatch):
        from src.datasets.adapters import hf_amazon_2023

        monkeypatch.setattr(
            hf_amazon_2023, "category_url", lambda _category: str(FIXTURES / "amazon_2023.jsonl")
        )
        return registry_for(cfg).adapter("amazon_reviews_2023", allow_blocked=True)

    def test_field_mapping(self, adapter) -> None:
        df = load_all(adapter, "All_Beauty")
        first = df.iloc[0]
        assert first["product_id"] == "P001", "parent_asin, not asin: variants share a product"
        assert first["reviewer_id"] == "U1"
        assert first["timestamp"] == pd.Timestamp(1588687728923, unit="ms", tz="UTC")
        assert first["product_category"] == "All_Beauty"
        assert df["helpful_votes"].tolist() == [0, 3, 12, 0, 1]
        assert df["verified_purchase"].tolist() == [True, False, True, True, True]

    def test_review_ids_are_stable_and_unique(self, adapter) -> None:
        a = load_all(adapter, "All_Beauty")["review_id"].tolist()
        b = load_all(adapter, "All_Beauty")["review_id"].tolist()
        assert a == b
        assert len(set(a)) == len(a)

    def test_declaration_matches_the_data(self, adapter) -> None:
        df = load_all(adapter, "All_Beauty")
        schema.validate(df, capabilities=adapter.capabilities())
        assert capability_mismatches(adapter.capabilities(), df) == []

    def test_withheld_until_its_licence_is_verified(self, cfg) -> None:
        entry = registry_for(cfg).get("amazon_reviews_2023")
        assert entry.licence == "unknown"
        assert entry not in registry_for(cfg).picker()

    @pytest.mark.live
    def test_live_stream_matches_the_declaration(self, tmp_cfg) -> None:
        adapter = registry_for(tmp_cfg).adapter("amazon_reviews_2023", allow_blocked=True)
        result = cache.verify(tmp_cfg, adapter, "All_Beauty", rows=2000)
        assert result["passed"], result["capability_mismatches"]
        assert result["rows_kept"] > 1500


# ---------------------------------------------------------------------------
# V3 — Kaggle corpora. Archives are built inline, one quirk per source.
# ---------------------------------------------------------------------------

FINE_FOOD = """Id,ProductId,UserId,ProfileName,HelpfulnessNumerator,HelpfulnessDenominator,Score,Time,Summary,Text
1,B002,U1,a,1,1,5,1303862400,Great,This coffee is rich and smooth every morning.
2,B001,U1,a,1,1,5,1303862400,Great,This coffee is rich and smooth every morning.
3,B001,U2,b,0,0,2,1219017600,Meh,The flavour faded after a week in the pantry.
4,B003,U3,c,4,5,4,1307923200,Good,My dog finished the whole bag in a fortnight.
"""
CLOTHING = """Unnamed: 0,Clothing ID,Age,Title,Review Text,Rating,Recommended IND,Positive Feedback Count,Division Name,Department Name,Class Name
0,767,33,,Absolutely wonderful - silky and sexy and comfortable,4,1,0,Initmates,Intimate,Intimates
1,1080,34,Love,Love this dress! it's sooo pretty and fits well,5,1,4,General,Dresses,Dresses
2,1077,60,Hmm,I had such high hopes for this dress and it disappointed,3,0,0,General,,Dresses
"""
FLIPKART = """product_name,product_price,Rate,Review,Summary,Sentiment
Candes Air Cooler (White),3999,5,super!,great cooler excellent air flow for this price,positive
Candes Air Cooler (White),3999,1,useless product,very bad product its only a fan,negative
Bajaj DX 2 Dry Iron,700,Bajaj DX 2 Dry Iron,good one,works well for the price,positive
"""
DATAFINITI_A = """id,name,asins,brand,categories,keys,manufacturer,reviews.date,reviews.dateAdded,reviews.dateSeen,reviews.didPurchase,reviews.doRecommend,reviews.id,reviews.numHelpful,reviews.rating,reviews.sourceURLs,reviews.text,reviews.title,reviews.userCity,reviews.userProvince,reviews.username
P1,Kindle,B01,Amazon,,,Amazon,2017-01-13T00:00:00.000Z,,,,True,,0,5,,This kindle is light and the screen is easy on the eyes,Great,,,Mike
P1,Kindle,B01,Amazon,,,Amazon,2017-02-01T00:00:00.000Z,,,,True,,1,4,,Battery lasts for weeks of evening reading,Good,,,Mike
"""
DATAFINITI_B = """id,dateAdded,dateUpdated,name,asins,brand,categories,primaryCategories,imageURLs,keys,manufacturer,manufacturerNumber,reviews.date,reviews.dateAdded,reviews.dateSeen,reviews.doRecommend,reviews.id,reviews.numHelpful,reviews.rating,reviews.sourceURLs,reviews.text,reviews.title,reviews.username,sourceURLs
P1,,,Kindle,B01,Amazon,,Electronics,,,Amazon,,2017-01-13T00:00:00.000Z,,,True,,0,5,,This kindle is light and the screen is easy on the eyes,Great,Mike,
P2,,,Echo,B02,Amazon,,Electronics,,,Amazon,,2018-04-20T00:00:00.000Z,,,False,,,2,,Alexa mishears me in a room with any background noise,Meh,Dave,
"""
DATAFINITI_C = DATAFINITI_B.splitlines()[0] + "\n"


def write_archive(cfg, ref: str, members: dict[str, str]) -> None:
    import zipfile

    target = cfg.paths.raw / "kaggle" / ref.replace("/", "__") / "archive.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w") as zf:
        for name, text in members.items():
            zf.writestr(name, text)


def materialised(cfg, dataset_id: str, slice_id: str = "all"):
    adapter = registry_for(cfg).adapter(dataset_id)
    mat = cache.materialise(cfg, adapter, slice_id)
    frame = mat.read()
    schema.validate(frame, capabilities=adapter.capabilities())
    assert capability_mismatches(adapter.capabilities(), frame) == []
    return frame, mat


class TestAmazonFineFood:
    def test_variant_copies_collapse_onto_one_product_and_are_counted(self, tmp_cfg) -> None:
        write_archive(tmp_cfg, "snap/amazon-fine-food-reviews", {"Reviews.csv": FINE_FOOD})
        frame, mat = materialised(tmp_cfg, "amazon_fine_food")
        assert len(frame) == 3
        coffee = frame[frame["body"].str.startswith("This coffee")]
        assert coffee["product_id"].tolist() == ["B001"], "kept under the lowest product id"
        assert mat.meta["drop_reasons"]["same review listed under several product variants"] == 1

    def test_field_mapping(self, tmp_cfg) -> None:
        write_archive(tmp_cfg, "snap/amazon-fine-food-reviews", {"Reviews.csv": FINE_FOOD})
        frame, _ = materialised(tmp_cfg, "amazon_fine_food")
        dog = frame[frame["reviewer_id"] == "U3"].iloc[0]
        assert dog["review_id"] == "ff_4"
        assert dog["helpful_votes"] == 4
        assert dog["timestamp"] == pd.Timestamp("2011-06-13", tz="UTC")
        assert frame["verified_purchase"].isna().all()


class TestWomensClothing:
    def test_no_reviewer_or_dates_and_missing_department_counted(self, tmp_cfg) -> None:
        write_archive(tmp_cfg, "nicapotato/womens-ecommerce-clothing-reviews",
                      {"Womens Clothing E-Commerce Reviews.csv": CLOTHING})
        frame, mat = materialised(tmp_cfg, "womens_clothing")
        assert len(frame) == 2
        assert frame["reviewer_id"].isna().all() and frame["timestamp"].isna().all()
        assert mat.meta["drop_reasons"]["no department recorded"] == 1
        assert frame["helpful_votes"].tolist() == [0, 4]

    def test_department_slice(self, tmp_cfg) -> None:
        write_archive(tmp_cfg, "nicapotato/womens-ecommerce-clothing-reviews",
                      {"Womens Clothing E-Commerce Reviews.csv": CLOTHING})
        frame, _ = materialised(tmp_cfg, "womens_clothing", "Dresses")
        assert set(frame["product_category"]) == {"Dresses"}


class TestFlipkart:
    def test_headline_and_text_columns_are_crossed_over(self, tmp_cfg) -> None:
        write_archive(tmp_cfg, "niraliivaghani/flipkart-product-customer-reviews-dataset",
                      {"Dataset-SA.csv": FLIPKART})
        frame, mat = materialised(tmp_cfg, "flipkart_reviews")
        first = frame.iloc[0]
        assert first["title"] == "super!"
        assert first["body"].startswith("great cooler")
        assert mat.meta["drop_reasons"]["rating outside 1-5"] == 1, "a product name in the Rate column"
        assert frame["product_id"].nunique() == 1, "same product name, same stable id"


class TestDatafiniti:
    def test_overlapping_exports_deduplicated_and_usernames_ignored(self, tmp_cfg) -> None:
        write_archive(tmp_cfg, "datafiniti/consumer-reviews-of-amazon-products", {
            "1429_1.csv": DATAFINITI_A,
            "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv": DATAFINITI_B,
            "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv": DATAFINITI_C,
        })
        frame, mat = materialised(tmp_cfg, "datafiniti_amazon_devices")
        assert len(frame) == 3
        assert mat.meta["drop_reasons"]["same review in more than one of the three exports"] == 1
        assert frame["reviewer_id"].isna().all(), "display names are not account ids"
        assert (frame["timestamp"] == frame["timestamp"].dt.normalize()).all()


    def test_one_review_listed_under_several_variants_is_kept_once(self, tmp_cfg) -> None:
        """The quirk AmazonFineFood already handles, left unhandled here.

        The export repeats a review under every variant it was listed on: 28%
        of rows. Left in, each copy has an exact twin, and a model that has
        learned exact twins from rings reads the corpus as coordinated — a
        retrain did exactly that, distrusting 29.5% of it. Same reviewer name,
        date, rating and text under different product ids is one review.
        """
        variant = DATAFINITI_A + (
            "P9,Kindle Blue,B09,Amazon,,,Amazon,2017-01-13T00:00:00.000Z,,,,True,,0,5,,"
            "This kindle is light and the screen is easy on the eyes,Great,,,Mike\n"
        )
        write_archive(tmp_cfg, "datafiniti/consumer-reviews-of-amazon-products", {
            "1429_1.csv": variant,
            "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv": DATAFINITI_B,
            "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv": DATAFINITI_C,
        })
        frame, mat = materialised(tmp_cfg, "datafiniti_amazon_devices")
        assert frame["body"].str.startswith("This kindle is light").sum() == 1
        assert mat.meta["drop_reasons"]["same review listed under several product variants"] == 1

    def test_the_same_words_from_different_people_are_not_collapsed(self, tmp_cfg) -> None:
        """Only a listing copy goes: another name, or another day, is another review."""
        other = DATAFINITI_A + (
            "P9,Kindle Blue,B09,Amazon,,,Amazon,2017-01-13T00:00:00.000Z,,,,True,,0,5,,"
            "This kindle is light and the screen is easy on the eyes,Great,,,Priya\n"
        )
        write_archive(tmp_cfg, "datafiniti/consumer-reviews-of-amazon-products", {
            "1429_1.csv": other,
            "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv": DATAFINITI_B,
            "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv": DATAFINITI_C,
        })
        frame, _ = materialised(tmp_cfg, "datafiniti_amazon_devices")
        assert frame["body"].str.startswith("This kindle is light").sum() == 2


class TestCacheRevision:
    """A cached slice written by an older version of its adapter is stale.

    The cache used to be keyed by dataset and slice alone, so a corrected
    adapter kept serving the uncorrected data it had cached before.
    """

    def test_a_revised_adapter_does_not_read_an_older_cache(self, tmp_cfg, monkeypatch) -> None:
        from src.datasets import cache
        from src.datasets.adapters.kaggle_csv import DatafinitiAmazon

        write_archive(tmp_cfg, "datafiniti/consumer-reviews-of-amazon-products", {
            "1429_1.csv": DATAFINITI_A,
            "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv": DATAFINITI_B,
            "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv": DATAFINITI_C,
        })
        materialised(tmp_cfg, "datafiniti_amazon_devices")
        adapter = registry_for(tmp_cfg).adapter("datafiniti_amazon_devices")
        assert cache.cached(tmp_cfg, "datafiniti_amazon_devices", "all", adapter=adapter) is not None

        monkeypatch.setattr(DatafinitiAmazon, "REVISION", DatafinitiAmazon.REVISION + 1)
        adapter = registry_for(tmp_cfg).adapter("datafiniti_amazon_devices")
        assert cache.cached(tmp_cfg, "datafiniti_amazon_devices", "all", adapter=adapter) is None

    def test_a_cache_from_before_revisions_counts_as_revision_one(self, tmp_cfg) -> None:
        """So adapters that never changed keep their caches."""
        from src.datasets.base import DatasetAdapter

        assert DatasetAdapter.REVISION == 1


class TestUnavailable:
    def test_missing_archive_explains_how_to_get_it(self, tmp_cfg, monkeypatch) -> None:
        import requests

        from src.datasets.base import DatasetUnavailable

        def offline(*args, **kwargs):
            raise requests.ConnectionError("no network in the offline suite")

        monkeypatch.setattr(requests, "get", offline)
        adapter = registry_for(tmp_cfg).adapter("womens_clothing")
        with pytest.raises(DatasetUnavailable) as caught:
            list(adapter.load("all"))
        assert "kaggle.com/datasets/nicapotato" in caught.value.instructions
        assert str(adapter.archive) in caught.value.instructions


# ---------------------------------------------------------------------------
# Uploads
# ---------------------------------------------------------------------------


class TestUserUpload:
    CSV = """id,asin,user_id,stars,review_text,date,helpful
1,A,u1,5,Works exactly as described and arrived early,2024-01-02 10:15:00,3
2,A,u2,1,Broke on the second day of normal use,2024-01-05 18:40:00,0
3,B,,4,Solid value for the price and easy to set up,2024-02-11 09:05:00,1
4,B,u4,2,Instructions were missing and support never replied,2024-02-12 21:30:00,0
"""

    def upload(self, tmp_cfg, tmp_path, licence="CC0-1.0"):
        from src.datasets.adapters import user_upload

        src = tmp_path / "mine.csv"
        src.write_text(self.CSV, encoding="utf-8")
        return user_upload.register(
            tmp_cfg, src, display_name="My shop export", licence=licence,
            licence_source="stated by the uploader", citation="Own data, 2026.",
        )

    def test_capabilities_are_read_from_the_data(self, tmp_cfg, tmp_path) -> None:
        entry = self.upload(tmp_cfg, tmp_path)
        caps = entry.capabilities
        assert caps.has_product_id and caps.has_timestamp and caps.has_helpful_votes
        assert caps.timestamp_resolution == "second"
        assert not caps.has_reviewer_id, "a reviewer column missing on one row in four is not an id"
        assert any("user_id" in n for n in entry.notes)

    def test_upload_loads_through_the_registry(self, tmp_cfg, tmp_path) -> None:
        self.upload(tmp_cfg, tmp_path)
        (entry,) = [e for e in registry_for(tmp_cfg).picker() if e.source == "upload"]
        frame, _ = materialised(tmp_cfg, entry.id)
        assert len(frame) == 4
        assert frame["reviewer_id"].isna().all()

    def test_an_upload_without_a_licence_is_withheld(self, tmp_cfg, tmp_path) -> None:
        entry = self.upload(tmp_cfg, tmp_path, licence="unknown")
        assert entry.id in {e.id for e, _ in registry_for(tmp_cfg).withheld()}


class TestUploadProvenance:
    """A licence is demanded of third-party data, not of your own.

    SPEC_v3 §3.2 withholds a corpus whose licence cannot be verified, which
    guards against shipping *someone else's* data on unchecked terms. Data the
    uploader generated has no third-party terms to verify, so requiring a
    licence for it would enforce the rule against its own purpose.
    """

    @staticmethod
    def _csv(tmp_path):
        path = tmp_path / "synthetic.csv"
        path.write_text(
            "review_id,product_id,rating,body\n"
            + "\n".join(f"s{i},p{i % 3},{1 + i % 5},A synthetic review body number {i} for testing."
                        for i in range(30)),
            encoding="utf-8",
        )
        return path

    def test_own_data_needs_no_licence(self, tmp_cfg, tmp_path) -> None:
        from src.datasets.adapters import user_upload

        entry = user_upload.register(
            tmp_cfg, self._csv(tmp_path), display_name="My synthetic corpus", provenance="own"
        )
        assert entry.blocked_reason is None, "own data was withheld from the picker"
        assert entry.licence_verified
        assert "synthetic" in entry.licence.lower() or "own" in entry.licence.lower()

    def test_third_party_still_needs_one(self, tmp_cfg, tmp_path) -> None:
        from src.datasets.adapters import user_upload

        with pytest.raises(user_upload.UploadError, match="third-party"):
            user_upload.register(
                tmp_cfg, self._csv(tmp_path), display_name="Someone else's", provenance="third-party"
            )

    def test_third_party_with_a_licence_is_accepted(self, tmp_cfg, tmp_path) -> None:
        from src.datasets.adapters import user_upload

        entry = user_upload.register(
            tmp_cfg, self._csv(tmp_path), display_name="Public corpus", provenance="third-party",
            licence="CC0-1.0", licence_source="its Kaggle page",
        )
        assert entry.blocked_reason is None

    def test_an_unknown_provenance_is_refused(self, tmp_cfg, tmp_path) -> None:
        from src.datasets.adapters import user_upload

        with pytest.raises(user_upload.UploadError, match="provenance"):
            user_upload.register(
                tmp_cfg, self._csv(tmp_path), display_name="Mystery", provenance="borrowed"
            )


class TestUploadColumnMatching:
    """Real exports rarely use the contract's own column names.

    A Datafiniti-style file names its columns `reviews.text`, `reviews.rating`,
    `reviews.date` — the review fields nested under a product row. Refusing
    that file for having "no column found for 'body'" sends the user to write a
    mapping by hand for a convention that is entirely predictable.
    """

    DATAFINITI = [
        "id", "dateAdded", "dateUpdated", "name", "brand", "manufacturer", "categories",
        "primaryCategories", "reviews.date", "reviews.didPurchase", "reviews.doRecommend",
        "reviews.numHelpful", "reviews.rating", "reviews.title", "reviews.text",
        "reviews.username", "sentiment", "productPrice",
    ]

    def test_a_dotted_prefix_is_seen_through(self) -> None:
        from src.datasets.adapters.user_upload import resolve_columns

        resolved = resolve_columns(self.DATAFINITI)
        assert resolved["body"] == "reviews.text"
        assert resolved["rating"] == "reviews.rating"
        assert resolved["title"] == "reviews.title"
        assert resolved["timestamp"] == "reviews.date"

    def test_a_product_id_is_not_mistaken_for_a_review_id(self) -> None:
        """`id` on this file identifies the product, and repeats across reviews."""
        from src.datasets.adapters.user_upload import resolve_columns

        resolved = resolve_columns(self.DATAFINITI)
        assert resolved.get("product_id") == "id", "the product column was not found"
        assert resolved.get("review_id") != "id", (
            "a repeating product id was accepted as a unique review id"
        )

    def test_spaces_and_hyphens_match_too(self) -> None:
        from src.datasets.adapters.user_upload import resolve_columns

        resolved = resolve_columns(["Review Text", "Star-Rating", "Reviewer ID"])
        assert resolved["body"] == "Review Text"
        assert resolved["rating"] == "Star-Rating"
        assert resolved["reviewer_id"] == "Reviewer ID"

    def test_an_explicit_mapping_still_wins(self) -> None:
        from src.datasets.adapters.user_upload import resolve_columns

        resolved = resolve_columns(self.DATAFINITI, {"body": "reviews.title"})
        assert resolved["body"] == "reviews.title"

    def test_a_repeating_review_id_column_is_refused(self, tmp_cfg, tmp_path) -> None:
        """Ids that are not unique are dropped and generated instead."""
        from src.datasets.adapters import user_upload

        path = tmp_path / "dupes.csv"
        path.write_text(
            "id,reviews.rating,reviews.text\n"
            + "\n".join(f"p{i // 4},{1 + i % 5},Review body number {i} with enough words."
                        for i in range(24)),
            encoding="utf-8",
        )
        entry = user_upload.register(
            tmp_cfg, path, display_name="Repeating ids", provenance="own"
        )
        adapter = registry_for(tmp_cfg).adapter(entry.id)
        frame = pd.concat(list(adapter.load("all")))
        assert frame["review_id"].is_unique, "duplicate review ids reached the contract"

"""Kaggle-hosted CSV corpora (SPEC_v3 §3.1).

Files are looked for under ``data/raw/kaggle/{owner}__{slug}/``. When absent
they are fetched through the Kaggle API: with the user's token if
``KAGGLE_USERNAME``/``KAGGLE_KEY`` or ``~/.kaggle/kaggle.json`` is present,
anonymously otherwise, which Kaggle allows for public datasets. If neither
works, :class:`~src.datasets.base.DatasetUnavailable` carries the manual steps:
the page to download from and the exact path to put the archive at. It never
fails silently, and never leaves a spinner running with no explanation.

Each subclass maps one source's columns onto the contract and handles that
source's quirks, recording every row it removes and why.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import Iterator

import pandas as pd

from src.datasets.base import DatasetAdapter, DatasetUnavailable
from src.logging_conf import get_logger

log = get_logger(__name__)

API = "https://www.kaggle.com/api/v1/datasets/download/{ref}"
ARCHIVE = "archive.zip"
CHUNK_ROWS = 100_000


def _credentials() -> tuple[str, str] | None:
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if user and key:
        return user, key
    token = Path.home() / ".kaggle" / "kaggle.json"
    if token.exists():
        payload = json.loads(token.read_text(encoding="utf-8"))
        return payload.get("username", ""), payload.get("key", "")
    return None


def _hash_ids(prefix: str, values: pd.Series) -> pd.Series:
    """Deterministic short ids for a source that has only names."""
    return values.astype("string").map(
        lambda v: f"{prefix}{hashlib.blake2b(str(v).encode('utf-8'), digest_size=6).hexdigest()}"
    ).astype("string")


class KaggleCSVAdapter(DatasetAdapter):
    """Base for one Kaggle dataset. ``options.kaggle`` is ``owner/slug``."""

    @property
    def ref(self) -> str:
        return self.entry.options["kaggle"]

    @property
    def directory(self) -> Path:
        return self.raw_root / "kaggle" / self.ref.replace("/", "__")

    @property
    def archive(self) -> Path:
        return self.directory / ARCHIVE

    def _instructions(self) -> str:
        return (
            f"Download the archive from https://www.kaggle.com/datasets/{self.ref} "
            f"(the Download button, which needs a free Kaggle account) and save it as\n"
            f"  {self.archive}\n"
            "Alternatively put a Kaggle API token in ~/.kaggle/kaggle.json, or set "
            "KAGGLE_USERNAME and KAGGLE_KEY, and start the run again."
        )

    def ensure_available(self) -> None:
        if self.archive.exists():
            return
        import requests

        self.directory.mkdir(parents=True, exist_ok=True)
        creds = _credentials()
        log.info("%s: downloading %s from Kaggle (%s)", self.id, self.ref, "token" if creds else "anonymous")
        try:
            response = requests.get(API.format(ref=self.ref), auth=creds, timeout=600, stream=True)
            response.raise_for_status()
            tmp = self.archive.with_suffix(".part")
            with tmp.open("wb") as fh:
                for block in response.iter_content(1 << 20):
                    fh.write(block)
            if not zipfile.is_zipfile(tmp):
                tmp.unlink()
                raise ValueError("the response was not a zip archive")
            tmp.replace(self.archive)
        except Exception as exc:
            raise DatasetUnavailable(
                f"{self.display_name} is not on disk and could not be downloaded ({type(exc).__name__}: {exc}).",
                self._instructions(),
            ) from exc

    def read_csv(self, member: str, **kwargs) -> pd.DataFrame:
        with zipfile.ZipFile(self.archive) as zf:
            with zf.open(member) as fh:
                return pd.read_csv(fh, **kwargs)

    def chunks(self, frame: pd.DataFrame) -> Iterator[pd.DataFrame]:
        for start in range(0, len(frame), CHUNK_ROWS):
            yield frame.iloc[start : start + CHUNK_ROWS]


class AmazonFineFood(KaggleCSVAdapter):
    """SNAP's Amazon Fine Food Reviews, 1999-2012.

    The quirk that matters: Amazon lists one review on every variant of a
    product (each flavour, each pack size), and the export repeats it under
    each variant's id. About 30% of rows are such copies. Left in, every one
    reads as a coordinated near-duplicate posted by one account across several
    products at the same instant, which is the relational family's strongest
    signal, and the corpus would audit as heavily manipulated for a reason that
    has nothing to do with manipulation. Copies are collapsed onto the lowest
    product id and counted.
    """

    MEMBER = "Reviews.csv"

    def iter_raw(self, slice_id: str) -> Iterator[pd.DataFrame]:
        raw = self.read_csv(self.MEMBER, dtype={"ProductId": str, "UserId": str})
        raw = raw.sort_values(["UserId", "Time", "Text", "ProductId"], kind="stable")
        copies = raw.duplicated(subset=["UserId", "Time", "Text"], keep="first")
        self.source_drops["same review listed under several product variants"] = int(copies.sum())
        self.source_notes.append(
            f"{int(copies.sum()):,} rows were one review repeated across product variants (same "
            "reviewer, text and timestamp under different product ids). Each is kept once, under "
            "the lowest product id. Left in, they read as coordinated cross-product duplication."
        )
        yield from self.chunks(raw[~copies].sort_values("Id", kind="stable"))

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "review_id": "ff_" + raw["Id"].astype("string"),
                "product_id": raw["ProductId"].astype("string"),
                "reviewer_id": raw["UserId"].astype("string"),
                "rating": pd.to_numeric(raw["Score"], errors="coerce"),
                "title": raw["Summary"].astype("string"),
                "body": raw["Text"].astype("string"),
                "timestamp": pd.to_datetime(pd.to_numeric(raw["Time"], errors="coerce"), unit="s", utc=True),
                "helpful_votes": pd.to_numeric(raw["HelpfulnessNumerator"], errors="coerce"),
            }
        )


class WomensClothing(KaggleCSVAdapter):
    """Women's E-Commerce Clothing Reviews: anonymised, no reviewer id, no dates.

    The deliberately reduced-capability entry (SPEC_v3 §3). ``Age`` describes
    the reviewer but identifies nobody, so it is not a reviewer id and is not
    used as one.
    """

    MEMBER = "Womens Clothing E-Commerce Reviews.csv"

    def iter_raw(self, slice_id: str) -> Iterator[pd.DataFrame]:
        raw = self.read_csv(self.MEMBER)
        no_department = raw["Department Name"].isna()
        self.source_drops["no department recorded"] = int(no_department.sum())
        raw = raw[~no_department]
        if slice_id != "all":
            raw = raw[raw["Department Name"].astype("string").str.replace(" ", "_") == slice_id]
        yield from self.chunks(raw)

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "review_id": "wc_" + raw["Unnamed: 0"].astype("string"),
                "product_id": "wc_" + raw["Clothing ID"].astype("string"),
                "rating": pd.to_numeric(raw["Rating"], errors="coerce"),
                "title": raw["Title"].astype("string"),
                "body": raw["Review Text"].astype("string"),
                "helpful_votes": pd.to_numeric(raw["Positive Feedback Count"], errors="coerce"),
                "product_category": raw["Department Name"].astype("string"),
            }
        )


class FlipkartReviews(KaggleCSVAdapter):
    """Flipkart product reviews (Indian market): text, rating and product only.

    The columns are named against their contents. ``Review`` holds a one- or
    two-word headline ("super!", "fair") and ``Summary`` holds the review
    itself, so the mapping crosses them over. A handful of rows carry a product
    name in ``Rate``; they fail the rating range check and are dropped with that
    reason. ``Sentiment`` is a label derived from the rating, not a deception
    label, and is not used.
    """

    MEMBER = "Dataset-SA.csv"

    def iter_raw(self, slice_id: str) -> Iterator[pd.DataFrame]:
        yield from self.chunks(self.read_csv(self.MEMBER, dtype=str))

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "review_id": "fk_" + raw.index.astype("string"),
                "product_id": _hash_ids("fk_", raw["product_name"]),
                "rating": pd.to_numeric(raw["Rate"], errors="coerce"),
                "title": raw["Review"].astype("string"),
                "body": raw["Summary"].astype("string"),
            }
        )


class DatafinitiAmazon(KaggleCSVAdapter):
    """Datafiniti's reviews of Amazon's own devices (Kindle, Echo, Fire TV).

    Shipped as three overlapping exports. The same review appears in more than
    one, so rows are deduplicated across files on (product, date, rating,
    text), and the count is recorded.

    Like Amazon Fine Food, the export also repeats one review under every
    product variant it was listed on — 28% of rows. Left in, each copy has an
    exact twin under another product, which is what a copy-pasting ring looks
    like; a retrain that learned exact twins from rings distrusted 29.5% of this
    corpus for it. The same name, date, rating and text under different product
    ids is one review, kept once under the lowest product id and counted. The
    name is used only to tell listing copies from different people who happen
    to write the same words, never as a reviewer id.

    ``reviews.username`` is a display name ("Mike" posts 138 times, "ByAmazon
    Customer" 889), not an account id. Treating it as a reviewer id would merge
    thousands of strangers into a few prolific accounts, so the corpus is
    declared to have no reviewer id and the column is not read.
    ``reviews.numHelpful`` is missing on 43% of one export, so vote counts are
    not declared either.
    """

    MEMBERS = (
        "1429_1.csv",
        "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products.csv",
        "Datafiniti_Amazon_Consumer_Reviews_of_Amazon_Products_May19.csv",
    )
    KEY = ["id", "reviews.date", "reviews.rating", "reviews.text"]
    #: One review listed under several product variants.
    VARIANT_KEY = ["reviews.username", "reviews.date", "reviews.rating", "reviews.text"]
    #: 2: variant copies are collapsed.
    REVISION = 2

    def iter_raw(self, slice_id: str) -> Iterator[pd.DataFrame]:
        frames = [self.read_csv(m, dtype=str).assign(_member=m) for m in self.MEMBERS]
        raw = pd.concat(frames, ignore_index=True)
        repeats = raw.duplicated(subset=self.KEY, keep="first")
        self.source_drops["same review in more than one of the three exports"] = int(repeats.sum())
        self.source_notes.append(
            f"{int(repeats.sum()):,} rows repeated a review already present in another of the "
            "dataset's three overlapping export files, and were kept once."
        )
        raw = raw[~repeats].sort_values(self.VARIANT_KEY + ["id"], kind="stable", na_position="last")
        # Only rows that carry all four fields can be told apart as a listing
        # copy; a row missing its name or date is kept rather than guessed at.
        complete = raw[self.VARIANT_KEY].notna().all(axis=1)
        variants = complete & raw.duplicated(subset=self.VARIANT_KEY, keep="first")
        self.source_drops["same review listed under several product variants"] = int(variants.sum())
        self.source_notes.append(
            f"{int(variants.sum()):,} rows were one review repeated across product variants (same "
            "name, date, rating and text under different product ids). Each is kept once, under the "
            "lowest product id. Left in, they read as coordinated cross-product copying."
        )
        yield from self.chunks(raw[~variants].sort_index(kind="stable").reset_index(drop=True))

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        key = raw[self.KEY].fillna("").agg("|".join, axis=1)
        return pd.DataFrame(
            {
                "review_id": _hash_ids("df_", key),
                "product_id": "df_" + raw["id"].astype("string"),
                "rating": pd.to_numeric(raw["reviews.rating"], errors="coerce"),
                "title": raw["reviews.title"].astype("string"),
                "body": raw["reviews.text"].astype("string"),
                "timestamp": pd.to_datetime(raw["reviews.date"], errors="coerce", utc=True).dt.normalize(),
            }
        )

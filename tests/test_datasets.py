"""Dataset registry, capabilities, cache and sampling (SPEC_v3 §2-§4, phase V0).

Everything here runs against :class:`StubAdapter`, an in-memory corpus, so the
registry's rules are tested independently of any real download.
"""

from __future__ import annotations

from typing import Iterator

import pandas as pd
import pytest
import yaml

from src.data import schema
from src.datasets import cache, sampling
from src.datasets.base import (
    DatasetAdapter,
    DatasetCapabilities,
    DatasetError,
    capability_mismatches,
    observe_capabilities,
)
from src.datasets.registry import DatasetBlocked, Registry, parse_entry, read_catalogue

N_ROWS = 120


def stub_rows(n: int = N_ROWS, *, with_reviewer: bool = True) -> pd.DataFrame:
    rows = {
        "review_id": [f"r{i:04d}" for i in range(n)],
        "product_id": [f"p{i % 12:02d}" for i in range(n)],
        "rating": [float(1 + i % 5) for i in range(n)],
        "body": [f"review number {i} says the product was fine" for i in range(n)],
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="7h", tz="UTC"),
    }
    if with_reviewer:
        rows["reviewer_id"] = [f"u{i % 40:03d}" for i in range(n)]
    return pd.DataFrame(rows)


class StubAdapter(DatasetAdapter):
    """In-memory corpus. Counts how often the source is actually read."""

    reads = 0

    def iter_raw(self, slice_id: str) -> Iterator[pd.DataFrame]:
        type(self).reads += 1
        frame = stub_rows(with_reviewer=self.entry.capabilities.has_reviewer_id)
        if slice_id == "half":
            frame = frame.iloc[: N_ROWS // 2]
        for start in range(0, len(frame), 50):
            yield frame.iloc[start : start + 50]

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        return raw.copy()


class SmugglingAdapter(StubAdapter):
    """Declares no reviewer id, then emits one anyway."""

    def to_contract(self, raw: pd.DataFrame) -> pd.DataFrame:
        return raw.assign(reviewer_id="u-fabricated")


def entry_dict(**overrides) -> dict:
    base = {
        "id": "stub",
        "display_name": "Stub corpus",
        "adapter": "tests.test_datasets:StubAdapter",
        "source": "kaggle",
        "licence": "CC0-1.0",
        "licence_source": "test fixture",
        "citation": "A. Stub. A corpus. 2026.",
        "homepage": "https://example.invalid",
        "description": "In-memory corpus for the registry tests.",
        "capabilities": {
            "has_reviewer_id": True,
            "has_timestamp": True,
            "has_verified_flag": False,
            "has_weak_labels": False,
            "has_product_id": True,
            "rating_scale": "1-5",
            "approx_size": N_ROWS,
            "timestamp_resolution": "second",
        },
        "slices": [
            {"id": "all", "label": "Everything", "approx_size": N_ROWS},
            {"id": "half", "label": "First half", "approx_size": N_ROWS // 2},
        ],
    }
    for key, value in overrides.items():
        if key == "capabilities":
            base["capabilities"] = {**base["capabilities"], **value}
        else:
            base[key] = value
    return base


def registry(*entries: dict, raw_root=".") -> Registry:
    return Registry([parse_entry(e) for e in entries or (entry_dict(),)], raw_root)


# ---------------------------------------------------------------------------
# Capabilities
# ---------------------------------------------------------------------------


class TestCapabilities:
    def test_fields_follow_the_flags(self) -> None:
        caps = parse_entry(entry_dict()).capabilities
        assert caps.fields() == {"reviewer_id", "product_id", "timestamp", "time_of_day"}

    def test_day_resolution_timestamps_do_not_supply_time_of_day(self) -> None:
        caps = parse_entry(entry_dict(capabilities={"timestamp_resolution": "day"})).capabilities
        assert "timestamp" in caps.fields()
        assert "time_of_day" not in caps.fields()

    def test_timestamps_must_declare_a_resolution(self) -> None:
        with pytest.raises(ValueError, match="timestamp_resolution"):
            DatasetCapabilities(True, True, False, False, True, "1-5", 1)

    def test_resolution_without_timestamps_is_contradictory(self) -> None:
        with pytest.raises(ValueError, match="has_timestamp is false"):
            DatasetCapabilities(True, False, False, False, True, "1-5", 1, timestamp_resolution="day")

    def test_unknown_rating_scale_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="rating_scale"):
            DatasetCapabilities(True, False, False, False, True, "0-10", 1)

    def test_observation_matches_a_truthful_declaration(self) -> None:
        adapter = registry().adapter("stub")
        frame = pd.concat(adapter.load("all"))
        assert capability_mismatches(adapter.capabilities(), frame) == []

    def test_observation_catches_a_false_declaration(self) -> None:
        adapter = registry().adapter("stub")
        frame = pd.concat(adapter.load("all"))
        lying = DatasetCapabilities(True, True, True, False, True, "1-5", N_ROWS, timestamp_resolution="second")
        assert any("has_verified_flag" in m for m in capability_mismatches(lying, frame))

    def test_midnight_timestamps_are_observed_as_day_resolution(self) -> None:
        frame = schema.coerce(stub_rows().assign(timestamp=pd.Timestamp("2024-03-01", tz="UTC")))
        assert observe_capabilities(frame)["timestamp_resolution"] == "day"


# ---------------------------------------------------------------------------
# Registry and the licence guard
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_lookup_and_adapter_resolution(self) -> None:
        reg = registry()
        assert reg.get("stub").display_name == "Stub corpus"
        assert isinstance(reg.adapter("stub"), StubAdapter)

    def test_unknown_dataset_names_the_alternatives(self) -> None:
        with pytest.raises(KeyError, match="stub"):
            registry().get("nope")

    def test_duplicate_ids_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="duplicate"):
            registry(entry_dict(), entry_dict())

    @pytest.mark.parametrize("licence", ["unknown", "", "Unknown", "TBD"])
    def test_unverified_licence_blocks_the_picker(self, licence: str) -> None:
        reg = registry(entry_dict(), entry_dict(id="unlicensed", licence=licence))
        assert [e.id for e in reg.picker()] == ["stub"]
        assert [e.id for e, _ in reg.withheld()] == ["unlicensed"]

    def test_a_named_licence_without_its_source_is_still_unverified(self) -> None:
        reg = registry(entry_dict(licence_source=""))
        assert reg.picker() == []

    def test_non_english_corpus_is_withheld_with_a_reason(self) -> None:
        reg = registry(entry_dict(capabilities={"language": "pt"}))
        (entry, reason), = reg.withheld()
        assert "English-only" in reason

    def test_blocked_dataset_refuses_analysis(self) -> None:
        reg = registry(entry_dict(licence="unknown"))
        with pytest.raises(DatasetBlocked, match="Licence not verified"):
            reg.adapter("stub")

    def test_gates_may_still_load_a_blocked_dataset_explicitly(self) -> None:
        reg = registry(entry_dict(licence="unknown"))
        assert isinstance(reg.adapter("stub", allow_blocked=True), StubAdapter)

    def test_catalogue_round_trips_through_yaml(self, tmp_path) -> None:
        path = tmp_path / "catalogue.yaml"
        path.write_text(yaml.safe_dump({"datasets": [entry_dict()]}), encoding="utf-8")
        (entry,) = read_catalogue(path)
        assert entry.capabilities.approx_size == N_ROWS
        assert [s.id for s in entry.slices] == ["all", "half"]

    def test_shipped_catalogue_parses_and_every_adapter_resolves(self, cfg) -> None:
        from src.datasets.registry import registry_for, resolve_adapter_class

        for entry in registry_for(cfg).entries():
            resolve_adapter_class(entry.adapter)
            assert entry.citation, f"{entry.id}: every entry needs a citation (§3.2)"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


class TestLoading:
    def test_limit_is_exact_across_batches(self) -> None:
        batches = list(registry().adapter("stub").load("all", limit=77))
        assert sum(len(b) for b in batches) == 77

    def test_source_is_the_dataset_id(self) -> None:
        frame = pd.concat(registry().adapter("stub").load("all"))
        assert set(frame["source"]) == {"stub"}

    def test_unknown_slice_fails_before_reading(self) -> None:
        StubAdapter.reads = 0
        with pytest.raises(KeyError, match="half"):
            next(registry().adapter("stub").load("missing"))
        assert StubAdapter.reads == 0

    def test_absent_fields_stay_null_rather_than_filled(self) -> None:
        reg = registry(entry_dict(capabilities={"has_reviewer_id": False}))
        frame = pd.concat(reg.adapter("stub").load("all"))
        assert frame["reviewer_id"].isna().all()
        assert frame["helpful_votes"].isna().all(), "absent vote counts must not become zeros"
        assert frame["verified_purchase"].isna().all()

    def test_an_adapter_cannot_emit_a_field_it_disowns(self) -> None:
        reg = registry(
            entry_dict(adapter="tests.test_datasets:SmugglingAdapter", capabilities={"has_reviewer_id": False})
        )
        with pytest.raises(DatasetError, match="fabricating"):
            list(reg.adapter("stub").load("all"))


# ---------------------------------------------------------------------------
# Schema, as v3 reshapes it
# ---------------------------------------------------------------------------


class TestCapabilityAwareSchema:
    def caps(self, **flags) -> DatasetCapabilities:
        return parse_entry(entry_dict(capabilities=flags)).capabilities

    def frame(self, **cols) -> pd.DataFrame:
        return schema.coerce(stub_rows().assign(source="stub", **cols))

    def test_declared_field_may_not_have_nulls(self) -> None:
        df = self.frame()
        df.loc[df.index[:3], "reviewer_id"] = pd.NA
        with pytest.raises(schema.SchemaError, match="has_reviewer_id=True"):
            schema.validate(df, capabilities=self.caps())

    def test_undeclared_field_may_not_have_values(self) -> None:
        with pytest.raises(schema.SchemaError, match="fabricated"):
            schema.validate(self.frame(), capabilities=self.caps(has_reviewer_id=False))

    def test_without_a_declaration_governed_fields_are_all_or_nothing(self) -> None:
        df = self.frame()
        df.loc[df.index[:3], "timestamp"] = pd.NaT
        with pytest.raises(schema.SchemaError, match="all-or-nothing"):
            schema.validate(df)

    def test_injected_rows_must_say_so(self) -> None:
        df = self.frame(is_synthetic=True)
        with pytest.raises(schema.SchemaError, match="injection"):
            schema.validate(df)


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class TestCache:
    def test_second_run_of_a_slice_does_not_reread_the_source(self, tmp_cfg) -> None:
        adapter = registry().adapter("stub")
        StubAdapter.reads = 0
        first = cache.materialise(tmp_cfg, adapter, "all")
        second = cache.materialise(tmp_cfg, adapter, "all")
        assert StubAdapter.reads == 1
        assert first.path == second.path == tmp_cfg.paths.cache / "stub" / "all.parquet"

    def test_refresh_is_an_explicit_reread(self, tmp_cfg) -> None:
        adapter = registry().adapter("stub")
        cache.materialise(tmp_cfg, adapter, "all")
        StubAdapter.reads = 0
        cache.materialise(tmp_cfg, adapter, "all", refresh=True)
        assert StubAdapter.reads == 1

    def test_partial_cache_is_reused_only_when_it_is_big_enough(self, tmp_cfg) -> None:
        adapter = registry().adapter("stub")
        small = cache.materialise(tmp_cfg, adapter, "all", limit=40)
        assert not small.complete
        StubAdapter.reads = 0
        assert cache.materialise(tmp_cfg, adapter, "all", limit=30).rows == small.rows
        assert StubAdapter.reads == 0
        bigger = cache.materialise(tmp_cfg, adapter, "all", limit=100)
        assert StubAdapter.reads == 1 and bigger.rows > small.rows

    def test_meta_records_licence_citation_and_drops(self, tmp_cfg) -> None:
        mat = cache.materialise(tmp_cfg, registry().adapter("stub"), "all")
        assert mat.meta["licence"] == "CC0-1.0"
        assert mat.meta["citation"].startswith("A. Stub")
        assert "body shorter than min_body_tokens" in mat.meta["drop_reasons"]
        assert mat.complete

    def test_cached_frame_round_trips_with_contract_dtypes(self, tmp_cfg) -> None:
        mat = cache.materialise(tmp_cfg, registry().adapter("stub"), "all")
        frame = mat.read()
        for col, dtype in schema.COLUMNS.items():
            assert str(frame[col].dtype) == dtype, col


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


class TestSampling:
    def frame(self) -> pd.DataFrame:
        return schema.coerce(stub_rows().assign(source="stub"))

    def test_same_seed_same_sample(self) -> None:
        a = sampling.sample(self.frame(), 50, seed=42)
        b = sampling.sample(self.frame(), 50, seed=42)
        assert a["review_id"].tolist() == b["review_id"].tolist()

    def test_different_seed_different_sample(self) -> None:
        a = sampling.sample(self.frame(), 50, seed=1)
        b = sampling.sample(self.frame(), 50, seed=2)
        assert set(a["review_id"]) != set(b["review_id"])

    def test_size_is_exact(self) -> None:
        assert len(sampling.sample(self.frame(), 53, seed=42)) == 53

    def test_whole_products_except_at_most_one(self) -> None:
        full = self.frame()
        per_product = full.groupby("product_id").size()
        got = sampling.sample(full, 53, seed=42).groupby("product_id").size()
        truncated = [p for p, n in got.items() if n < per_product[p]]
        assert len(truncated) <= 1

    def test_all_means_everything(self) -> None:
        assert len(sampling.sample(self.frame(), None, seed=42)) == N_ROWS
        assert sampling.parse_size("all") is None
        assert sampling.parse_size("10000") == 10000

    def test_non_positive_sizes_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            sampling.parse_size(0)

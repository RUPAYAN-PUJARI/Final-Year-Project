"""Removing an uploaded or scraped corpus.

Uploads and scrapes accumulate, and the picker fills up with them. Removing one
must undo exactly what registering it did — the stored file, the catalogue
entry, the parquet cache and its embedding caches — and nothing else. In
particular it must never touch the shipped catalogue, another upload, or the
runs already taken on it: a run is an audit record, and deleting the corpus it
was measured on does not un-measure it.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.datasets.adapters import user_upload


def csv(tmp_path, name: str = "corpus.csv", rows: int = 30):
    path = tmp_path / name
    path.write_text(
        "review_id,product_id,rating,body\n"
        + "\n".join(f"{name}-{i},p{i % 3},{1 + i % 5},Review body number {i} written for {name}."
                    for i in range(rows)),
        encoding="utf-8",
    )
    return path


def register(tmp_cfg, tmp_path, name: str = "corpus.csv", display: str = "Mine"):
    return user_upload.register(tmp_cfg, csv(tmp_path, name), display_name=display, provenance="own")


class TestUnregister:
    def test_everything_registration_wrote_is_removed(self, tmp_cfg, tmp_path) -> None:
        entry = register(tmp_cfg, tmp_path)
        cache = tmp_cfg.paths.cache / entry.id
        cache.mkdir(parents=True)
        (cache / "all.parquet").write_bytes(b"x")
        embeddings = tmp_cfg.paths.processed / "embeddings"
        embeddings.mkdir(parents=True)
        (embeddings / f"{entry.id}__all.npz").write_bytes(b"x")

        removed = user_upload.unregister(tmp_cfg, entry.id)

        assert not (tmp_cfg.paths.uploads / entry.id).exists()
        assert not cache.exists()
        assert not (embeddings / f"{entry.id}__all.npz").exists()
        assert entry.id not in {e.id for e in user_upload_entries(tmp_cfg)}
        assert removed["dataset_id"] == entry.id

    def test_other_uploads_are_untouched(self, tmp_cfg, tmp_path) -> None:
        keep = register(tmp_cfg, tmp_path, "keep.csv", "Keep me")
        drop = register(tmp_cfg, tmp_path, "drop.csv", "Drop me")
        embeddings = tmp_cfg.paths.processed / "embeddings"
        embeddings.mkdir(parents=True)
        (embeddings / f"{keep.id}__all.npz").write_bytes(b"x")

        user_upload.unregister(tmp_cfg, drop.id)

        assert (tmp_cfg.paths.uploads / keep.id / "data.csv").exists()
        assert (embeddings / f"{keep.id}__all.npz").exists()
        assert {e.id for e in user_upload_entries(tmp_cfg)} == {keep.id}

    def test_the_shipped_catalogue_cannot_be_removed(self, tmp_cfg) -> None:
        """Those entries are configuration with verified licences, not uploads."""
        with pytest.raises(user_upload.UploadError, match="not an upload"):
            user_upload.unregister(tmp_cfg, "amazon_fine_food")

    def test_an_unknown_id_is_an_error(self, tmp_cfg) -> None:
        with pytest.raises(KeyError):
            user_upload.unregister(tmp_cfg, "upload_nothing_0000000000")

    def test_runs_taken_on_it_are_kept(self, tmp_cfg, tmp_path) -> None:
        entry = register(tmp_cfg, tmp_path)
        run_dir = tmp_cfg.paths.runs / "run-kept"
        run_dir.mkdir(parents=True)
        (run_dir / "report.json").write_text("{}", encoding="utf-8")

        user_upload.unregister(tmp_cfg, entry.id)
        assert (run_dir / "report.json").exists()

    def test_a_path_outside_the_uploads_folder_is_refused(self, tmp_cfg) -> None:
        """An id is used to build paths; one that climbs out must go nowhere."""
        with pytest.raises((user_upload.UploadError, KeyError)):
            user_upload.unregister(tmp_cfg, "../runs")


def user_upload_entries(cfg):
    from src.datasets.registry import UPLOADS_CATALOGUE, read_catalogue

    path = cfg.paths.uploads / UPLOADS_CATALOGUE
    return read_catalogue(path) if path.exists() else []


class TestEndpoint:
    @pytest.fixture
    def client(self, tmp_cfg):
        from src.api import deps
        from src.api.main import app
        from src.runs.store import RunStore

        app.dependency_overrides[deps.get_settings] = lambda: tmp_cfg
        app.dependency_overrides[deps.get_store] = lambda: RunStore.for_config(tmp_cfg)
        with TestClient(app) as test_client:
            yield test_client
        app.dependency_overrides.clear()

    def test_deleting_an_upload_removes_it_from_the_picker(self, client, tmp_cfg, tmp_path) -> None:
        entry = register(tmp_cfg, tmp_path)
        assert client.delete(f"/api/v1/datasets/{entry.id}").status_code == 204
        ids = {d["id"] for d in client.get("/api/v1/datasets").json()["datasets"]}
        assert entry.id not in ids

    def test_the_shipped_catalogue_is_refused(self, client) -> None:
        response = client.delete("/api/v1/datasets/amazon_fine_food")
        assert response.status_code == 409
        assert "upload" in response.json()["detail"].lower()

    def test_an_unknown_id_is_a_404(self, client) -> None:
        assert client.delete("/api/v1/datasets/upload_nothing_0000000000").status_code == 404

    def test_cards_say_which_entries_can_be_removed(self, client, tmp_cfg, tmp_path) -> None:
        entry = register(tmp_cfg, tmp_path)
        cards = {d["id"]: d for d in client.get("/api/v1/datasets").json()["datasets"]}
        assert cards[entry.id]["removable"] is True
        shipped = [d for d in cards.values() if d["source"] != "upload"]
        assert shipped and not any(d["removable"] for d in shipped)

    def test_a_corpus_being_analysed_cannot_be_removed(self, client, tmp_cfg, tmp_path) -> None:
        """Removing the file under a running job would fail it half way."""
        from src.runs.store import RunStore

        entry = register(tmp_cfg, tmp_path)
        RunStore.for_config(tmp_cfg).create(dataset_id=entry.id, slice_id="all", sample_size=None, seed=42)

        response = client.delete(f"/api/v1/datasets/{entry.id}")
        assert response.status_code == 409
        assert "analys" in response.json()["detail"].lower()
        assert (tmp_cfg.paths.uploads / entry.id).exists(), "nothing may be removed when refused"

"""The instrument, built small (BUILD_SPEC §7.3, §7.4; SPEC_v3 §2.1, phase V2).

A miniature build over the checked-in fixture corpus: real reviews, injected
campaigns, both branches, fusion and calibration. It runs offline in seconds by
using the TF-IDF embedding fallback, no perplexity model, and a stand-in for
the Salminen corpus.

The V2 gate lives here too: a reduced-capability corpus is scored end to end,
and what could not be computed on it is reported rather than zero-filled.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import artifacts, instrument as instrument_module
from src.data import fake_reviews
from src.datasets.base import observed_fields
from src.features import embeddings as emb
from src.instrument import Instrument, InstrumentMissing
from tests.conftest import FIXTURE_CORPUS

REFERENCE_SAMPLE = 200


def fake_salminen(n: int = 240) -> pd.DataFrame:
    """Stands in for the Salminen corpus: separable human and machine registers."""
    rows = []
    for i in range(n):
        machine = i % 2
        text = (
            f"Overall this product exceeded expectations and I would highly recommend it to "
            f"anyone seeking a reliable solution number {i}."
            if machine
            else f"Got these for my dog {i} and she went mad for them, though the bag tore a bit."
        )
        rows.append(
            {
                "text": text,
                "machine": machine,
                "rating": 5.0 if i % 3 else 1.0,
                "category": "Pet_Supplies",
                "pool": "text_branch" if i % 2 == 0 else "injection",
                "heldout": i % 10 == 0,
            }
        )
    frame = pd.DataFrame(rows)
    # Both pools need both classes and both polarities.
    frame.loc[frame.index % 4 == 0, "machine"] = 1 - frame.loc[frame.index % 4 == 0, "machine"]
    frame.loc[frame.index % 5 == 0, "rating"] = 1.0
    return frame


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> Instrument:
    """One instrument, trained once for this module: the build is the slow part."""
    from _pytest.monkeypatch import MonkeyPatch

    from src.config import get_config
    from src.datasets.adapters import user_upload
    from src.models import baselines

    patch = MonkeyPatch()
    cfg = get_config().model_copy(deep=True)
    root = tmp_path_factory.mktemp("instrument")
    for name in ("raw", "cache", "uploads", "runs", "processed", "external", "models", "reports"):
        setattr(cfg.paths, name, root / name)
    cfg.paths.ensure()

    source = root / "reference.csv"
    source.write_text(FIXTURE_CORPUS.read_text(encoding="utf-8"), encoding="utf-8")
    entry = user_upload.register(
        cfg, source, display_name="Fixture reference", licence="CC0-1.0",
        licence_source="tests/fixtures/README.md", citation="Fixture corpus, 2026.",
    )
    cfg.instrument.reference_dataset = entry.id
    cfg.instrument.reference_slice = "all"
    cfg.instrument.reference_sample = REFERENCE_SAMPLE
    cfg.features.use_perplexity = False

    patch.setattr(emb, "default_backend", lambda cfg: emb.TFIDF_BACKEND)
    patch.setattr(instrument_module.fake_reviews, "load", lambda cfg: fake_salminen())
    # The off-the-shelf transformer needs weights and minutes; the mandatory
    # lexicon baselines still run.
    real_comparison = baselines.run_comparison
    patch.setattr(
        baselines, "run_comparison",
        lambda cfg, model, test, **kw: real_comparison(cfg, model, test, include_off_the_shelf=False, **kw),
    )
    yield instrument_module.build(cfg)
    patch.undo()


class TestBuild:
    def test_it_records_where_everything_came_from(self, built) -> None:
        meta = built.meta
        assert built.id.startswith("inst-")
        assert meta["reference"]["licence"] == "CC0-1.0"
        assert meta["reference"]["injected"] > 0
        assert meta["text_corpus"]["licence"] == fake_reviews.LICENCE
        assert meta["split"]["leakage"] == {"train∩calibration": 0, "train∩test": 0, "calibration∩test": 0}

    def test_the_corpus_it_trained_on_is_labelled_by_construction(self, built) -> None:
        corpus = pd.read_parquet(artifacts.reference_corpus(built.cfg))
        injected = corpus[corpus["is_synthetic"]]
        assert (injected["label_weak"] == 1).all()
        assert (injected["source"] == "injection").all()
        assert (corpus.loc[~corpus["is_synthetic"], "label_weak"] == 0).all()
        from src.data.injection import KINDS

        assert set(injected["campaign"].dropna()) <= set(KINDS)

    def test_training_rows_carry_out_of_fold_sentiment(self, built) -> None:
        """The mismatch feature must mean the same thing in training as in an audit.

        Genuine training reviews are the sentiment model's own training data, so
        they are scored out of fold; every other row is scored by the final model,
        which never saw it.
        """
        from src.data.splits import get_split
        from src.models import sentiment

        corpus = pd.read_parquet(artifacts.reference_corpus(built.cfg))
        organic = corpus[~corpus["is_synthetic"]]
        train = get_split(organic, "train").reset_index(drop=True)
        expected = sentiment.out_of_fold_scores(built.cfg, train)
        np.testing.assert_allclose(train["s"].to_numpy(), expected["s"].to_numpy())

        rest = corpus[~corpus["review_id"].isin(train["review_id"])].reset_index(drop=True)
        final = sentiment.score(built.sentiment_model(), rest)
        np.testing.assert_allclose(rest["s"].to_numpy(), final["s"].to_numpy())

        features = pd.read_parquet(artifacts.reference_features(built.cfg))
        if "ling_rating_text_mismatch" in features.columns:
            m = features.loc[corpus["review_id"], "ling_rating_text_mismatch"].to_numpy()
            np.testing.assert_allclose(m, np.abs((corpus["rating"].to_numpy() - 3.0) / 2.0 - corpus["s"].to_numpy()))

        assert built.meta["sentiment"]["cross_fitted"]["rows"] == len(train)

    def test_skipped_features_are_recorded_with_reasons(self, built) -> None:
        skipped = built.meta["plan"]["skipped"]
        # The fixture is Fine Food: day-resolution dates, no verified flag.
        assert "tmp_hour" in skipped and "day" in skipped["tmp_hour"]
        assert "beh_verified_purchase" in skipped
        assert "ling_perplexity" in skipped and "perplexity" in skipped["ling_perplexity"]

    def test_reports_are_written(self, built) -> None:
        for name in ("instrument_card.md", "credibility_report.md", "feature_report.md", "split_report.md"):
            assert (built.cfg.paths.tables / name).exists(), name
        card = (built.cfg.paths.tables / "instrument_card.md").read_text(encoding="utf-8")
        assert built.id in card
        assert "presumed" in card.lower(), "the weak-label caveat must travel with the metrics"

    def test_it_loads_back_from_disk(self, built) -> None:
        again = Instrument.load(built.cfg)
        assert again.id == built.id
        assert again.reference_fields == built.reference_fields

    def test_a_missing_instrument_says_what_to_run(self, tmp_cfg) -> None:
        """tmp_cfg points at an empty tree, which is what a fresh checkout looks like."""
        with pytest.raises(InstrumentMissing, match="instrument build"):
            Instrument.load(tmp_cfg)


class TestScoring:
    def frame(self, corpus: pd.DataFrame, reviewerless: bool = False) -> pd.DataFrame:
        frame = corpus.head(60).copy()
        if reviewerless:
            frame["reviewer_id"] = pd.Series(pd.NA, index=frame.index, dtype="string")
            frame["timestamp"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        return frame.reset_index(drop=True)

    def test_scoring_produces_weights_and_the_planned_features(self, built, corpus) -> None:
        frame = self.frame(corpus)
        plan = built.plan(observed_fields(frame))
        scored, features, report = built.score(frame, plan)
        assert len(scored) == len(frame)
        assert scored["w"].between(0, 1).all()
        assert scored["s"].between(-1, 1).all()
        assert list(features.columns) == list(plan.active)
        assert np.isfinite(features.to_numpy()).all()
        assert report["skipped"] == plan.skipped

    def test_a_reduced_capability_corpus_runs_and_says_what_it_skipped(self, built, corpus) -> None:
        """The V2 gate: no reviewer ids, no dates, and nothing silently zeroed."""
        frame = self.frame(corpus, reviewerless=True)
        plan = built.plan(observed_fields(frame))

        assert plan.families["behavioural"].status in ("partial", "unavailable")
        assert plan.families["relational"].status == "partial", "text similarity survives; the graph does not"
        assert plan.tier.level == "low"
        assert "reviewer id" in plan.skipped["rel_coreview_group_size"]

        scored, features, _ = built.score(frame, plan)
        assert list(features.columns) == list(plan.active)
        assert not any(c.startswith("beh_reviewer") for c in features.columns)
        assert scored["w"].between(0, 1).all()

    def test_the_plan_cannot_exceed_what_the_reference_corpus_had(self, built) -> None:
        richer = set(built.reference_fields) | {"verified_flag", "time_of_day"}
        plan = built.plan(richer)
        assert "beh_verified_purchase" in plan.skipped
        assert "reference corpus" in plan.skipped["beh_verified_purchase"]

    def test_a_plan_trains_once_and_is_then_cached(self, built, corpus) -> None:
        plan = built.plan(observed_fields(self.frame(corpus, reviewerless=True)))
        built.bundle(plan)
        fusion = built.root / "plans" / plan.id / "fusion.joblib"
        assert fusion.exists(), "a plan the reference corpus supports must be trainable on demand"
        stamp = fusion.stat().st_mtime_ns
        built._bundles.clear()  # force a reload rather than an in-memory hit
        built.bundle(plan)
        assert fusion.stat().st_mtime_ns == stamp, "a cached plan must not retrain"

    def test_scoring_is_deterministic(self, built, corpus) -> None:
        frame = self.frame(corpus)
        plan = built.plan(observed_fields(frame))
        first, _, _ = built.score(frame, plan)
        second, _, _ = built.score(frame, plan)
        pd.testing.assert_series_equal(first["w"], second["w"])

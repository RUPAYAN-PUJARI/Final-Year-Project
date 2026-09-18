"""CSV upload and background scoring.

Full analysis of a corpus is not a request-time operation (BUILD_SPEC §7.7), so
the upload returns a job id immediately and the work happens in the background.

The uploaded reviews are scored with the **already trained** models — no
refitting on user data — and appended to the scored corpus. The report cache is
invalidated afterwards, since new reviews change every affected product's Δ.
"""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status

from src import artifacts
from src.api import db
from src.api.deps import get_store
from src.api.schemas import IngestJob
from src.api.store import AnalysisStore
from src.logging_conf import get_logger

log = get_logger(__name__)

router = APIRouter(tags=["ingest"])

MAX_UPLOAD_ROWS = 50_000


@router.post("/ingest", response_model=IngestJob, status_code=status.HTTP_202_ACCEPTED)
async def ingest_csv(
    background: BackgroundTasks,
    file: UploadFile = File(..., description="CSV of reviews. See docs for required columns."),
    store: AnalysisStore = Depends(get_store),
) -> dict:
    if not (file.filename or "").lower().endswith((".csv", ".tsv")):
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Upload a .csv or .tsv file of reviews."
        )

    job_id = uuid.uuid4().hex[:16]
    upload_dir = store.cfg.paths.raw / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / f"{job_id}_{Path(file.filename).name}"

    with target.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)
    await file.close()

    db.create_job(store.engine, job_id, file.filename)
    background.add_task(_process_upload, store, job_id, target)
    log.info("ingest job %s queued for %s", job_id, file.filename)

    return db.get_job(store.engine, job_id)


@router.get("/ingest/{job_id}", response_model=IngestJob)
def ingest_status(job_id: str, store: AnalysisStore = Depends(get_store)) -> dict:
    job = db.get_job(store.engine, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown job {job_id!r}")
    return job


def _process_upload(store: AnalysisStore, job_id: str, path: Path) -> None:
    """Load, normalise, score and append. Runs off the request thread."""
    from src.data.loaders.generic_csv import GenericCSVLoader
    from src.data.normalise import normalise
    from src.features import embeddings as emb
    from src.features import perplexity as pp
    from src.features.assemble import load_fitted_extractors, transform_with_fitted
    from src.models.credibility_text import texts_from
    from src.models.fusion import CredibilityBundle
    from src.models.sentiment import load_model, polarity_from_proba
    from src.config import get_feature_families

    cfg = store.cfg
    try:
        db.update_job(store.engine, job_id, status="running", message="Reading upload.")
        loader = GenericCSVLoader(source="user_upload")
        raw = loader.load(path, limit=MAX_UPLOAD_ROWS)
        rows_in = len(raw)

        clean, _ = normalise(raw, min_body_tokens=cfg.data.min_body_tokens)
        if clean.empty:
            raise ValueError("no rows survived normalisation")

        db.update_job(
            store.engine, job_id, rows_in=rows_in, message=f"Scoring {len(clean)} reviews."
        )

        families = get_feature_families()
        slug = families.slug()
        bundle = CredibilityBundle.load(cfg, slug)
        sentiment_model = load_model(cfg)

        # Existing reviews of the same products give the new ones their context:
        # arrival baselines, product degree and near-duplicate neighbours all
        # need the incumbent corpus to mean anything.
        existing = store.scored
        context = (
            existing[existing["product_id"].isin(clean["product_id"].unique())]
            if existing is not None
            else pd.DataFrame(columns=clean.columns)
        )
        combined = pd.concat(
            [context[clean.columns.intersection(context.columns)], clean], ignore_index=True
        ).drop_duplicates(subset=["review_id"], keep="last")
        combined = combined.assign(split="test").reset_index(drop=True)

        matrix, ids = emb.compute(cfg, combined, use_cache=False)
        if cfg.features.use_perplexity and pp.available():
            pp.build_cache(cfg, combined)

        texts = (
            combined["title"].astype("string").fillna("")
            + ". "
            + combined["body"].astype("string").fillna("")
        ).str.strip(". ").tolist()
        s = polarity_from_proba(sentiment_model.predict_proba(texts))

        extractors = load_fitted_extractors(
            cfg,
            families,
            embeddings=matrix,
            embedding_ids=ids,
            perplexity_cache=pp.load_cache(cfg) if cfg.features.use_perplexity else None,
            sentiment=pd.DataFrame({"review_id": combined["review_id"].to_numpy(), "s": s}),
        )
        features = transform_with_fitted(extractors, combined)
        scores = bundle.branch_scores(features, texts_from(combined))

        scored_new = combined.assign(
            s=s,
            p_tabular=scores["p_tabular"],
            p_text=scores["p_text"],
            p_manipulated=scores["p_manipulated"],
            w=scores["w"],
        )
        scored_new = scored_new[scored_new["review_id"].isin(clean["review_id"])]

        _append_to_corpus(cfg, slug, scored_new, store)

        db.update_job(
            store.engine,
            job_id,
            status="completed",
            rows_accepted=len(scored_new),
            message=(
                f"Scored and merged {len(scored_new)} of {rows_in} uploaded rows. "
                "Product reports have been recomputed."
            ),
        )
        log.info("ingest job %s completed: %d rows", job_id, len(scored_new))

    except Exception as exc:
        log.exception("ingest job %s failed", job_id)
        db.update_job(store.engine, job_id, status="failed", message=f"{type(exc).__name__}: {exc}")


def _append_to_corpus(cfg, slug: str, scored_new: pd.DataFrame, store: AnalysisStore) -> None:
    from src.pipeline import SCORED_COLUMNS

    path = artifacts.scored(cfg, slug)
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=SCORED_COLUMNS)

    for column in SCORED_COLUMNS:
        if column not in scored_new.columns:
            scored_new[column] = pd.NA

    merged = pd.concat([existing, scored_new[SCORED_COLUMNS]], ignore_index=True)
    merged = merged.drop_duplicates(subset=["review_id"], keep="last")
    merged.to_parquet(path, index=False)

    store.reload()

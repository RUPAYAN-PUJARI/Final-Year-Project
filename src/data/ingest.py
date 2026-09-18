"""Ingestion orchestration (BUILD_SPEC §7.1).

Load -> normalise -> validate -> persist to partitioned parquet -> report.

The interim store is ``data/interim/reviews.parquet``, a pyarrow dataset
partitioned by ``product_category`` so that a single-category experiment reads
one directory instead of scanning the corpus.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import Config
from src.data import schema
from src.data.normalise import NormalisationReport, normalise
from src.logging_conf import get_logger, timed

log = get_logger(__name__)

UNKNOWN_CATEGORY = "unknown"
INTERIM_NAME = "reviews.parquet"


def interim_path(cfg: Config) -> Path:
    return cfg.paths.interim / INTERIM_NAME


def ingest(
    cfg: Config,
    *,
    source: str | None = None,
    path: str | Path | None = None,
    limit: int | None = None,
    write: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Run the full ingestion pipeline and return the corpus plus a report."""
    source = source or cfg.data.default_source
    cfg.paths.ensure()

    provenance: list[str] = []
    with timed(log, f"ingest[{source}]"):
        if source == "synthetic":
            from src.data.synthetic import build_corpus, label_provenance

            raw, stats = build_corpus(cfg)
            provenance.append(label_provenance())
            extra_stats = stats.as_dict()
        else:
            from src.data.loaders import get_loader
            from src.data.loaders.yelp import weak_label_caption

            loader = get_loader(source)
            src_path = Path(path) if path else cfg.paths.raw / source
            raw = loader.load(src_path, limit=limit or cfg.data.max_reviews)
            extra_stats = {}
            if source == "yelp":
                provenance.append(weak_label_caption())

        rows_in = len(raw)
        clean, norm_report = normalise(raw, min_body_tokens=cfg.data.min_body_tokens)
        clean = schema.coerce(clean)
        schema.validate(clean, name=f"{source} corpus after normalisation")

        if limit is not None and len(clean) > limit:
            clean = clean.head(limit)
        if len(clean) > cfg.data.max_reviews:
            log.info("truncating corpus to data.max_reviews=%d", cfg.data.max_reviews)
            clean = clean.head(cfg.data.max_reviews)

    report = build_report(clean, norm_report, source=source, rows_in=rows_in, provenance=provenance, extra=extra_stats)

    if write:
        write_interim(cfg, clean)
        write_report(cfg, report)

    return clean, report


def write_interim(cfg: Config, df: pd.DataFrame) -> Path:
    """Persist to parquet partitioned by product_category."""
    out = interim_path(cfg)
    if out.exists():
        _rmtree(out)

    to_write = df.copy()
    # A partition key cannot be null. Nulls are counted in the ingestion report
    # before this fill, so the imputation is visible rather than silent.
    to_write["product_category"] = (
        to_write["product_category"].astype("string").fillna(UNKNOWN_CATEGORY).astype(str)
    )
    to_write.to_parquet(out, partition_cols=["product_category"], index=False, engine="pyarrow")
    log.info("wrote %d rows to %s (partitioned by product_category)", len(to_write), out)
    return out


def read_interim(cfg: Config, categories: list[str] | None = None) -> pd.DataFrame:
    """Read the interim corpus back, restoring contract dtypes."""
    out = interim_path(cfg)
    if not out.exists():
        raise FileNotFoundError(
            f"No interim corpus at {out}. Run `python -m src.cli ingest` first."
        )
    filters = [("product_category", "in", categories)] if categories else None
    df = pd.read_parquet(out, engine="pyarrow", filters=filters)
    df["product_category"] = df["product_category"].astype("string").replace({UNKNOWN_CATEGORY: pd.NA})
    return schema.coerce(df)


def _rmtree(path: Path) -> None:
    import shutil

    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def build_report(
    df: pd.DataFrame,
    norm: NormalisationReport,
    *,
    source: str,
    rows_in: int,
    provenance: list[str],
    extra: dict | None = None,
) -> dict:
    """Assemble the ingestion report payload."""
    nulls = schema.null_report(df)
    ts = df["timestamp"]
    labelled = df["label_weak"].notna()

    return {
        "source": source,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows_in": rows_in,
        "rows_out": len(df),
        "retention_rate": round(len(df) / rows_in, 4) if rows_in else 0.0,
        "drop_reasons": norm.drop_reasons,
        "notes": norm.notes,
        "provenance": provenance,
        "date_range": {
            "min": ts.min().isoformat() if len(df) else None,
            "max": ts.max().isoformat() if len(df) else None,
        },
        "cardinality": {
            "products": int(df["product_id"].nunique()),
            "reviewers": int(df["reviewer_id"].nunique()),
            "categories": int(df["product_category"].nunique(dropna=True)),
        },
        "labels": {
            "labelled_rows": int(labelled.sum()),
            "label_rate": round(float(labelled.mean()), 4) if len(df) else 0.0,
            "positive_rate_among_labelled": (
                round(float((df.loc[labelled, "label_weak"] == 1).mean()), 4) if labelled.any() else None
            ),
        },
        "rating_distribution": {
            str(int(k)): int(v) for k, v in df["rating"].value_counts().sort_index().items()
        },
        "null_rates": nulls.to_dict(orient="records"),
        "corpus_stats": extra or {},
    }


def render_report_markdown(report: dict) -> str:
    """Render the ingestion report as the markdown the thesis includes."""
    lines: list[str] = [
        "# Ingestion report",
        "",
        f"- **Source:** `{report['source']}`",
        f"- **Generated:** {report['generated_at']}",
        f"- **Rows in → out:** {report['rows_in']:,} → {report['rows_out']:,} "
        f"({report['retention_rate']:.2%} retained)",
        f"- **Date range:** {report['date_range']['min']} → {report['date_range']['max']}",
        f"- **Distinct products / reviewers / categories:** "
        f"{report['cardinality']['products']:,} / {report['cardinality']['reviewers']:,} / "
        f"{report['cardinality']['categories']}",
        "",
        "## Rows dropped, by reason",
        "",
        "| Reason | Rows |",
        "| --- | ---: |",
    ]
    for reason, n in report["drop_reasons"].items():
        lines.append(f"| {reason} | {n:,} |")

    lines += ["", "## Null rate by column", "", "| Column | dtype | Nulls | Null rate |", "| --- | --- | ---: | ---: |"]
    for row in report["null_rates"]:
        lines.append(
            f"| `{row['column']}` | {row['dtype']} | {row['null_count']:,} | {row['null_rate']:.2%} |"
        )

    lines += ["", "## Rating distribution", "", "| Rating | Count |", "| ---: | ---: |"]
    for k, v in report["rating_distribution"].items():
        lines.append(f"| {k} | {v:,} |")

    labels = report["labels"]
    lines += [
        "",
        "## Labels",
        "",
        f"- Rows carrying a label: {labels['labelled_rows']:,} ({labels['label_rate']:.2%})",
    ]
    if labels["positive_rate_among_labelled"] is not None:
        lines.append(f"- Positive (manipulated) rate among labelled rows: {labels['positive_rate_among_labelled']:.2%}")

    if report["corpus_stats"]:
        lines += ["", "## Corpus composition", "", "| Statistic | Value |", "| --- | ---: |"]
        for k, v in report["corpus_stats"].items():
            lines.append(f"| {k} | {v} |")

    if report["provenance"] or report["notes"]:
        lines += ["", "## Label provenance and notes", ""]
        for p in report["provenance"]:
            lines.append(f"> {p}")
            lines.append("")
        for n in report["notes"]:
            lines.append(f"- {n}")

    lines += [
        "",
        "---",
        "",
        "*`product_category` nulls are replaced with the literal `unknown` in the partitioned "
        "store because a parquet partition key cannot be null. The pre-fill null rate is the "
        "one reported above.*",
        "",
    ]
    return "\n".join(lines)


def write_report(cfg: Config, report: dict) -> Path:
    cfg.paths.ensure()
    md_path = cfg.paths.tables / "ingestion_report.md"
    md_path.write_text(render_report_markdown(report), encoding="utf-8")
    json_path = cfg.paths.tables / "ingestion_report.json"
    json_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info("ingestion report -> %s", md_path)
    return md_path

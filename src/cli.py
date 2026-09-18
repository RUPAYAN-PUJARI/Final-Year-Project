"""TrustLens command line.

Every stage of the build order (BUILD_SPEC §10) has a command here, and
``pipeline`` runs them in order. Heavy imports live inside the command bodies so
that ``--help`` stays instant and a missing optional wheel only affects the
stage that needs it.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer

from src.config import get_config, get_feature_families
from src.logging_conf import get_logger, setup_logging


def _use_utf8_console() -> None:
    """Windows consoles default to cp1252, which cannot encode Δ or box rules.

    Without this the analyze command dies on its own output. Reconfiguring is
    preferable to stripping the characters: the symbols are the notation the
    whole project is written in.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):  # pragma: no cover - redirected streams
            pass


_use_utf8_console()

app = typer.Typer(
    name="trustlens",
    help="Trust-weighted sentiment analysis of e-commerce product reviews.",
    no_args_is_help=True,
    add_completion=False,
)

log = get_logger("trustlens.cli")


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug-level logging.")) -> None:
    setup_logging("DEBUG" if verbose else "INFO")


# ---------------------------------------------------------------------------
# Phase 0 — environment
# ---------------------------------------------------------------------------


@app.command()
def doctor() -> None:
    """Report configuration and which optional dependencies are available."""
    from src import compat

    cfg = get_config()
    fams = get_feature_families()

    typer.echo("TrustLens environment\n")
    typer.echo(f"  seed             {cfg.seed}")
    typer.echo(f"  corpus source    {cfg.data.default_source}")
    typer.echo(f"  categories       {', '.join(cfg.data.categories)}")
    typer.echo(f"  splits           {cfg.splits.train}/{cfg.splits.calibration}/{cfg.splits.test} "
               f"({cfg.splits.strategy})")
    typer.echo(f"  feature families {fams.slug()}")
    typer.echo(f"  sentiment        {cfg.models.sentiment_backend}")
    typer.echo(f"  data root        {cfg.paths.raw.parent}")
    typer.echo("\nOptional dependencies\n")
    typer.echo(compat.summary())
    typer.echo("")


# ---------------------------------------------------------------------------
# Phase 1-2 — ingestion and splitting
# ---------------------------------------------------------------------------


@app.command()
def ingest(
    source: Optional[str] = typer.Option(None, help="synthetic | amazon | yelp | csv"),
    path: Optional[Path] = typer.Option(None, help="Input file or directory for file-backed loaders."),
    limit: Optional[int] = typer.Option(None, help="Cap the number of rows loaded."),
) -> None:
    """Load, normalise, validate and persist the corpus; write the ingestion report."""
    from src.data.ingest import ingest as run_ingest

    cfg = get_config()
    df, report = run_ingest(cfg, source=source, path=path, limit=limit)
    typer.echo(
        f"ingested {report['rows_out']:,} reviews "
        f"({report['cardinality']['products']:,} products, "
        f"{report['cardinality']['reviewers']:,} reviewers)"
    )
    typer.echo(f"report -> {cfg.paths.tables / 'ingestion_report.md'}")


@app.command("split")
def split_cmd() -> None:
    """Attach the reviewer-disjoint three-way split and verify no leakage."""
    from src import artifacts
    from src.data.ingest import read_interim
    from src.data.splits import check_leakage, render_split_report, split_frame

    cfg = get_config()
    df = read_interim(cfg)
    df = split_frame(df, cfg)
    out = artifacts.corpus(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)

    artifacts.table(cfg, "split_report.md").write_text(render_split_report(df), encoding="utf-8")
    check = check_leakage(df)
    counts = df["split"].value_counts()
    typer.echo(f"train={counts.get('train', 0):,} calibration={counts.get('calibration', 0):,} "
               f"test={counts.get('test', 0):,}")
    typer.secho(check.describe(), fg=typer.colors.GREEN if check.ok else typer.colors.RED)
    if not check.ok:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Phase 3 — sentiment
# ---------------------------------------------------------------------------


@app.command("train-sentiment")
def train_sentiment(
    backend: Optional[str] = typer.Option(None, help="linear | transformer (default: config)"),
) -> None:
    """Fit the sentiment classifier on the training split."""
    from src.models.sentiment import train

    cfg = get_config()
    metrics = train(cfg, backend=backend)
    typer.echo(f"sentiment macro-F1 (test): {metrics['macro_f1']:.4f}  accuracy: {metrics['accuracy']:.4f}")


@app.command("eval-sentiment")
def eval_sentiment() -> None:
    """Compare the fine-tuned model against VADER and TextBlob on the test split."""
    from src.models.baselines import run_comparison

    cfg = get_config()
    table = run_comparison(cfg)
    typer.echo(table.to_string(index=False))
    typer.echo(f"\ntable -> {cfg.paths.tables / 'sentiment_comparison.md'}")


@app.command("score-sentiment")
def score_sentiment() -> None:
    """Apply the sentiment model to the whole corpus and cache s in [-1, 1]."""
    from src.models.sentiment import score_corpus

    cfg = get_config()
    n = score_corpus(cfg)
    typer.echo(f"scored {n:,} reviews")


# ---------------------------------------------------------------------------
# Phase 4-5 — features
# ---------------------------------------------------------------------------


@app.command("build-features")
def build_features(
    no_perplexity: bool = typer.Option(False, "--no-perplexity", help="Skip distilgpt2 scoring."),
) -> None:
    """Build the feature matrix for every split, honouring config/features.yaml."""
    from src.features.assemble import build_all

    cfg = get_config()
    if no_perplexity:
        cfg.features.use_perplexity = False
    summary = build_all(cfg, get_feature_families())
    for split, info in summary.items():
        typer.echo(f"  {split:<12} {info['rows']:>8,} rows x {info['features']:>3} features  "
                   f"({info['seconds']:.1f}s)")
    typer.echo(f"\nbudget -> {cfg.paths.tables / 'feature_time_budget.md'}")


# ---------------------------------------------------------------------------
# Phase 6 — credibility
# ---------------------------------------------------------------------------


@app.command("train-credibility")
def train_credibility() -> None:
    """Train both credibility branches, fuse them and calibrate on the calibration split."""
    from src.models.fusion import train_credibility as run

    cfg = get_config()
    metrics = run(cfg, get_feature_families())
    typer.echo(
        f"ROC-AUC {metrics['roc_auc']:.4f}   PR-AUC {metrics['pr_auc']:.4f}   "
        f"F1 {metrics['f1']:.4f}   ECE {metrics['ece']:.4f}"
    )
    typer.echo(f"reliability diagram -> {cfg.paths.figures / 'calibration.png'}")


@app.command("score")
def score() -> None:
    """Produce the per-review sentiment and credibility weights the API serves."""
    from src.pipeline import score_corpus_end_to_end

    cfg = get_config()
    path = score_corpus_end_to_end(cfg, get_feature_families())
    typer.echo(f"scored corpus -> {path}")


# ---------------------------------------------------------------------------
# Phase 7 — aggregation
# ---------------------------------------------------------------------------


@app.command()
def analyze(
    product_id: str = typer.Option(..., "--product-id", help="Product to analyse."),
    bootstrap: Optional[int] = typer.Option(None, help="Bootstrap resamples (default: config)."),
) -> None:
    """Print S_naive, S_trust, Delta and E with a bootstrap confidence interval."""
    from src.pipeline import analyse_product

    cfg = get_config()
    result = analyse_product(cfg, product_id, bootstrap=bootstrap)

    def num(value: float | None, signed: bool = True) -> str:
        """A distrusted-to-zero product has no S_trust; print a dash, not a crash."""
        if value is None:
            return "     —"
        return f"{value:+.4f}" if signed else f"{value:.4f}"

    typer.echo(f"\nProduct {result['product_id']}   n = {result['review_count']:,} reviews")
    typer.echo("─" * 58)
    s = result["sentiment"]
    ci = s.get("ci_95") or [None, None]
    typer.echo(f"  S_naive                {num(s['naive'])}")
    typer.echo(f"  S_trust                {num(s['trust_weighted'])}")
    typer.echo(f"  Δ  manipulation index  {num(s['manipulation_index'])}   "
               f"95% CI [{num(ci[0])}, {num(ci[1])}]")
    typer.echo(f"  E  exposure            {num(s['manipulation_exposure'], signed=False)}")
    typer.echo(f"  confidence             {s['confidence']}")
    if s.get("note"):
        typer.secho(f"  note: {s['note']}", fg=typer.colors.YELLOW)
    typer.echo("")


# ---------------------------------------------------------------------------
# Phase 8-9 — experiments
# ---------------------------------------------------------------------------


@app.command()
def contamination(
    products: int = typer.Option(12, help="Number of host products to contaminate."),
) -> None:
    """Run the controlled contamination experiment (§8.1)."""
    from src.experiments.contamination import run

    cfg = get_config()
    result = run(cfg, n_products=products)
    typer.echo(result["summary"].to_string(index=False))
    typer.secho(
        f"\n{result['verdict']}",
        fg=typer.colors.GREEN if result["metrics"]["passed"] else typer.colors.RED,
    )
    typer.echo(f"\ntable  -> {cfg.paths.tables / 'contamination_results.md'}")
    typer.echo(f"figure -> {cfg.paths.figures / 'contamination_curve.png'}")


@app.command()
def ablation() -> None:
    """Run the ablation study (§8.2): retrain with each family removed in turn."""
    from src.experiments.ablation import run

    cfg = get_config()
    table = run(cfg)
    typer.echo(table.to_string(index=False))
    typer.echo(f"\ntable -> {cfg.paths.tables / 'ablation_results.md'}")


@app.command("calibration-report")
def calibration_report() -> None:
    """Recompute ECE and redraw the reliability diagram (§7.3.5)."""
    from src.experiments.calibration_report import run

    cfg = get_config()
    metrics = run(cfg, get_feature_families())
    typer.echo(f"ECE (10 bins): {metrics['ece']:.4f}   Brier: {metrics['brier']:.4f}")


# ---------------------------------------------------------------------------
# Phase 10 — explanation
# ---------------------------------------------------------------------------


@app.command()
def explain(review_id: str = typer.Option(..., "--review-id")) -> None:
    """Show the SHAP breakdown and plain-English reasons for one review."""
    from src.explain.shap_service import explain_review

    cfg = get_config()
    result = explain_review(cfg, review_id)
    typer.echo(f"\nReview {review_id}   credibility w = {result['weight']:.3f}")
    typer.echo("─" * 58)
    for reason in result["reasons"]:
        typer.echo(f"  • {reason}")
    typer.echo("\n  Top contributions")
    for c in result["contributions"][:6]:
        bar = "▇" * min(int(abs(c["shap_value"]) * 40) + 1, 24)
        sign = "+" if c["shap_value"] > 0 else "−"
        typer.echo(f"    {c['feature']:<30} {sign}{abs(c['shap_value']):.4f}  {bar}")
    typer.echo("")


# ---------------------------------------------------------------------------
# Phase 11 — API
# ---------------------------------------------------------------------------


@app.command()
def serve(
    host: Optional[str] = typer.Option(None),
    port: Optional[int] = typer.Option(None),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Run the FastAPI server."""
    import uvicorn

    cfg = get_config()
    uvicorn.run(
        "src.api.main:app",
        host=host or cfg.api.host,
        port=port or cfg.api.port,
        reload=reload,
        log_level="info",
    )


# ---------------------------------------------------------------------------
# Whole pipeline
# ---------------------------------------------------------------------------


@app.command()
def pipeline(
    source: Optional[str] = typer.Option(None, help="Corpus source (default: config)."),
    limit: Optional[int] = typer.Option(None, help="Cap corpus size — useful for a smoke run."),
    no_perplexity: bool = typer.Option(False, "--no-perplexity"),
    skip_experiments: bool = typer.Option(False, "--skip-experiments"),
) -> None:
    """Run every phase in order: ingest → split → sentiment → features → credibility → score."""
    from src.pipeline import run_pipeline

    cfg = get_config()
    if no_perplexity:
        cfg.features.use_perplexity = False
    run_pipeline(cfg, source=source, limit=limit, skip_experiments=skip_experiments)
    typer.secho("\npipeline complete", fg=typer.colors.GREEN)


@app.command()
def results() -> None:
    """Regenerate reports/RESULTS.md and the README results block from the artefacts."""
    from src.experiments.report_summary import run

    cfg = get_config()
    path = run(cfg)
    typer.echo(f"results -> {path}")
    typer.echo("README results block updated")


@app.command("annotation-sample")
def annotation_sample(
    n: int = typer.Option(400, help="Sample size (§8.3 asks for 300-500)."),
) -> None:
    """Draw the stratified manual-annotation sample and write the guideline."""
    from src.experiments.annotation import build_sample

    cfg = get_config()
    path = build_sample(cfg, n=n)
    typer.echo(f"annotation sheet -> {path}")


if __name__ == "__main__":
    app()

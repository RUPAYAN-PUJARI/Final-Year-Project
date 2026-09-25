"""TrustLens command line.

    python -m src.cli datasets list            the catalogue, and what each corpus supports
    python -m src.cli datasets check ID        load a slice and verify its capability declaration
    python -m src.cli instrument build         train every model (once)
    python -m src.cli audit ID --sample 10000  run an analysis, same as the Analyse button
    python -m src.cli compare RUN RUN          Δ side by side, with comparability enforced
    python -m src.cli reproduce                rebuild the instrument and every experiment
    python -m src.cli serve                    the API behind the dashboard

Heavy imports live inside the commands so ``--help`` stays instant and a
missing optional wheel only affects the command that needs it.
"""

from __future__ import annotations

import sys
from typing import Optional

import typer

from src.config import get_config
from src.logging_conf import get_logger, setup_logging


def _use_utf8_console() -> None:
    """Windows consoles default to cp1252, which cannot encode Δ or box rules."""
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
    help="Audit public e-commerce review corpora for manipulation.",
    no_args_is_help=True,
    add_completion=False,
)
datasets_app = typer.Typer(help="The dataset catalogue.", no_args_is_help=True)
instrument_app = typer.Typer(help="The models every audit is scored by.", no_args_is_help=True)
runs_app = typer.Typer(help="Stored analysis runs.", no_args_is_help=True)
app.add_typer(datasets_app, name="datasets")
app.add_typer(instrument_app, name="instrument")
app.add_typer(runs_app, name="runs")

log = get_logger("trustlens.cli")


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug-level logging.")) -> None:
    setup_logging("DEBUG" if verbose else "INFO")


def _num(value: float | None, signed: bool = True) -> str:
    if value is None:
        return "     —"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


@app.command()
def doctor() -> None:
    """Report config, optional dependencies, the instrument and the catalogue."""
    from src import compat
    from src.config import get_feature_families
    from src.datasets.registry import registry_for
    from src.instrument import Instrument, InstrumentMissing

    cfg = get_config()
    typer.echo("TrustLens environment\n")
    typer.echo(f"  seed             {cfg.seed}")
    typer.echo(f"  feature families {', '.join(get_feature_families().enabled())}")
    typer.echo(f"  sentiment        {cfg.models.sentiment_backend}")
    typer.echo(f"  perplexity       {'on' if cfg.features.use_perplexity else 'off'}")
    try:
        inst = Instrument.load(cfg)
        typer.echo(f"  instrument       {inst.id} (reference {inst.meta['reference']['dataset_id']})")
    except InstrumentMissing:
        typer.echo("  instrument       not built: run `python -m src.cli instrument build`")
    registry = registry_for(cfg)
    typer.echo(f"  catalogue        {len(registry.picker())} in the picker, {len(registry.withheld())} withheld")
    typer.echo("\nOptional dependencies\n")
    typer.echo(compat.summary())
    typer.echo("")


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


@datasets_app.command("list")
def datasets_list() -> None:
    """Every catalogue entry, its licence, and the evidence it can support."""
    from src.datasets.registry import registry_for
    from src.features.assemble import runtime_tokens
    from src.features.plan import plan_features

    cfg = get_config()
    registry = registry_for(cfg)
    for entry in registry.entries():
        plan = plan_features(entry.capabilities.fields(), runtime=runtime_tokens(cfg))
        families = "  ".join(f"{name[:3]}:{fam.status}" for name, fam in plan.families.items())
        state = f"WITHHELD: {entry.blocked_reason}" if entry.blocked_reason else f"tier {plan.tier.level}"
        typer.echo(f"{entry.id:<28} {entry.licence:<22} {state}")
        typer.echo(f"{'':<28} {families}")


@datasets_app.command("check")
def datasets_check(
    dataset_id: str,
    slice_id: str = typer.Option("all", "--slice"),
    rows: Optional[int] = typer.Option(None, help="Read at most this many rows (default: the whole slice)."),
) -> None:
    """Load a slice, validate it, and compare declared with observed capabilities."""
    from src.datasets import cache
    from src.datasets.registry import registry_for

    cfg = get_config()
    adapter = registry_for(cfg).adapter(dataset_id, allow_blocked=True)
    result = cache.verify(cfg, adapter, slice_id, rows=rows)
    typer.echo(f"\n{dataset_id}/{slice_id}: {result['rows_read']:,} read, {result['rows_kept']:,} kept, "
               f"{result['products']:,} products, {result['reviewers']:,} reviewers")
    for reason, n in result["drop_reasons"].items():
        typer.echo(f"  dropped {n:>9,}  {reason}")
    if result["passed"]:
        typer.secho("  capabilities: declaration matches the data", fg=typer.colors.GREEN)
    else:
        for problem in result["capability_mismatches"]:
            typer.secho(f"  MISMATCH {problem}", fg=typer.colors.RED)
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
# Instrument
# ---------------------------------------------------------------------------


@instrument_app.command("build")
def instrument_build() -> None:
    """Train the sentiment model, both credibility branches, the fusion and the calibrator."""
    from src.instrument import build

    cfg = get_config()
    inst = build(cfg)
    typer.secho(f"\ninstrument {inst.id} built", fg=typer.colors.GREEN)
    typer.echo(f"card -> {cfg.paths.tables / 'instrument_card.md'}")


@instrument_app.command("show")
def instrument_show() -> None:
    """Print the instrument card."""
    cfg = get_config()
    path = cfg.paths.tables / "instrument_card.md"
    if not path.exists():
        raise typer.BadParameter("no instrument card yet: run `instrument build`")
    typer.echo(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------


def _print_verdict(report: dict) -> None:
    v, plan, load = report["verdict"], report["plan"], report["load"]
    ci = v["delta_ci"] or [None, None]
    size = "full slice" if load["sample_size_requested"] is None else f"sample of {load['sample_size_requested']:,}"
    typer.echo(f"\n{report['dataset']['display_name']} / {report['dataset']['slice_label']}   "
               f"n = {v['n']:,} ({size}, seed {report['run']['seed']})")
    typer.echo("─" * 64)
    typer.echo(f"  S_naive                {_num(v['naive'])}")
    typer.echo(f"  S_trust                {_num(v['trust_weighted'])}")
    typer.echo(f"  Δ  manipulation index  {_num(v['manipulation_index'])}   95% CI [{_num(ci[0])}, {_num(ci[1])}]")
    typer.echo(f"  E  exposure            {_num(v['manipulation_exposure'], signed=False)}")
    typer.echo(f"  tier                   {plan['tier']['level']}: {plan['tier']['reason']}")
    for name, fam in plan["families"].items():
        typer.echo(f"  {name:<12} {fam['status']:<12} {len(fam['active'])} active")
    if plan["skipped"]:
        typer.echo("\n  Skipped, not zero-filled:")
        for feature, why in plan["skipped"].items():
            typer.echo(f"    {feature:<28} {why}")
    typer.echo(f"\n  licence {report['dataset']['licence']}   instrument {report['instrument']['id']}\n")


@app.command()
def find(
    query: str = typer.Argument(..., help="StoreProduct name to look for, e.g. 'powerbank'."),
    take: int = typer.Option(0, "--take", help="Fetch the Nth match (1-based). 0 lists them."),
    all_matches: bool = typer.Option(False, "--all", help="Fetch every match, as one corpus."),
    max_reviews: int = typer.Option(None, "--max-reviews", help="Cap per product."),
    refresh: bool = typer.Option(False, "--refresh", help="Re-read the storefront catalogues."),
) -> None:
    """Search the storefronts for a product, then pull its reviews into a corpus.

    With neither `--take` nor `--all` this only lists what it found, so you can
    see what you are about to fetch before fetching it. The corpus it writes is
    registered exactly like an upload, and `audit` runs on it unchanged.
    """
    from src.scraping.ingest import product_to_dataset
    from src.scraping.storefronts import search as storefront_search

    cfg = get_config()
    if not cfg.scraping.active_storefronts:
        raise typer.BadParameter(
            "no storefronts configured; add them under scraping.storefronts in config/config.yaml"
        )

    result = storefront_search(cfg, query, refresh=refresh)
    for site in result.sites:
        state = f"unreachable: {site.error}" if site.error else (
            f"{site.products_seen:,} products searched, {site.matches} matched"
        )
        typer.echo(f"  {site.site_name:<24} {state}")
    if not result.hits:
        typer.echo(f"\n  Nothing matching {query!r}. Try a shorter or more general word.\n")
        raise typer.Exit(code=1)

    typer.echo("")
    for index, hit in enumerate(result.hits, start=1):
        product = hit.product
        count = "?" if product.review_count is None else f"{product.review_count:,}"
        typer.echo(f"  [{index}] {product.name:<34} {product.site_name:<22} {count:>8} reviews")

    if not all_matches and not take:
        typer.echo(f"\n  Fetch one with:  python -m src.cli find {query!r} --take 1\n")
        return

    chosen = result.hits if all_matches else [result.hits[take - 1]]
    entry, report = product_to_dataset(
        cfg,
        [{"site_id": h.product.site_id, "product_id": h.product.product_id} for h in chosen],
        query=query,
        max_reviews=max_reviews,
    )
    typer.echo(f"\n  {report.reviews_found:,} reviews collected")
    for product in report.products:
        state = product["error"] or f"{product['reviews']:,} reviews"
        typer.echo(f"    {product['site_name']:<24} {product['name']:<34} {state}")
    for note in report.notes:
        typer.echo(f"  note: {note}")
    typer.echo(f"  stored as {entry.id}")
    typer.echo(f"\n  audit it with:  python -m src.cli audit {entry.id} --sample all\n")


@app.command()
def scrape(
    url: str = typer.Argument(None, help="Review listing to scrape. Omit to use config/config.yaml."),
    name: str = typer.Option(None, "--name", help="What to call the resulting corpus."),
    licence: str = typer.Option(None, "--licence", help="Terms you hold the scraped text under."),
    licence_source: str = typer.Option(None, "--licence-source", help="Where those terms come from."),
    pages: int = typer.Option(None, "--pages", help="Maximum pages to walk."),
    delay: float = typer.Option(None, "--delay", help="Seconds between requests."),
) -> None:
    """Scrape a review listing into a stored corpus, then audit it like any other.

    Optional by design: the scrape writes a CSV and registers it exactly as an
    upload, so nothing in the analysis pipeline reaches for the network
    (BUILD_SPEC §12.4). robots.txt is honoured and the site's crawl delay
    respected. With no URL, the targets in `config/config.yaml` are used.
    """
    from src.scraping.ingest import scrape_to_dataset

    cfg = get_config()
    targets = cfg.scraping.targets
    if url is None:
        if not targets:
            raise typer.BadParameter("no URL given and config/config.yaml lists no scraping targets")
        target = targets[0]
        url, name = target.url, name or target.name
        licence = licence or target.licence
        licence_source = licence_source or target.licence_source
        if target.is_placeholder:
            raise typer.BadParameter(
                f"config/config.yaml still holds the placeholder target {target.url!r}. "
                "Replace it with the listing you want scraped, or pass a URL directly."
            )
    if not name:
        raise typer.BadParameter("--name is required when a URL is given")
    if not licence or not licence_source:
        raise typer.BadParameter(
            "--licence and --licence-source are required: scraped reviews are somebody else's "
            "words, and the terms you hold them under have to be recorded (SPEC_v3 §3.2)"
        )

    entry, report = scrape_to_dataset(
        cfg, url, display_name=name, licence=licence, licence_source=licence_source,
        max_pages=pages or cfg.scraping.max_pages, delay=delay if delay is not None else cfg.scraping.delay,
    )
    typer.echo(f"\n  {report.reviews_found:,} reviews from {report.pages_fetched} page(s) of {url}")
    if report.pages_blocked:
        typer.echo(f"  {report.pages_blocked} page(s) skipped: robots.txt disallowed them")
    for note in report.notes[:3]:
        typer.echo(f"  note: {note}")
    typer.echo(f"  stored as {entry.id} ({report.stop_reason})")
    typer.echo(f"\n  audit it with:  python -m src.cli audit {entry.id}\n")


@app.command()
def audit(
    dataset_id: str,
    slice_id: str = typer.Option("all", "--slice"),
    sample: str = typer.Option("10000", help="Reviews to sample, or 'all'."),
    families: Optional[str] = typer.Option(None, help="Comma-separated families to restrict to."),
) -> None:
    """Run an analysis now, in this process. It is stored exactly like a dashboard run."""
    from src.datasets.sampling import parse_size
    from src.runs.executor import execute
    from src.runs.store import RunStore

    cfg = get_config()
    store = RunStore.for_config(cfg)
    record = store.create(
        dataset_id=dataset_id, slice_id=slice_id, sample_size=parse_size(sample), seed=cfg.seed,
        families=families.split(",") if families else None,
    )
    typer.echo(f"run {record.run_id}")
    try:
        report = execute(cfg, store, record.run_id)
    except Exception as exc:
        store.fail(record.run_id, f"{type(exc).__name__}: {exc}")
        raise
    _print_verdict(report)


@runs_app.command("list")
def runs_list() -> None:
    """Stored runs, newest first."""
    from src.runs.store import RunStore

    for r in RunStore.for_config(get_config()).list():
        s = r.summary or {}
        delta = _num(s.get("delta")) if s else "     —"
        typer.echo(f"{r.run_id:<30} {r.status:<8} {r.dataset_id:<28} n={s.get('n', '—')!s:<8} Δ {delta}")


@runs_app.command("show")
def runs_show(run_id: str) -> None:
    """The verdict of one stored run."""
    import json

    from src import artifacts

    cfg = get_config()
    path = artifacts.run_dir(cfg, run_id) / "report.json"
    if not path.exists():
        raise typer.BadParameter(f"run {run_id} has no report")
    _print_verdict(json.loads(path.read_text(encoding="utf-8")))


@app.command()
def analyze(
    run_id: Optional[str] = typer.Option(None, "--run", help="Run to read (default: the latest finished)."),
    product_id: Optional[str] = typer.Option(None, "--product-id", help="One product within the run."),
) -> None:
    """S_naive, S_trust, Δ and E with a bootstrap interval, for a run or one product in it."""
    import pandas as pd

    from src import artifacts
    from src.aggregation.bootstrap import bootstrap_delta
    from src.aggregation.scores import aggregate
    from src.runs.store import RunStore

    cfg = get_config()
    if run_id is None:
        done = RunStore.for_config(cfg).list(status="done")
        if not done:
            raise typer.BadParameter("no finished runs; start one with `audit`")
        run_id = done[0].run_id
    scored = pd.read_parquet(artifacts.run_dir(cfg, run_id) / "scored.parquet")
    if product_id is not None:
        scored = scored[scored["product_id"] == product_id]
        if scored.empty:
            raise typer.BadParameter(f"product {product_id} is not in run {run_id}")
    s, w = scored["s"].to_numpy(), scored["w"].to_numpy()
    result = aggregate(s, w, min_reviews=cfg.aggregation.min_reviews_for_confidence)
    boot = bootstrap_delta(s, w, iterations=cfg.aggregation.bootstrap_iterations, seed=cfg.seed)
    ci = boot.delta_ci if boot else (None, None)
    typer.echo(f"\n{run_id}{' / ' + product_id if product_id else ''}   n = {len(scored):,} reviews")
    typer.echo("─" * 58)
    typer.echo(f"  S_naive                {_num(result.naive)}")
    typer.echo(f"  S_trust                {_num(result.trust_weighted)}")
    typer.echo(f"  Δ  manipulation index  {_num(result.manipulation_index)}   95% CI [{_num(ci[0])}, {_num(ci[1])}]")
    typer.echo(f"  E  exposure            {_num(result.manipulation_exposure, signed=False)}")
    typer.echo(f"  sample confidence      {result.confidence}")
    if result.note:
        typer.secho(f"  note: {result.note}", fg=typer.colors.YELLOW)
    typer.echo("")


@app.command()
def explain(
    run_id: str = typer.Option(..., "--run"),
    review_id: str = typer.Option(..., "--review-id"),
) -> None:
    """The SHAP breakdown and plain-English reasons for one review in a run."""
    import json

    import pandas as pd

    from src import artifacts
    from src.explain.shap_service import ShapService
    from src.features.plan import FeaturePlan
    from src.instrument import Instrument

    cfg = get_config()
    directory = artifacts.run_dir(cfg, run_id)
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    scored = pd.read_parquet(directory / "scored.parquet")
    rows = scored[scored["review_id"] == review_id].reset_index(drop=True)
    if rows.empty:
        raise typer.BadParameter(f"review {review_id} is not in run {run_id}")
    features = pd.read_parquet(directory / "features.parquet").loc[[review_id]]
    bundle = Instrument.load(cfg).bundle(FeaturePlan.from_dict(report["plan"]))
    result = ShapService(bundle).explain(features, rows)[0]
    typer.echo(f"\nReview {review_id}   credibility w = {result['weight']:.3f}")
    typer.echo("─" * 58)
    for reason in result["reasons"]:
        typer.echo(f"  • {reason}")
    typer.echo("\n  Top contributions")
    rows = result["contributions"][:6]
    # Scale to the largest contribution shown. A fixed multiplier assumed SHAP
    # values below about 0.6, but they are log-odds and run past 4, so every bar
    # saturated at the cap and the chart said nothing.
    widest = max((abs(c["shap_value"]) for c in rows), default=0.0) or 1.0
    for c in rows:
        bar = "▇" * max(1, round(abs(c["shap_value"]) / widest * 24))
        sign = "+" if c["shap_value"] > 0 else "−"
        typer.echo(f"    {c['feature']:<30} {sign}{abs(c['shap_value']):.4f}  {bar}")
    typer.echo("")


@app.command()
def compare(run_ids: list[str]) -> None:
    """Δ for two or more runs side by side, refusing to rank incomparable ones."""
    from src.runs.compare import compare as compare_runs
    from src.runs.store import RunStore

    store = RunStore.for_config(get_config())
    result = compare_runs([store.get(r) for r in run_ids])
    for row in result["runs"]:
        mark = "" if row["comparable"] else "   ≠ not comparable"
        typer.echo(f"{row['dataset']:<36} n={row['n']:>7,}  Δ {_num(row['delta'])}  E {_num(row['exposure'], False)}"
                   f"  tier {row['tier']['level']}{mark}")
    typer.secho(f"\n{result['headline']}", fg=typer.colors.GREEN if result["comparable"] else typer.colors.YELLOW)
    for warning in result["warnings"] + result["notices"]:
        typer.echo(f"  - {warning}")


@app.command()
def serve(
    host: Optional[str] = typer.Option(None),
    port: Optional[int] = typer.Option(None),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """Run the API the dashboard talks to."""
    import uvicorn

    cfg = get_config()
    uvicorn.run("src.api.main:app", host=host or cfg.api.host, port=port or cfg.api.port, reload=reload, log_level="info")


# ---------------------------------------------------------------------------
# Experiments (BUILD_SPEC §8, SPEC_v3 §5)
# ---------------------------------------------------------------------------


@app.command()
def contamination() -> None:
    """Inject machine-generated reviews at known rates and check Δ recovers them (§8.1)."""
    from src.experiments.contamination import run

    cfg = get_config()
    result = run(cfg)
    typer.echo(result["summary"].to_string(index=False))
    typer.secho(f"\n{result['verdict']}", fg=typer.colors.GREEN if result["metrics"]["passed"] else typer.colors.RED)


@app.command()
def ablation() -> None:
    """Retrain with each feature family removed in turn (§8.2)."""
    from src.experiments.ablation import run

    typer.echo(run(get_config()).to_string(index=False))


@app.command("cross-dataset")
def cross_dataset(sample: str = typer.Option("10000", help="Reviews per corpus, or 'all'.")) -> None:
    """Audit every corpus in the picker and compare them (SPEC_v3 §5, the headline)."""
    from src.datasets.sampling import parse_size
    from src.experiments.cross_dataset import run

    result = run(get_config(), sample_size=parse_size(sample))
    typer.echo(result["table"].to_string(index=False))


@app.command("annotation-sample")
def annotation_sample(
    run_id: Optional[str] = typer.Option(None, "--run", help="Run to sample from (default: the latest finished)."),
    n: int = typer.Option(400, help="Sample size (§8.3 asks for 300-500)."),
) -> None:
    """Draw the stratified manual-annotation sheet and write its guideline (§8.3)."""
    from src.experiments.annotation import build_sample

    typer.echo(f"annotation sheet -> {build_sample(get_config(), run_id=run_id, n=n)}")


@app.command()
def results() -> None:
    """Regenerate reports/RESULTS.md from the experiment outputs."""
    from src.experiments.report_summary import run

    typer.echo(f"results -> {run(get_config())}")


@app.command()
def reproduce(skip_build: bool = typer.Option(False, "--skip-build", help="Reuse the current instrument.")) -> None:
    """Every result in reports/, in order: instrument, contamination, ablation, cross-dataset audit."""
    from src.datasets.sampling import parse_size
    from src.experiments import ablation as ablation_study
    from src.experiments import annotation, contamination as contamination_study, cross_dataset, report_summary
    from src.instrument import build

    cfg = get_config()
    if not skip_build:
        build(cfg)
    outcome = contamination_study.run(cfg)
    if not outcome["metrics"]["passed"]:
        typer.secho(f"GATE WARNING: {outcome['verdict']}", fg=typer.colors.YELLOW)
    ablation_study.run(cfg)
    audit_result = cross_dataset.run(cfg, sample_size=parse_size("10000"))
    annotation.build_sample(cfg, run_id=audit_result["reference_run"])
    typer.secho(f"\nresults -> {report_summary.run(cfg)}", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()

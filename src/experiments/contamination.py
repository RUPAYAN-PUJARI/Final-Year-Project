"""Controlled contamination — the central experiment (BUILD_SPEC §8.1).

No public review dataset carries verified fraud labels, so every reported
detection number ordinarily rests on a proxy. This experiment removes the
proxy: we inject machine-generated reviews at a **known** rate and ask whether
Δ moves with it.

    for rate in [0.00, 0.05, 0.10, 0.20]:
        corpus = clean_corpus + inject(machine_generated, rate)
        record (true_rate, Δ, S_naive, S_trust, E)

Five seeds per rate, both polarities: positive injection is promotional
inflation, negative injection is review bombing. A method that only catches the
first is only half a method.

**Success criterion:** Δ rises monotonically with the injection rate under
positive injection, and falls monotonically under negative injection.

Two notes on honesty:

* Nothing is refitted on the contaminated corpus. The credibility model, the
  sentiment model and the feature imputation parameters all come from the
  original training split, exactly as at deployment. Refitting would let the
  injection tune its own detector.
* Δ is in sentiment units and the injection rate is a fraction, so the two
  cannot be differenced. The recovery error reported here is
  ``MAE(E, true_rate)`` — the exposure E *is* the model's estimate of the
  manipulated share, and shares the rate's scale by construction.

:class:`ContaminationHarness` holds the family-independent setup (host
selection, injection generation, embeddings, perplexity, sentiment) so the
ablation study can sweep many model configurations without repeating it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from src import artifacts
from src.aggregation.scores import aggregate, hard_filter_sentiment, naive_sentiment
from src.config import Config, FeatureFamilies, get_feature_families
from src.data import schema
from src.data.synthetic import generate_injection
from src.data.textgen import CATEGORIES
from src.logging_conf import get_logger, timed
from src.plotting import GRID, MUTED, SIGNAL, TRUST, save, style

log = get_logger(__name__)

MIN_HOST_REVIEWS = 60
#: Hosts are drawn from mid-sized products. Below the floor there is not enough
#: signal to contaminate meaningfully; above the ceiling a 20% injection means
#: hundreds of extra reviews per host per condition, and the sweep — 40
#: conditions, each re-extracting features — stops being affordable without
#: telling us anything the mid-range does not.
MAX_HOST_REVIEWS = 400

#: (features, texts) -> credibility weights in [0, 1]
WeightFn = Callable[[pd.DataFrame, list[str]], np.ndarray]


@dataclass
class HostProduct:
    product_id: str
    category: str
    name: str
    rows: pd.DataFrame


def _injection_count(n_clean: int, rate: float) -> int:
    """Number to add so that injected / (clean + injected) == rate."""
    if rate <= 0:
        return 0
    return int(round(n_clean * rate / (1.0 - rate)))


class ContaminationHarness:
    """Reusable contamination rig: hosts, injections and their cached scores."""

    def __init__(self, cfg: Config, n_products: int = 12, slug: str = "full") -> None:
        from src.features import embeddings as emb
        from src.features import perplexity as pp
        from src.models.sentiment import load_model, polarity_from_proba
        from src.pipeline import load_scored

        self.cfg = cfg
        self.scored = load_scored(cfg, slug)

        # The sweep rebuilds contract-shaped frames from these rows, so check
        # the columns are all here rather than failing later inside a pandas
        # indexer with nothing to point at.
        missing = [c for c in schema.REQUIRED_COLUMNS if c not in self.scored.columns]
        if missing:
            raise KeyError(
                f"scored corpus is missing contract columns {missing}. "
                "Re-run `python -m src.cli score` after updating SCORED_COLUMNS."
            )

        self.hosts = self._pick_hosts(self.scored, n_products, cfg.seed)
        self.base = pd.concat([h.rows for h in self.hosts], ignore_index=True)

        self.injections = self._build_injections()
        pool = [v for v in self.injections.values() if len(v)]
        self.all_injected = pd.concat(pool, ignore_index=True) if pool else pd.DataFrame(columns=schema.COLUMNS)

        sentiment_model = load_model(cfg)
        with timed(log, "contamination: scoring the injection pool") as meta:
            meta["n"] = len(self.all_injected)
            texts = (
                self.all_injected["title"].astype("string").fillna("")
                + ". "
                + self.all_injected["body"].astype("string").fillna("")
            ).str.strip(". ").tolist()
            injected_s = polarity_from_proba(sentiment_model.predict_proba(texts))
            if cfg.features.use_perplexity and pp.available():
                pp.build_cache(cfg, self.all_injected)

        self.sentiment_lookup = pd.concat(
            [
                pd.DataFrame({"review_id": self.base["review_id"].to_numpy(), "s": self.base["s"].to_numpy()}),
                pd.DataFrame({"review_id": self.all_injected["review_id"].to_numpy(), "s": injected_s}),
            ],
            ignore_index=True,
        ).drop_duplicates(subset=["review_id"])
        self._s_map = self.sentiment_lookup.set_index("review_id")["s"]

        universe = pd.concat(
            [
                self.base[list(schema.REQUIRED_COLUMNS)].assign(split="test"),
                self.all_injected[list(schema.REQUIRED_COLUMNS)].assign(split="test"),
            ],
            ignore_index=True,
        ).drop_duplicates(subset=["review_id"]).reset_index(drop=True)
        self.embeddings, self.embedding_ids = emb.compute(cfg, universe, use_cache=False)
        self.perplexity_cache = pp.load_cache(cfg) if cfg.features.use_perplexity else None

    # -- setup -------------------------------------------------------------

    @staticmethod
    def _pick_hosts(scored: pd.DataFrame, n_products: int, seed: int) -> list[HostProduct]:
        """Products with enough *genuine* reviews to contaminate meaningfully.

        Only rows the ground truth marks genuine form the base corpus, so the 0%
        condition really is 0%, and Δ there measures the method's false-alarm
        floor rather than pre-existing manipulation.
        """
        clean = scored[scored["label_weak"] == 0] if "label_weak" in scored else scored
        counts = clean.groupby("product_id").size()
        eligible = counts[(counts >= MIN_HOST_REVIEWS) & (counts <= MAX_HOST_REVIEWS)]
        if eligible.empty:
            eligible = counts[counts >= MIN_HOST_REVIEWS]
        if eligible.empty:
            raise ValueError(
                f"no product has {MIN_HOST_REVIEWS}+ genuine reviews to host an injection; "
                "increase synthetic.target_reviews in config/config.yaml"
            )

        rng = np.random.default_rng(seed)
        pool = eligible.sort_values(ascending=False).index.to_numpy()
        chosen = rng.choice(pool, size=min(n_products, len(pool)), replace=False)

        hosts = []
        for pid in sorted(chosen):
            rows = clean[clean["product_id"] == pid]
            category = str(rows["product_category"].iloc[0])
            vocab = CATEGORIES.get(category) or next(iter(CATEGORIES.values()))
            name = vocab.products[int(str(pid)[-3:].lstrip("P0") or 0) % len(vocab.products)]
            hosts.append(HostProduct(str(pid), category, name, rows))

        log.info(
            "contamination: %d host products, %d genuine reviews (%d-%d per product)",
            len(hosts),
            sum(len(h.rows) for h in hosts),
            min(len(h.rows) for h in hosts),
            max(len(h.rows) for h in hosts),
        )
        return hosts

    def _build_injections(self) -> dict[tuple, pd.DataFrame]:
        cfg = self.cfg
        out: dict[tuple, pd.DataFrame] = {}
        for polarity in cfg.contamination.polarities:
            for rate in cfg.contamination.rates:
                for seed in cfg.contamination.seeds:
                    frames = []
                    for host in self.hosts:
                        n = _injection_count(len(host.rows), rate)
                        if n == 0:
                            continue
                        frames.append(
                            generate_injection(
                                n,
                                product_id=host.product_id,
                                product_name=host.name,
                                category=host.category,
                                polarity=polarity,
                                seed=cfg.seed * 1000 + seed,
                                window=(host.rows["timestamp"].min(), host.rows["timestamp"].max()),
                                # The host id has to be in the prefix. Without
                                # it every host restarts its counter at zero, so
                                # ids collide across hosts in the same condition
                                # — and, worse, the injected *reviewers* collide
                                # too, inventing co-review structure that no
                                # campaign actually had.
                                id_prefix=(
                                    f"i{polarity[:3]}{int(rate * 100):02d}"
                                    f"s{seed}{host.product_id}"
                                ),
                            )
                        )
                    out[(polarity, rate, seed)] = (
                        pd.concat(frames, ignore_index=True)
                        if frames
                        else pd.DataFrame(columns=list(schema.COLUMNS))
                    )
        for (polarity, rate, seed), frame in out.items():
            if len(frame) and frame["review_id"].duplicated().any():
                raise AssertionError(
                    f"injected review ids collide within condition "
                    f"({polarity}, rate={rate}, seed={seed}); check id_prefix uniqueness"
                )

        log.info(
            "contamination: %d conditions, %d injected reviews generated",
            len(out),
            sum(len(v) for v in out.values()),
        )
        return out

    # -- sweeping ----------------------------------------------------------

    def sweep(
        self,
        families: FeatureFamilies,
        weights_fn: WeightFn,
        *,
        seeds: Sequence[int] | None = None,
        polarities: Iterable[str] | None = None,
        aggregation: str = "soft",
    ) -> pd.DataFrame:
        """Run every (polarity, rate, seed) condition for one model configuration."""
        from src.features.assemble import load_fitted_extractors, transform_with_fitted
        from src.models.credibility_text import texts_from

        seeds = list(seeds or self.cfg.contamination.seeds)
        polarities = list(polarities or self.cfg.contamination.polarities)

        extractors = load_fitted_extractors(
            self.cfg,
            families,
            embeddings=self.embeddings,
            embedding_ids=self.embedding_ids,
            perplexity_cache=self.perplexity_cache,
            sentiment=self.sentiment_lookup,
        )
        cols = list(schema.REQUIRED_COLUMNS)
        records: list[dict] = []

        for (polarity, rate, seed), injected in self.injections.items():
            if polarity not in polarities or seed not in seeds:
                continue
            if injected.empty:
                # The 0% condition. Concatenating an empty object-dtype frame
                # would quietly downcast the typed columns and break the
                # extractors, so take the base as it is.
                frame = self.base[cols].copy()
            else:
                frame = pd.concat([self.base[cols], injected[cols]], ignore_index=True)
            features = transform_with_fitted(extractors, frame)
            w = weights_fn(features, texts_from(frame))
            s = self._s_map.reindex(frame["review_id"].to_numpy()).to_numpy()
            frame = frame.assign(s=s, w=w, injected=frame["review_id"].isin(injected["review_id"]))

            for host in self.hosts:
                rows = frame[frame["product_id"] == host.product_id]
                if rows.empty:
                    continue
                records.append(
                    self._record(rows, polarity, rate, seed, host.product_id, aggregation)
                )
            log.info("contamination[%s]: %s rate=%.2f seed=%d", families.slug(), polarity, rate, seed)

        return pd.DataFrame(records)

    def _record(
        self, rows: pd.DataFrame, polarity: str, rate: float, seed: int, product_id: str, aggregation: str
    ) -> dict:
        s = rows["s"].to_numpy()
        w = rows["w"].to_numpy()
        result = aggregate(
            s,
            w,
            min_reviews=self.cfg.aggregation.min_reviews_for_confidence,
            hard_filter_threshold=self.cfg.aggregation.hard_filter_threshold,
        )

        if aggregation == "hard":
            # §1.4: does discarding actually beat weighting? Compare like for like.
            filtered = hard_filter_sentiment(s, w, self.cfg.aggregation.hard_filter_threshold)
            recovered = filtered
            delta = None if recovered is None else naive_sentiment(s) - recovered
            exposure = float((w < self.cfg.aggregation.hard_filter_threshold).mean())
        else:
            recovered = result.trust_weighted
            delta = result.manipulation_index
            exposure = result.manipulation_exposure

        return {
            "polarity": polarity,
            "true_rate": rate,
            "seed": seed,
            "product_id": product_id,
            "n_reviews": len(rows),
            "n_injected": int(rows["injected"].sum()),
            "observed_rate": float(rows["injected"].mean()),
            "S_naive": result.naive,
            "S_trust": recovered,
            "delta": delta,
            "exposure": exposure,
            "mean_w_injected": (
                float(rows.loc[rows["injected"], "w"].mean()) if rows["injected"].any() else float("nan")
            ),
            "mean_w_genuine": float(rows.loc[~rows["injected"], "w"].mean()),
        }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def summarise(detail: pd.DataFrame) -> pd.DataFrame:
    """Mean and std across seeds and host products, per (polarity, rate)."""
    summary = (
        detail.groupby(["polarity", "true_rate"])
        .agg(
            delta_mean=("delta", "mean"),
            delta_std=("delta", "std"),
            naive_mean=("S_naive", "mean"),
            trust_mean=("S_trust", "mean"),
            exposure_mean=("exposure", "mean"),
            exposure_std=("exposure", "std"),
            w_injected=("mean_w_injected", "mean"),
            w_genuine=("mean_w_genuine", "mean"),
            n=("delta", "size"),
        )
        .reset_index()
    )
    return summary.fillna({"delta_std": 0.0, "exposure_std": 0.0})


def assess(summary: pd.DataFrame) -> dict:
    """Monotonicity, correlation and recovery error — the pass/fail criteria."""
    metrics: dict = {}
    verdicts: list[str] = []

    for polarity, group in summary.groupby("polarity"):
        group = group.sort_values("true_rate")
        deltas = group["delta_mean"].to_numpy(dtype="float64")
        rates = group["true_rate"].to_numpy(dtype="float64")
        exposure = group["exposure_mean"].to_numpy(dtype="float64")

        expected_increase = polarity == "positive"
        diffs = np.diff(deltas)
        monotonic = bool(np.all(diffs > 0) if expected_increase else np.all(diffs < 0))
        correlation = float(np.corrcoef(rates, deltas)[0, 1]) if len(rates) > 1 else float("nan")

        metrics[polarity] = {
            "monotonic": monotonic,
            "correlation": correlation,
            "delta_at_zero": float(deltas[0]),
            "delta_at_max": float(deltas[-1]),
            "delta_span": float(deltas[-1] - deltas[0]),
            "exposure_mae": float(np.mean(np.abs(exposure - rates))),
            "exposure_mae_centred": float(np.mean(np.abs((exposure - exposure[0]) - rates))),
        }
        verdicts.append(
            f"{polarity}: monotonic={monotonic}, r={correlation:+.4f}, "
            f"Δ span {deltas[-1] - deltas[0]:+.4f}"
        )

    passed = all(v["monotonic"] for v in metrics.values() if isinstance(v, dict))
    metrics["passed"] = passed
    metrics["verdict"] = ("GATE PASSED — " if passed else "GATE FAILED — ") + "; ".join(verdicts)
    return metrics


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(cfg: Config, n_products: int = 12, families: FeatureFamilies | None = None) -> dict:
    """Full sweep with the trained model; writes the table and the curves."""
    from src.models.fusion import CredibilityBundle

    families = families or get_feature_families()
    slug = families.slug()
    bundle = CredibilityBundle.load(cfg, slug)

    harness = ContaminationHarness(cfg, n_products=n_products, slug=slug)
    with timed(log, "contamination sweep"):
        detail = harness.sweep(families, bundle.weights)

    cfg.paths.external.mkdir(parents=True, exist_ok=True)
    detail.to_parquet(cfg.paths.external / "contamination_detail.parquet", index=False)

    summary = summarise(detail)
    metrics = assess(summary)
    _plot(cfg, summary, detail)
    _write_table(cfg, summary, metrics, n_hosts=len(harness.hosts))
    artifacts.table(cfg, "contamination_results.json").write_text(
        json.dumps({"summary": summary.to_dict(orient="records"), "metrics": metrics}, indent=2),
        encoding="utf-8",
    )

    log.info(metrics["verdict"])
    return {"summary": summary, "detail": detail, "metrics": metrics, "verdict": metrics["verdict"]}


def _plot(cfg: Config, summary: pd.DataFrame, detail: pd.DataFrame) -> None:
    with style():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))

        ax = axes[0]
        for polarity, group in summary.groupby("polarity"):
            group = group.sort_values("true_rate")
            ax.errorbar(
                group["true_rate"],
                group["delta_mean"],
                yerr=group["delta_std"],
                marker="o",
                ms=5,
                lw=1.8,
                capsize=3,
                color=SIGNAL if polarity == "positive" else TRUST,
                label=f"{polarity} injection",
            )
        ax.axhline(0, color=GRID, lw=1, ls="--")
        ax.set_xlabel("true injection rate")
        ax.set_ylabel("Δ  (manipulation index)")
        ax.set_title("Δ tracks the injection rate")
        ax.legend()

        ax = axes[1]
        positive = summary[summary["polarity"] == "positive"].sort_values("true_rate")
        ax.plot(positive["true_rate"], positive["naive_mean"], marker="o", ms=5, lw=1.8,
                color=MUTED, label="$S_{naive}$")
        ax.plot(positive["true_rate"], positive["trust_mean"], marker="o", ms=5, lw=1.8,
                color=TRUST, label="$S_{trust}$")
        ax.fill_between(positive["true_rate"], positive["trust_mean"], positive["naive_mean"],
                        color=SIGNAL, alpha=0.18, label="recovered inflation")
        ax.set_xlabel("true injection rate")
        ax.set_ylabel("sentiment")
        ax.set_title("Naive inflates; trust-weighted holds")
        ax.legend()

        ax = axes[2]
        top = float(max(summary["true_rate"]))
        ax.plot([0, top], [0, top], color=GRID, lw=1, ls="--", label="perfect recovery")
        for polarity, group in summary.groupby("polarity"):
            group = group.sort_values("true_rate")
            ax.errorbar(
                group["true_rate"], group["exposure_mean"], yerr=group["exposure_std"],
                marker="o", ms=5, lw=1.8, capsize=3,
                color=SIGNAL if polarity == "positive" else TRUST, label=f"E, {polarity}",
            )
        ax.set_xlabel("true injection rate")
        ax.set_ylabel("E  (manipulation exposure)")
        ax.set_title("Exposure against ground truth")
        ax.legend()

        save(fig, artifacts.figure(cfg, "contamination_curve.png"))

    with style():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.0))
        pos = detail[(detail["polarity"] == "positive") & (detail["true_rate"] > 0)]
        grouped = pos.groupby("true_rate")[["mean_w_injected", "mean_w_genuine"]].mean()
        x = np.arange(len(grouped))
        ax.bar(x - 0.2, grouped["mean_w_genuine"], width=0.4, color=TRUST, label="genuine")
        ax.bar(x + 0.2, grouped["mean_w_injected"], width=0.4, color=SIGNAL, label="injected")
        ax.set_xticks(x, [f"{r:.0%}" for r in grouped.index])
        ax.set_xlabel("injection rate")
        ax.set_ylabel("mean credibility weight  w")
        ax.set_title("The mechanism: injected reviews lose weight")
        ax.legend()
        save(fig, artifacts.figure(cfg, "contamination_weights.png"))


def _write_table(cfg: Config, summary: pd.DataFrame, metrics: dict, n_hosts: int) -> None:
    lines = [
        "# Controlled contamination results",
        "",
        f"{n_hosts} host products, {len(cfg.contamination.seeds)} seeds per rate, both polarities. "
        "Values are means over seeds and host products; ± is the standard deviation across runs.",
        "",
        "Nothing is refitted on the contaminated corpus — the credibility model, the sentiment "
        "model and the feature imputation parameters all come from the original training split, "
        "as they would at deployment.",
        "",
    ]

    for polarity in summary["polarity"].unique():
        group = summary[summary["polarity"] == polarity].sort_values("true_rate")
        label = (
            "Positive injection (promotional inflation)"
            if polarity == "positive"
            else "Negative injection (review bombing)"
        )
        lines += [
            f"## {label}",
            "",
            "| True rate | Δ | S_naive | S_trust | E (exposure) | w̄ injected | w̄ genuine |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, r in group.iterrows():
            w_inj = "—" if pd.isna(r["w_injected"]) else f"{r['w_injected']:.3f}"
            lines.append(
                f"| {r['true_rate']:.0%} | **{r['delta_mean']:+.4f}** ± {r['delta_std']:.4f} | "
                f"{r['naive_mean']:+.4f} | {r['trust_mean']:+.4f} | "
                f"{r['exposure_mean']:.4f} ± {r['exposure_std']:.4f} | {w_inj} | {r['w_genuine']:.3f} |"
            )
        m = metrics[polarity]
        lines += [
            "",
            f"- Monotonic in the expected direction: **{m['monotonic']}**",
            f"- Correlation between rate and Δ: **r = {m['correlation']:+.4f}**",
            f"- Δ at 0% injection: {m['delta_at_zero']:+.4f} — the false-alarm floor",
            f"- Exposure MAE against the true rate: {m['exposure_mae']:.4f} "
            f"(baseline-corrected {m['exposure_mae_centred']:.4f})",
            "",
        ]

    lines += [
        "## Verdict",
        "",
        f"**{metrics['verdict']}**",
        "",
        "## How to read Δ and E",
        "",
        "Δ is in sentiment units — the gap between what the visible average says and what the "
        "credible reviews say. It cannot be differenced against an injection rate, which is a "
        "fraction, so the recovery error above uses **E**, the share of the corpus the model "
        "declines to trust, which shares the rate's scale by construction.",
        "",
        "The non-zero Δ at 0% injection is the method's false-alarm floor: the credibility model "
        "distrusts some genuine reviews. Reporting it is the point; subtracting it away would not be.",
        "",
        "One property of this injection worth stating: each injected review comes from its own "
        "throwaway account, which models a campaign bought in bulk rather than a ring of "
        "long-lived accounts. It therefore exercises the linguistic and text evidence and the "
        "singleton/verification signals, but not co-review structure — the base corpus's own "
        "rings are what exercise that.",
        "",
        "Figures: `reports/figures/contamination_curve.png`, "
        "`reports/figures/contamination_weights.png`.",
        "",
    ]
    artifacts.table(cfg, "contamination_results.md").write_text("\n".join(lines), encoding="utf-8")

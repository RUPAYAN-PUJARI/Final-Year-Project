"""Controlled contamination (BUILD_SPEC §8.1, SPEC_v3 §5).

No public review corpus carries verified fraud labels, so every detection number
ordinarily rests on a proxy. This experiment removes the proxy: machine-generated
reviews are injected into real products at a **known** rate, and Δ must follow::

    for rate in [0.00, 0.05, 0.10, 0.20]:
        corpus = clean_products + inject(machine_generated, rate)
        record (true_rate, Δ, S_naive, S_trust, E)

Five seeds per rate and both polarities: positive injection is promotional
inflation, negative injection is review bombing.

**Success criterion:** Δ rises monotonically with the rate under positive
injection and falls monotonically under negative injection.

What makes the result honest:

* **The hosts are unseen.** They are products of the reference dataset that
  the instrument's training sample did not include, so the clean slice is
  genuinely out-of-sample.
* **Nothing is refitted.** Sentiment, features, imputation, tabular branch,
  fusion and calibrator all come from the instrument as built. Refitting would
  let the injection tune its own detector.
* **The injected text is unseen too.** It comes from the Salminen corpus's
  injection pool, which the text branch never trained on.
* **The injection carries no signature of its own.** Its length distribution is
  matched to the host's. Drawn uniformly the pool is far shorter than a real
  corpus, and the model learned "short" rather than "manipulated" — recovering
  the injection perfectly while flagging terse genuine reviews elsewhere. A
  recovery curve is only evidence about manipulation once that is removed.
* **"Clean" means real, not verified genuine.** The host reviews are real
  reviews nobody labelled, so Δ at 0% is the corpus's own baseline: false
  alarms plus any manipulation already present. It is reported, not subtracted
  away.

Δ is in sentiment units and a rate is a fraction, so they cannot be differenced.
Recovery error is ``MAE(E − E₀, rate)``: exposure above its 0% baseline, against
the true rate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import artifacts
from src.aggregation.scores import aggregate, hard_filter_sentiment, naive_sentiment
from src.config import Config
from src.data import fake_reviews, injection, schema
from src.datasets import cache, sampling
from src.datasets.registry import registry_for
from src.features.plan import FeaturePlan
from src.instrument import Instrument
from src.logging_conf import get_logger, timed
from src.plotting import GRID, INK, MUTED, SIGNAL, TRUST, save, style

log = get_logger(__name__)

MIN_HOST_REVIEWS = 60
#: Above this a 20% injection means hundreds of extra reviews per host per
#: condition, and the sweep stops being affordable without telling us anything
#: the mid-range does not.
MAX_HOST_REVIEWS = 400
HEADLINE_HOSTS = 12

CONTEXT_COLUMNS = list(schema.COLUMNS)


def injection_count(n_clean: int, rate: float) -> int:
    """How many to add so that injected / (clean + injected) == rate."""
    return 0 if rate <= 0 else int(round(n_clean * rate / (1.0 - rate)))


@dataclass
class Host:
    product_id: str
    rows: pd.DataFrame


class ContaminationHarness:
    """Host products, their injections, and a scorer that reuses cached text work."""

    def __init__(self, cfg: Config, instrument: Instrument, n_hosts: int = HEADLINE_HOSTS) -> None:
        self.cfg, self.instrument = cfg, instrument
        dataset = instrument.meta["reference"]["dataset_id"]
        adapter = registry_for(cfg).adapter(dataset)
        self.caps = adapter.capabilities()
        pool = cache.materialise(cfg, adapter, instrument.meta["reference"]["slice_id"]).read()
        unseen = pool[~pool["product_id"].isin(instrument.exclusions(dataset))]
        self.hosts = self._pick_hosts(unseen, n_hosts)
        self.base = pd.concat([h.rows for h in self.hosts], ignore_index=True)
        self.texts = fake_reviews.load(cfg)
        # §8.1 is about machine-generated contamination, so the text is all CG.
        self.rules = cfg.injection.model_copy(update={"machine_text_share": 1.0})
        self.embedding_cache = artifacts.embedding_cache(cfg, "contamination")
        log.info(
            "contamination: %d unseen host products, %d real reviews", len(self.hosts), len(self.base)
        )

    def _pick_hosts(self, unseen: pd.DataFrame, n_hosts: int) -> list[Host]:
        counts = unseen.groupby("product_id").size()
        eligible = counts[(counts >= MIN_HOST_REVIEWS) & (counts <= MAX_HOST_REVIEWS)]
        if len(eligible) < n_hosts:
            raise ValueError(
                f"only {len(eligible)} unseen products have {MIN_HOST_REVIEWS}-{MAX_HOST_REVIEWS} reviews"
            )
        order = sampling.order_key(pd.Series(eligible.index), self.cfg.seed).sort_values()
        chosen = sorted(eligible.index[order.index[:n_hosts]])
        return [Host(pid, unseen[unseen["product_id"] == pid].reset_index(drop=True)) for pid in chosen]

    def injected(self, polarity: str, rate: float, seed: int) -> pd.DataFrame:
        frames = []
        for i, host in enumerate(self.hosts):
            n = injection_count(len(host.rows), rate)
            if n == 0:
                continue
            pool = injection.TextPool.from_corpus(self.texts, self.cfg.injection.text_categories, seed=seed * 101 + i)
            # Same guard as the instrument build: the injected reviews must not
            # be separable from the host's by length alone (§8.1).
            pool.match_lengths(host.rows["body"].str.split().str.len())
            frame = injection.inject(
                host.rows, self.caps, n=n, pool=pool, cfg=self.rules,
                seed=self.cfg.seed * 10_000 + seed * 100 + i, polarity=polarity,
            ).drop(columns="_campaign")
            # Ids must not collide across hosts, or distinct campaigns would
            # share reviewers and invent co-review structure nobody created.
            prefix = f"c{polarity[:3]}{int(rate * 100):02d}s{seed}h{i}-"
            frame["review_id"] = prefix + frame["review_id"]
            frame["reviewer_id"] = frame["reviewer_id"].where(
                frame["reviewer_id"].isin(host.rows["reviewer_id"]), prefix + frame["reviewer_id"]
            )
            frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else schema.empty_frame()

    def score(self, frame: pd.DataFrame, plan: FeaturePlan) -> pd.DataFrame:
        scored, _, _ = self.instrument.score(frame, plan, embedding_cache=self.embedding_cache)
        return scored

    def sweep(
        self,
        plan: FeaturePlan,
        *,
        seeds: list[int] | None = None,
        polarities: list[str] | None = None,
        aggregation: str = "soft",
        weights=None,
    ) -> pd.DataFrame:
        """Every (polarity, rate, seed) condition under one feature plan.

        `weights`, if given, replaces the instrument's w: a function of the
        scored frame, used by the ablation's text-only row.
        """
        cfg = self.cfg
        records = []
        cached_zero: pd.DataFrame | None = None
        for polarity in polarities or cfg.contamination.polarities:
            for rate in cfg.contamination.rates:
                for seed in seeds or cfg.contamination.seeds:
                    injected = self.injected(polarity, rate, seed)
                    if injected.empty and cached_zero is not None:
                        scored = cached_zero  # every 0% condition is the same corpus
                    else:
                        frame = pd.concat([self.base[CONTEXT_COLUMNS], injected[CONTEXT_COLUMNS]], ignore_index=True)
                        scored = self.score(frame, plan)
                        if injected.empty:
                            cached_zero = scored
                    if weights is not None:
                        scored = scored.assign(w=weights(scored))
                    scored = scored.assign(injected=scored["review_id"].isin(injected["review_id"]))
                    for host in self.hosts:
                        rows = scored[scored["product_id"] == host.product_id]
                        records.append(self._record(rows, polarity, rate, seed, host.product_id, aggregation))
                    log.info("contamination[%s]: %s rate=%.2f seed=%d", plan.id, polarity, rate, seed)
        return pd.DataFrame(records)

    def _record(self, rows, polarity, rate, seed, product_id, aggregation) -> dict:
        s, w = rows["s"].to_numpy(), rows["w"].to_numpy()
        result = aggregate(s, w, min_reviews=self.cfg.aggregation.min_reviews_for_confidence)
        if aggregation == "hard":
            # §1.4: does discarding beat weighting? Same model, other rule.
            kept = hard_filter_sentiment(s, w, self.cfg.aggregation.hard_filter_threshold)
            trust, delta = kept, (None if kept is None else naive_sentiment(s) - kept)
            exposure = float((w < self.cfg.aggregation.hard_filter_threshold).mean())
        else:
            trust, delta, exposure = result.trust_weighted, result.manipulation_index, result.manipulation_exposure
        injected = rows["injected"].to_numpy()
        return {
            "polarity": polarity,
            "true_rate": rate,
            "seed": seed,
            "product_id": product_id,
            "n_reviews": len(rows),
            "n_injected": int(injected.sum()),
            "S_naive": result.naive,
            "S_trust": trust,
            "delta": delta,
            "exposure": exposure,
            "mean_w_injected": float(w[injected].mean()) if injected.any() else float("nan"),
            "mean_w_real": float(w[~injected].mean()),
        }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def summarise(detail: pd.DataFrame) -> pd.DataFrame:
    """Mean and spread across seeds and hosts, per (polarity, rate)."""
    return (
        detail.groupby(["polarity", "true_rate"])
        .agg(
            delta_mean=("delta", "mean"),
            delta_std=("delta", "std"),
            naive_mean=("S_naive", "mean"),
            trust_mean=("S_trust", "mean"),
            exposure_mean=("exposure", "mean"),
            exposure_std=("exposure", "std"),
            w_injected=("mean_w_injected", "mean"),
            w_real=("mean_w_real", "mean"),
            n=("delta", "size"),
        )
        .reset_index()
        .fillna({"delta_std": 0.0, "exposure_std": 0.0})
    )


def assess(summary: pd.DataFrame) -> dict:
    """Monotonicity, correlation and recovery error: the gate."""
    metrics: dict = {}
    verdicts = []
    for polarity, group in summary.groupby("polarity"):
        group = group.sort_values("true_rate")
        deltas, rates = group["delta_mean"].to_numpy(float), group["true_rate"].to_numpy(float)
        exposure = group["exposure_mean"].to_numpy(float)
        diffs = np.diff(deltas)
        monotonic = bool(np.all(diffs > 0) if polarity == "positive" else np.all(diffs < 0))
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
        verdicts.append(f"{polarity}: monotonic={monotonic}, r={correlation:+.4f}, Δ span {deltas[-1] - deltas[0]:+.4f}")
    metrics["passed"] = all(v["monotonic"] for v in metrics.values() if isinstance(v, dict))
    metrics["verdict"] = ("GATE PASSED: " if metrics["passed"] else "GATE FAILED: ") + "; ".join(verdicts)
    return metrics


def run(cfg: Config, n_hosts: int = HEADLINE_HOSTS) -> dict:
    """The headline sweep with the instrument's full plan; writes table and figures."""
    instrument = Instrument.load(cfg)
    plan = instrument.plan(instrument.reference_fields)
    harness = ContaminationHarness(cfg, instrument, n_hosts=n_hosts)
    with timed(log, "contamination sweep"):
        detail = harness.sweep(plan)

    cfg.paths.external.mkdir(parents=True, exist_ok=True)
    detail.to_parquet(cfg.paths.external / "contamination_detail.parquet", index=False)
    summary = summarise(detail)
    metrics = assess(summary)
    _plot(cfg, summary, detail)
    _write_table(cfg, summary, metrics, harness, instrument)
    artifacts.table(cfg, "contamination_results.json").write_text(
        json.dumps({"summary": summary.to_dict(orient="records"), "metrics": metrics,
                    "instrument": instrument.id, "hosts": [h.product_id for h in harness.hosts]}, indent=2),
        encoding="utf-8",
    )
    log.info(metrics["verdict"])
    return {"summary": summary, "detail": detail, "metrics": metrics, "verdict": metrics["verdict"]}


def _plot(cfg: Config, summary: pd.DataFrame, detail: pd.DataFrame) -> None:
    colour = {"positive": INK, "negative": TRUST}
    with style():
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
        ax = axes[0]
        for polarity, group in summary.groupby("polarity"):
            group = group.sort_values("true_rate")
            ax.errorbar(group["true_rate"], group["delta_mean"], yerr=group["delta_std"], marker="o", ms=5,
                        lw=1.8, capsize=3, color=colour[polarity], label=f"{polarity} injection")
        ax.axhline(0, color=GRID, lw=1, ls="--")
        ax.set_xlabel("true injection rate")
        ax.set_ylabel("Δ  (manipulation index)")
        ax.set_title("Δ tracks the injection rate")
        ax.legend()

        ax = axes[1]
        positive = summary[summary["polarity"] == "positive"].sort_values("true_rate")
        ax.plot(positive["true_rate"], positive["naive_mean"], marker="o", ms=5, lw=1.8, color=MUTED, label="$S_{naive}$")
        ax.plot(positive["true_rate"], positive["trust_mean"], marker="o", ms=5, lw=1.8, color=INK, label="$S_{trust}$")
        ax.fill_between(positive["true_rate"], positive["trust_mean"], positive["naive_mean"], color=SIGNAL,
                        alpha=0.18, label="inflation from distrusted reviews")
        ax.set_xlabel("true injection rate")
        ax.set_ylabel("sentiment")
        ax.set_title("Naive inflates; trust-weighted holds")
        ax.legend()

        ax = axes[2]
        top = float(summary["true_rate"].max())
        ax.plot([0, top], [0, top], color=GRID, lw=1, ls="--", label="perfect recovery")
        for polarity, group in summary.groupby("polarity"):
            group = group.sort_values("true_rate")
            base = float(group["exposure_mean"].iloc[0])
            ax.errorbar(group["true_rate"], group["exposure_mean"] - base, yerr=group["exposure_std"], marker="o",
                        ms=5, lw=1.8, capsize=3, color=colour[polarity], label=f"E − E₀, {polarity}")
        ax.set_xlabel("true injection rate")
        ax.set_ylabel("exposure above its 0% baseline")
        ax.set_title("Exposure against the known rate")
        ax.legend()
        save(fig, artifacts.figure(cfg, "contamination_curve.png"))

    with style():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.0))
        pos = detail[(detail["polarity"] == "positive") & (detail["true_rate"] > 0)]
        grouped = pos.groupby("true_rate")[["mean_w_injected", "mean_w_real"]].mean()
        x = np.arange(len(grouped))
        ax.bar(x - 0.2, grouped["mean_w_real"], width=0.4, color=INK, label="real reviews")
        ax.bar(x + 0.2, grouped["mean_w_injected"], width=0.4, color=SIGNAL, label="injected")
        ax.set_xticks(x, [f"{r:.0%}" for r in grouped.index])
        ax.set_xlabel("injection rate")
        ax.set_ylabel("mean credibility weight  w")
        ax.set_title("The mechanism: injected reviews lose weight")
        ax.legend()
        save(fig, artifacts.figure(cfg, "contamination_weights.png"))


def _write_table(cfg: Config, summary: pd.DataFrame, metrics: dict, harness: ContaminationHarness,
                 instrument: Instrument) -> None:
    ref = instrument.meta["reference"]
    lines = [
        "# Controlled contamination results",
        "",
        f"{len(harness.hosts)} host products from **{ref['display_name']}** that the instrument "
        f"(`{instrument.id}`) never trained on, {len(harness.base):,} real reviews between them; "
        f"{len(cfg.contamination.seeds)} seeds per rate; both polarities. Injected text is "
        "machine-generated (Salminen et al., CC BY 4.0) from a pool the text branch never saw. "
        "Values are means over seeds and hosts; ± is the standard deviation. Nothing is refitted "
        "on a contaminated corpus.",
        "",
    ]
    for polarity in ("positive", "negative"):
        group = summary[summary["polarity"] == polarity].sort_values("true_rate")
        if group.empty:
            continue
        lines += [
            f"## {'Positive injection (promotional inflation)' if polarity == 'positive' else 'Negative injection (review bombing)'}",
            "",
            "| True rate | Δ | S_naive | S_trust | E | w̄ injected | w̄ real |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for _, r in group.iterrows():
            w_inj = "—" if pd.isna(r["w_injected"]) else f"{r['w_injected']:.3f}"
            lines.append(
                f"| {r['true_rate']:.0%} | **{r['delta_mean']:+.4f}** ± {r['delta_std']:.4f} | {r['naive_mean']:+.4f} "
                f"| {r['trust_mean']:+.4f} | {r['exposure_mean']:.4f} ± {r['exposure_std']:.4f} | {w_inj} | {r['w_real']:.3f} |"
            )
        m = metrics[polarity]
        lines += [
            "",
            f"- Monotonic in the expected direction: **{m['monotonic']}**",
            f"- Correlation between rate and Δ: **r = {m['correlation']:+.4f}**",
            f"- Δ at 0%: {m['delta_at_zero']:+.4f}: the hosts' own baseline, false alarms plus any real "
            "manipulation they already carried",
            f"- Recovery error, MAE(E − E₀, rate): {m['exposure_mae_centred']:.4f}",
            "",
        ]
    lines += [
        "## Verdict",
        "",
        f"**{metrics['verdict']}**",
        "",
        "## Reading it",
        "",
        "Δ is in sentiment units: the gap between the visible average and what the credible reviews "
        "say. A rate is a fraction, so recovery is measured on E, the share of the corpus the model "
        "declines to trust, above its 0% baseline.",
        "",
        "Injected campaigns follow `config/config.yaml` → `injection`: rings of new accounts posting "
        "rewordings in a burst, lone shills, and established host reviewers paid to post. Their text "
        "is drawn to match the host corpus's own length distribution, so the curve cannot be "
        "recovering a length signature left by the generator: a length-only detector scores PR-AUC "
        "0.104 against a 0.080 base rate. What the curve shows is recovery of *this* injection. It "
        "supports, but does not by itself prove, sensitivity to real manipulation of the same kinds.",
        "",
        "Figures: `reports/figures/contamination_curve.png`, `reports/figures/contamination_weights.png`.",
        "",
    ]
    artifacts.table(cfg, "contamination_results.md").write_text("\n".join(lines), encoding="utf-8")

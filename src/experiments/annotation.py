"""Manual annotation sample and guideline (BUILD_SPEC §8.3).

Draws a stratified sample from a finished run for human review, and writes the
guideline that has to sit beside it for the exercise to mean anything.

The sample is stratified across credibility bands rather than drawn at random,
because a random draw from a corpus that is mostly genuine gives an annotator
almost nothing to disagree about. Stratification is recorded in the sheet so the
results can be reweighted back to the corpus distribution.

There is no ground truth here, which is the point: these are real reviews and
nobody knows which are authentic. What the exercise measures is whether careful
human readers agree with each other, and with the model, on real data.
:func:`agreement` reports Cohen's kappa once two annotators have filled it in.
Low agreement is a **finding**, not a failure: it demonstrates that human
judgement on this task is itself unreliable, which is the argument for a
calibrated automated system rather than against one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import artifacts
from src.config import Config
from src.logging_conf import get_logger

log = get_logger(__name__)

N_STRATA = 10
SHEET_NAME = "manual_annotations.csv"
GUIDELINE_NAME = "ANNOTATION_GUIDELINE.md"


def build_sample(cfg: Config, *, run_id: str | None = None, n: int = 400, seed: int | None = None) -> Path:
    """Draw the stratified sample from a run and write the sheet and guideline."""
    from src.runs.store import RunStore

    store = RunStore.for_config(cfg)
    if run_id is None:
        done = store.list(status="done")
        if not done:
            raise ValueError("no finished runs to sample from; run `python -m src.cli audit <dataset>` first")
        run_id = done[0].run_id
    record = store.get(run_id)
    scored = pd.read_parquet(artifacts.run_dir(cfg, run_id) / "scored.parquet")
    rng = np.random.default_rng(cfg.seed if seed is None else seed)

    scored = scored.assign(
        stratum=pd.cut(scored["w"], bins=np.linspace(0, 1, N_STRATA + 1), labels=False, include_lowest=True)
    )
    per_stratum = max(n // N_STRATA, 1)
    picks = [
        group.sample(n=min(per_stratum, len(group)), random_state=int(rng.integers(0, 2**31 - 1)))
        for _, group in scored.groupby("stratum")
    ]
    sample = pd.concat(picks, ignore_index=True)
    if len(sample) < n:
        remainder = scored[~scored["review_id"].isin(sample["review_id"])]
        extra = min(n - len(sample), len(remainder))
        if extra:
            sample = pd.concat([sample, remainder.sample(n=extra, random_state=cfg.seed)], ignore_index=True)
    sample = sample.sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)

    sheet = pd.DataFrame(
        {
            "annotation_id": [f"A{i:04d}" for i in range(len(sample))],
            # Pseudonymised so an annotator cannot look anything up, and so
            # nothing identifying appears in a reported table (§12.6).
            "review_ref": _pseudonymise(sample["review_id"]),
            "product_ref": _pseudonymise(sample["product_id"]),
            "rating": sample["rating"],
            "title": sample["title"],
            "body": sample["body"],
            "verified_purchase": sample["verified_purchase"],
            "stratum": sample["stratum"],
            # Blank columns for the annotators.
            "annotator_1_suspect": "",
            "annotator_1_confidence": "",
            "annotator_1_reason": "",
            "annotator_2_suspect": "",
            "annotator_2_confidence": "",
            "annotator_2_reason": "",
            # Held back from the annotator's view; used only in the analysis.
            "_model_weight": sample["w"].round(4),
        }
    )

    cfg.paths.external.mkdir(parents=True, exist_ok=True)
    path = cfg.paths.external / SHEET_NAME
    sheet.to_csv(path, index=False)
    _write_guideline(
        cfg.paths.external / GUIDELINE_NAME,
        len(sheet),
        dataset=(record.summary or {}).get("dataset", record.dataset_id),
        run_id=run_id,
    )
    log.info("annotation: %d reviews across %d strata from %s -> %s", len(sheet), sheet["stratum"].nunique(), run_id, path)
    return path


def _pseudonymise(ids: pd.Series) -> pd.Series:
    """Stable pseudonyms. Guardrail §12.6: no real identifier in a reported table."""
    return "x" + pd.util.hash_pandas_object(ids.astype("string"), index=False).astype("string").str[-8:]


def agreement(path: Path) -> dict:
    """Cohen's kappa between the two annotator columns, plus model agreement."""
    from sklearn.metrics import cohen_kappa_score

    sheet = pd.read_csv(path)
    both = sheet.dropna(subset=["annotator_1_suspect", "annotator_2_suspect"])
    both = both[(both["annotator_1_suspect"] != "") & (both["annotator_2_suspect"] != "")]
    if both.empty:
        return {"n": 0, "note": "No doubly-annotated rows yet, so kappa cannot be computed."}

    a1 = both["annotator_1_suspect"].map(_to_binary)
    a2 = both["annotator_2_suspect"].map(_to_binary)
    out = {
        "n": int(len(both)),
        "cohens_kappa": float(cohen_kappa_score(a1, a2)),
        "raw_agreement": float((a1 == a2).mean()),
        "annotator_1_positive_rate": float(a1.mean()),
        "annotator_2_positive_rate": float(a2.mean()),
    }
    if "_model_weight" in both.columns:
        flagged = (both["_model_weight"] < 0.5).astype(int)
        out["kappa_model_vs_annotator_1"] = float(cohen_kappa_score(a1, flagged))
        out["kappa_model_vs_annotator_2"] = float(cohen_kappa_score(a2, flagged))
    return out


def _to_binary(value: object) -> int:
    return 1 if str(value).strip().lower() in {"1", "y", "yes", "true", "suspect", "suspicious"} else 0


def _write_guideline(path: Path, n: int, *, dataset: str, run_id: str) -> None:
    path.write_text(
        f"""# Annotation guideline: suspected review inauthenticity

{n} reviews drawn from **{dataset}** (run `{run_id}`), stratified across ten
credibility bands so both ends of the scale are represented. Most reviews in any
real corpus are ordinary, so a random sample would give you almost nothing to
judge.

These are real reviews. **Nobody knows which of them are authentic** — there is
no answer key, and this exercise is not marked against one.

## What you are being asked

For each review, record whether you would **suspect** it of being inauthentic —
paid, incentivised, fabricated, or machine-generated — based only on what you can
see: the rating, the title, the body, and whether the purchase was verified.

You cannot see the reviewer's history or the model's score. That is deliberate.
We are measuring what a careful reader can tell from the text alone, which is the
standard a shopper on a product page is held to.

## Columns to fill

| Column | Values |
| --- | --- |
| `annotator_N_suspect` | `yes` or `no` |
| `annotator_N_confidence` | `low`, `medium`, `high` |
| `annotator_N_reason` | a short phrase: what made you decide |

Leave a row blank rather than guessing when you genuinely cannot tell. A blank is
data; a coin flip is noise.

## Signals that often accompany inauthentic reviews

- Generic praise with no specifics: no measurements, durations, model numbers, or
  situations of use.
- Marketing register — "highly recommend", "exceeded expectations", "must buy" —
  rather than how a person talks about a thing they own.
- Uniformity: every sentence the same length, no digressions, no typos.
- Mismatch between rating and text: five stars attached to a lukewarm or
  complaining body, or one star on glowing copy.
- Text that reads as answering a prompt rather than recalling an experience.

## Signals that are **not** evidence on their own

- Enthusiasm. Plenty of people genuinely love what they bought.
- Brevity. "Works fine, no complaints" is a normal review.
- Poor spelling or grammar. If anything, fabricated copy is usually cleaner.
- Five stars. Most genuine reviews are five stars: that is the J-curve, not fraud.

## Two things to keep in mind

**You are recording a suspicion, not a finding.** Nothing here establishes that a
review is fake or that any person acted dishonestly. The column is called
`suspect` for that reason.

**Disagreement is a result.** If the two annotators diverge, that is reported as
Cohen's kappa and discussed, not smoothed over. Low agreement would demonstrate
that human judgement on this task is unreliable, which is precisely the argument
for a calibrated automated system, and one of the more interesting things this
project can show.

## After annotation

    python -c "from pathlib import Path; from src.experiments.annotation import agreement; \\
               print(agreement(Path('data/external/manual_annotations.csv')))"

The `_model_weight` column is held back from the annotator's view and used only
in that analysis.
""",
        encoding="utf-8",
    )

"""Token-surprisal scoring with `distilgpt2` (BUILD_SPEC §7.2.1).

Two numbers per review, both computed from the same forward pass:

``ling_perplexity``
    Mean token negative log-likelihood.

``ling_burstiness``
    Std dev of token NLL ÷ mean NLL. Human writing lurches between the
    predictable and the surprising; sampled LLM text is abnormally smooth, so
    low burstiness is the tell. This is the cheaper half of the DetectGPT idea
    and it survives paraphrasing better than perplexity alone.

This is the slowest thing in the project, so results are cached to parquet,
only unseen text is ever scored, and the cache is saved every
``SAVE_EVERY`` texts so an interrupted run keeps what it finished. Batches are
length-bucketed, which removes most of the padding waste.

The cache key is a hash of the **body text**, not the ``review_id``. Perplexity
is a pure function of the text, so keying it by identity would score identical
bodies twice and would throw the whole cache away whenever ids are reassigned.
Because the key is the text alone, one cache serves every corpus.

There is no fallback model. Scores from two language models are on different
scales, and a cache that silently mixed them would hand the credibility model
numbers it was never trained on. If the configured model cannot load, scoring
fails and says so.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src import artifacts, cancellation
from src.compat import HAS_TORCH, HAS_TRANSFORMERS
from src.config import Config
from src.features.base import content_hash
from src.logging_conf import get_logger, timed

log = get_logger(__name__)

COLUMNS = ["ling_perplexity", "ling_burstiness"]
#: Texts scored between saves and progress reports. At about 20 a second on a
#: CPU that is a report every minute or two, and an interruption loses at most
#: that much. It was 20,000 — a quarter of an hour between reports, which on a
#: large run looked exactly like a hang.
SAVE_EVERY = 2_000


def available() -> bool:
    return HAS_TORCH and HAS_TRANSFORMERS


class PerplexityScorer:
    """Wraps a causal LM and returns per-document NLL mean and dispersion."""

    def __init__(self, model_id: str, max_tokens: int = 256) -> None:
        if not available():  # pragma: no cover
            raise RuntimeError("torch and transformers are required for perplexity scoring")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.model_id = model_id

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device).eval()
        if self.device == "cpu":
            # torch defaults to physical cores; the vocabulary projection that
            # dominates here still gains from the hyperthreads.
            torch.set_num_threads(os.cpu_count() or 4)
        log.info("perplexity: %s on %s", self.model_id, self.device)

    def score(self, texts: list[str], batch_size: int = 32) -> tuple[np.ndarray, np.ndarray]:
        """Return (mean NLL, NLL std) per document, in the input order."""
        n = len(texts)
        mean_nll = np.full(n, np.nan)
        std_nll = np.full(n, np.nan)
        if n == 0:
            return mean_nll, std_nll

        # Length-bucketing: batching similar lengths together removes most of
        # the padding, which is the bulk of the wasted compute here.
        order = np.argsort([len(t) for t in texts])

        torch = self.torch
        done = 0
        for start in range(0, n, batch_size):
            cancellation.check()
            idx = order[start : start + batch_size]
            chunk = [texts[i] if texts[i].strip() else " " for i in idx]
            enc = self.tokenizer(
                chunk,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_tokens,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                logits = self.model(**enc).logits

                # Shift so position t predicts token t+1.
                shift_logits = logits[:, :-1, :]
                shift_labels = enc["input_ids"][:, 1:]
                shift_mask = enc["attention_mask"][:, 1:].bool()

                # cross_entropy rather than log_softmax + gather. The explicit
                # version allocates a second (batch, seq, vocab) tensor — at
                # batch 32 and length 256 that is 1.6 GB of float32 for the
                # logits and another 1.6 GB for the log-probabilities, which
                # dominates both the memory and the runtime. The fused kernel
                # returns one value per token and never materialises the rest.
                token_nll = torch.nn.functional.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)).float(),
                    shift_labels.reshape(-1),
                    reduction="none",
                ).view(shift_labels.shape)
                del logits, shift_logits

            token_nll = token_nll.masked_fill(~shift_mask, float("nan"))

            counts = shift_mask.sum(dim=1)
            for row, (i, count) in enumerate(zip(idx, counts.tolist())):
                if count < 2:
                    # One-token documents have no dispersion to measure.
                    mean_nll[i] = float(token_nll[row, :1].nanmean()) if count else np.nan
                    std_nll[i] = 0.0
                    continue
                vals = token_nll[row, :count]
                mean_nll[i] = float(vals.mean())
                std_nll[i] = float(vals.std(unbiased=False))

            done += len(idx)
            if done % (batch_size * 20) == 0:
                log.info("perplexity: %d/%d scored (%.0f%%)", done, n, 100 * done / n)

        return mean_nll, std_nll


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------


KEY = "text_key"


def text_keys(bodies: pd.Series) -> pd.Series:
    """Cache keys for a column of bodies. The rule itself lives in `base`."""
    return bodies.astype("string").fillna("").map(content_hash)


def load_cache(cfg: Config) -> pd.DataFrame:
    path = artifacts.perplexity_cache(cfg)
    if not path.exists():
        return pd.DataFrame(columns=[KEY, *COLUMNS]).set_index(KEY)
    cache = pd.read_parquet(path)
    if KEY not in cache.columns:  # pragma: no cover - migrating an older cache
        log.warning("perplexity: cache predates content-hash keys; discarding it")
        return pd.DataFrame(columns=[KEY, *COLUMNS]).set_index(KEY)
    return cache.set_index(KEY)


def save_cache(cfg: Config, cache: pd.DataFrame) -> Path:
    path = artifacts.perplexity_cache(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache.reset_index().to_parquet(path, index=False)
    return path


def build_cache(
    cfg: Config,
    df: pd.DataFrame,
    batch_size: int | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> pd.DataFrame:
    """Score any text not already cached and persist the result.

    Returns the full cache indexed by the body's content hash.
    """
    cache = load_cache(cfg)
    keys = text_keys(df["body"])
    wanted = pd.DataFrame({KEY: keys.to_numpy(), "body": df["body"].to_numpy()}).drop_duplicates(KEY)
    todo = wanted[~wanted[KEY].isin(cache.index)]

    if todo.empty:
        log.info("perplexity: cache hit for all %d reviews (%d distinct texts)", len(df), len(wanted))
        return cache

    log.info("perplexity: %d distinct texts to score, %d already cached", len(todo), len(wanted) - len(todo))
    scorer = PerplexityScorer(cfg.models.perplexity_model, max_tokens=cfg.features.perplexity_max_tokens)

    for start in range(0, len(todo), SAVE_EVERY):
        chunk = todo.iloc[start : start + SAVE_EVERY]
        if progress:
            progress(start / len(todo), f"scoring token surprisal ({start:,} of {len(todo):,} texts)")
        # After reporting, before the work: a stop loses nothing already saved.
        cancellation.check()
        with timed(log, "perplexity scoring") as meta:
            mean_nll, std_nll = scorer.score(
                chunk["body"].astype("string").fillna("").tolist(),
                batch_size=batch_size or cfg.features.perplexity_batch_size,
            )
            meta["n"] = len(chunk)
        fresh = pd.DataFrame(
            {
                KEY: chunk[KEY].to_numpy(),
                "ling_perplexity": mean_nll,
                # Coefficient of variation of token surprisal, guarded against
                # the degenerate mean-zero case rather than emitting an inf.
                "ling_burstiness": np.where(
                    np.isfinite(mean_nll) & (np.abs(mean_nll) > 1e-9),
                    std_nll / np.maximum(mean_nll, 1e-9),
                    np.nan,
                ),
            }
        ).set_index(KEY)
        # concat against an empty frame drops dtypes (and warns), so skip it.
        cache = fresh if cache.empty else pd.concat([cache, fresh])
        cache = cache[~cache.index.duplicated(keep="last")]
        save_cache(cfg, cache)

    log.info("perplexity: cache now holds %d distinct texts", len(cache))
    return cache


def lookup(cache: pd.DataFrame, bodies: pd.Series) -> pd.DataFrame:
    """Align the cache to `bodies`, leaving misses as NaN for imputation."""
    if cache.empty:
        return pd.DataFrame({c: np.nan for c in COLUMNS}, index=range(len(bodies)))
    out = cache.reindex(pd.Index(text_keys(bodies).to_numpy(), name=KEY))[COLUMNS]
    return out.reset_index(drop=True)

"""Logging setup.

One configuration for the CLI, the pipeline and the API so that a run leaves a
single readable trail. Timing helpers live here too, because BUILD_SPEC §10
Phase 5 asks for a documented time budget on feature extraction.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

_CONFIGURED = False

_LEVEL_COLOURS = {
    "DEBUG": "\x1b[38;5;245m",
    "INFO": "\x1b[38;5;39m",
    "WARNING": "\x1b[38;5;214m",
    "ERROR": "\x1b[38;5;203m",
    "CRITICAL": "\x1b[38;5;199m",
}
_RESET = "\x1b[0m"


class _Formatter(logging.Formatter):
    def __init__(self, colour: bool) -> None:
        super().__init__("%(asctime)s %(levelname)-7s %(name)-28s %(message)s", "%H:%M:%S")
        self.colour = colour

    def format(self, record: logging.LogRecord) -> str:
        out = super().format(record)
        if self.colour:
            c = _LEVEL_COLOURS.get(record.levelname)
            if c:
                out = out.replace(record.levelname, f"{c}{record.levelname}{_RESET}", 1)
        return out


def setup_logging(level: str | int = "INFO", logfile: Path | None = None) -> None:
    """Configure the root logger. Safe to call repeatedly."""
    global _CONFIGURED
    root = logging.getLogger()
    root.setLevel(level)

    if _CONFIGURED:
        return

    colour = sys.stderr.isatty() and os.environ.get("NO_COLOR") is None
    stream = logging.StreamHandler(sys.stderr)
    stream.setFormatter(_Formatter(colour))
    root.addHandler(stream)

    if logfile is not None:
        logfile.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(_Formatter(colour=False))
        root.addHandler(fh)

    # These libraries are chatty at INFO and say nothing we need.
    for noisy in (
        "matplotlib",
        "urllib3",
        "filelock",
        "sentence_transformers",
        "transformers",
        "httpx",
        "numexpr",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    setup_logging()
    return logging.getLogger(name)


@contextmanager
def timed(logger: logging.Logger, label: str, level: int = logging.INFO) -> Iterator[dict]:
    """Time a block and log the elapsed seconds.

    Yields a dict the caller can annotate; the annotation is appended to the log
    line. Used to build the feature-extraction time budget table.
    """
    meta: dict = {}
    t0 = time.perf_counter()
    try:
        yield meta
    finally:
        dt = time.perf_counter() - t0
        meta["elapsed_s"] = dt
        extra = " ".join(f"{k}={v}" for k, v in meta.items() if k != "elapsed_s")
        logger.log(level, "%s finished in %.2fs %s", label, dt, extra)

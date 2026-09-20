"""Shared figure style.

Report figures and the dashboard should look like the same instrument. That
means a cool neutral ground, ink-on-paper contrast, and one signal colour —
:data:`SIGNAL` — reserved exclusively for credibility loss, so that seeing it
anywhere in the project means the same thing.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#16191d"
MUTED = "#6b7280"
GRID = "#d8dce2"
PAPER = "#fbfcfd"
#: Reserved for credibility loss. Never use it for anything else.
SIGNAL = "#c8322a"
#: Caution: a caveat about the measurement rather than a finding about reviews
#: (incomparable columns, missing evidence). The UI's ``--color-alert``.
ALERT = "#8a5a06"
TRUST = "#0f6b8c"

RC = {
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 9,
    "axes.titlesize": 11,
    "axes.titleweight": "600",
    "axes.labelsize": 9,
    "legend.frameon": False,
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
}


@contextmanager
def style() -> Iterator[None]:
    with plt.rc_context(RC):
        yield


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path

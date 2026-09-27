"""Cooperative cancellation for long-running work.

An analysis runs on a worker thread, and a thread cannot be stopped from
outside without leaving the run store and the feature caches half-written. So
the loops that take real time — embedding, surprisal scoring, part-of-speech
tagging, each feature family — call :func:`check` between units of work, and a
cancelled run stops at the next one.

Before this existed, stopping the server stopped the web server and nothing
else: the worker kept computing with nobody listening, and Python would not
exit until it had finished, which on 50,000 reviews was over an hour.

Outside a run no token is bound and :func:`check` does nothing, so the CLI,
the experiments and the tests are never interrupted by it. A token is bound
per thread: cancelling one run never stops work on another thread.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

#: Why a run was stopped. A user cancel ends the run; a shutdown leaves it to
#: resume on the next start.
USER = "user"
SHUTDOWN = "shutdown"


class Cancelled(Exception):
    """Raised at a checkpoint once the running work has been asked to stop."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class Token:
    """A stop request that the running work polls for."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self.reason: str | None = None

    def cancel(self, reason: str = USER) -> None:
        # The first reason wins: a user cancel is not downgraded to a resumable
        # interruption by a shutdown arriving a moment later.
        if not self._event.is_set():
            self.reason = reason
            self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


_current: ContextVar[Token | None] = ContextVar("trustlens_cancellation", default=None)


@contextmanager
def bound(token: Token) -> Iterator[Token]:
    """Make `token` the one :func:`check` consults, for this thread only."""
    reset = _current.set(token)
    try:
        yield token
    finally:
        _current.reset(reset)


def check() -> None:
    """Raise :class:`Cancelled` if the current work has been asked to stop."""
    token = _current.get()
    if token is not None and token.cancelled:
        raise Cancelled(token.reason or USER)

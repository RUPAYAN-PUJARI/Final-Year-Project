"""HTTP client with typed failures, bounded retries and redirect safety.

Written to be testable without a network. The client talks to a
:class:`Transport`, and the default one wraps ``requests``; tests inject a
transport that replays snapshots, so every behaviour below — backoff,
``Retry-After``, redirect caps, loop detection — is asserted offline.

Two decisions worth stating:

* **Failures are typed.** A 404 and a 503 are different problems with different
  correct responses, and a caller that has to inspect ``.status_code`` on a
  generic error will eventually get it wrong. Each maps to its own exception.
* **Retries are bounded and never silent.** Three attempts, exponential backoff,
  ``Retry-After`` honoured when the server sends one. When they are exhausted
  the client raises rather than returning partial data — a half-scraped page
  that looks like a whole one is worse than an error.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Protocol
from urllib.parse import urljoin, urlparse

DEFAULT_TIMEOUT = 20.0
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_MAX_REDIRECTS = 5
DEFAULT_BACKOFF = 0.5

RETRYABLE_STATUSES = {429, 500, 502, 503, 504}


# ---------------------------------------------------------------------------
# Typed failures
# ---------------------------------------------------------------------------


class HttpError(Exception):
    """Base for every failure this client raises."""

    def __init__(self, message: str, *, url: str = "", status: int | None = None) -> None:
        super().__init__(message)
        self.url = url
        self.status = status


class NotFound(HttpError):
    """404 — the resource is not there. Retrying will not help."""


class ServerError(HttpError):
    """5xx — the far side is broken. Retried, then surfaced."""


class RateLimited(HttpError):
    """429 — we are going too fast.

    Carries ``retry_after`` when the server told us how long to wait, so a
    caller can decide to back off rather than guess.
    """

    def __init__(self, message: str, *, url: str = "", retry_after: float | None = None) -> None:
        super().__init__(message, url=url, status=429)
        self.retry_after = retry_after


class ClientError(HttpError):
    """Other 4xx."""


class Timeout(HttpError):
    """The request exceeded the configured timeout."""


class TooManyRedirects(HttpError):
    """The redirect chain ran past the cap without terminating."""


class RedirectLoop(TooManyRedirects):
    """A redirect chain revisited a URL.

    Distinct from :class:`TooManyRedirects` because a loop is a definite
    property of the link graph — a longer cap will never fix it — whereas a long
    chain might legitimately just need more hops.
    """


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


@dataclass
class Response:
    """One HTTP response, reduced to what this project actually uses."""

    url: str
    status: int
    text: str = ""
    headers: dict[str, str] = field(default_factory=dict)

    def header(self, name: str) -> str | None:
        """Case-insensitive header lookup — real servers vary the casing."""
        lowered = name.lower()
        for key, value in self.headers.items():
            if key.lower() == lowered:
                return value
        return None

    def json(self):
        import json

        return json.loads(self.text)

    @property
    def is_redirect(self) -> bool:
        return 300 <= self.status < 400 and self.header("Location") is not None


class Transport(Protocol):
    """Anything that can perform a single request without following redirects."""

    def send(self, url: str, *, timeout: float) -> Response: ...


class RequestsTransport:
    """Default transport. The only place this module opens a socket."""

    def __init__(self, user_agent: str, session=None) -> None:
        import requests

        self._requests = requests
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent})

    def send(self, url: str, *, timeout: float) -> Response:
        try:
            # Redirects are followed by the client, not here, so that the cap
            # and the loop detector can see every hop.
            raw = self.session.get(url, timeout=timeout, allow_redirects=False)
        except self._requests.Timeout as exc:
            raise Timeout(f"{url} timed out after {timeout}s", url=url) from exc
        except self._requests.RequestException as exc:
            raise HttpError(f"{url}: {type(exc).__name__}: {exc}", url=url) from exc
        return Response(
            url=url, status=raw.status_code, text=raw.text, headers=dict(raw.headers)
        )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


def parse_retry_after(value: str | None) -> float | None:
    """`Retry-After` as seconds. Only the delta form; HTTP dates are ignored."""
    if not value:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


class HttpClient:
    """Bounded retries, typed failures, redirect safety."""

    def __init__(
        self,
        transport: Transport,
        *,
        timeout: float = DEFAULT_TIMEOUT,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        max_redirects: int = DEFAULT_MAX_REDIRECTS,
        backoff: float = DEFAULT_BACKOFF,
        sleep: Callable[[float], None] = time.sleep,
        max_retry_after: float = 60.0,
    ) -> None:
        self.transport = transport
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.max_redirects = max_redirects
        self.backoff = backoff
        # Injected so tests assert the schedule without waiting for it.
        self._sleep = sleep
        self.max_retry_after = max_retry_after
        #: Delays actually slept, in order. Inspected by tests and useful in logs.
        self.waits: list[float] = []

    # -- public -----------------------------------------------------------

    def get(self, url: str) -> Response:
        """Fetch `url`, following redirects safely and retrying what is retryable."""
        seen: list[str] = []
        current = url

        for _ in range(self.max_redirects + 1):
            response = self._get_with_retries(current)
            if not response.is_redirect:
                return response

            seen.append(_canonical(current))
            target = urljoin(current, response.header("Location") or "")
            if _canonical(target) in seen:
                raise RedirectLoop(
                    f"redirect loop: {' -> '.join(seen[-4:])} -> {target}",
                    url=url,
                    status=response.status,
                )
            current = target

        raise TooManyRedirects(
            f"more than {self.max_redirects} redirects starting at {url}", url=url
        )

    def get_json(self, url: str):
        return self.get(url).json()

    # -- internals --------------------------------------------------------

    def _get_with_retries(self, url: str) -> Response:
        last: HttpError | None = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.transport.send(url, timeout=self.timeout)
            except Timeout as exc:
                last = exc
                if attempt < self.max_attempts:
                    self._wait(self._backoff_for(attempt))
                    continue
                raise
            except HttpError as exc:
                last = exc
                if attempt < self.max_attempts:
                    self._wait(self._backoff_for(attempt))
                    continue
                raise

            if response.status < 400 or response.is_redirect:
                return response

            error = self._classify(response)
            if response.status not in RETRYABLE_STATUSES or attempt == self.max_attempts:
                raise error

            retry_after = getattr(error, "retry_after", None)
            self._wait(self._delay(attempt, retry_after))
            last = error

        # Only reachable if max_attempts < 1.
        raise last or HttpError(f"{url}: exhausted retries", url=url)

    def _classify(self, response: Response) -> HttpError:
        status = response.status
        if status == 404:
            return NotFound(f"{response.url}: not found", url=response.url, status=404)
        if status == 429:
            return RateLimited(
                f"{response.url}: rate limited",
                url=response.url,
                retry_after=parse_retry_after(response.header("Retry-After")),
            )
        if status >= 500:
            return ServerError(
                f"{response.url}: server error {status}", url=response.url, status=status
            )
        return ClientError(
            f"{response.url}: client error {status}", url=response.url, status=status
        )

    def _backoff_for(self, attempt: int) -> float:
        return self.backoff * (2 ** (attempt - 1))

    def _delay(self, attempt: int, retry_after: float | None) -> float:
        """The server's instruction wins over our schedule, within reason.

        Capped so a hostile or mistaken `Retry-After: 86400` cannot park the
        crawler for a day.
        """
        if retry_after is not None:
            return min(retry_after, self.max_retry_after)
        return self._backoff_for(attempt)

    def _wait(self, seconds: float) -> None:
        self.waits.append(seconds)
        self._sleep(seconds)


def _canonical(url: str) -> str:
    """Normalise for loop detection: scheme and host case, and trailing slash."""
    parsed = urlparse(url)
    path = parsed.path.rstrip("/") or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}{query}"

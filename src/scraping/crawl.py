"""Pagination and link crawling, both of which must terminate.

Every loop here is bounded twice: by its natural stop condition, and by a hard
cap. The natural condition is the one that should fire; the cap is there for
when the page lies. A `rel="next"` that points at itself, an API whose
``hasMore`` is always true, a link graph with a cycle — each of those turns an
unbounded pager into an infinite request loop against somebody's server, and
the first sign of it is usually a rate-limit ban.

:class:`CrawlResult` therefore reports *why* a walk stopped, not just what it
collected. "Finished" and "hit the cap" are very different outcomes and a caller
that cannot tell them apart will silently report partial data as complete.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterable
from urllib.parse import parse_qs, urlencode, urljoin, urlparse, urlunparse

from src.scraping.extract import soup_of
from src.scraping.http import HttpClient, HttpError, NotFound, _canonical

DEFAULT_MAX_PAGES = 50


class StopReason(str, Enum):
    EXHAUSTED = "exhausted"          # the source said there is no more
    MAX_PAGES = "max_pages"          # our cap tripped first
    NO_PROGRESS = "no_progress"      # a page produced nothing new
    ERROR = "error"                  # the walk aborted


@dataclass
class CrawlResult:
    items: list[Any] = field(default_factory=list)
    pages_fetched: int = 0
    stop_reason: StopReason = StopReason.EXHAUSTED
    visited: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """True only when the source ran out, not when our cap did."""
        return self.stop_reason == StopReason.EXHAUSTED


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------


class Paginator:
    """Walks a paginated listing and stops.

    `extract` turns one page's body into items. `next_url` decides where to go
    next and returns None to finish. Both are supplied by the caller so the same
    termination logic covers numbered pages, offset/limit and JSON APIs.
    """

    def __init__(
        self,
        client: HttpClient,
        *,
        max_pages: int = DEFAULT_MAX_PAGES,
        key: Callable[[Any], Any] | None = None,
    ) -> None:
        self.client = client
        self.max_pages = max_pages
        # Identity for de-duplication. Pages overlap more often than you expect.
        self.key = key or (lambda item: item)

    def walk(
        self,
        start_url: str,
        extract: Callable[[Any, str], list[Any]],
        next_url: Callable[[Any, str, int], str | None],
        *,
        json_mode: bool = False,
    ) -> CrawlResult:
        result = CrawlResult()
        seen_keys: set[Any] = set()
        seen_urls: set[str] = set()
        url: str | None = start_url

        while url is not None:
            if result.pages_fetched >= self.max_pages:
                result.stop_reason = StopReason.MAX_PAGES
                break

            canonical = _canonical(url)
            if canonical in seen_urls:
                # A self-referential `rel="next"`. Natural stop conditions do
                # not catch this; only the visited set does.
                result.stop_reason = StopReason.NO_PROGRESS
                break
            seen_urls.add(canonical)

            try:
                response = self.client.get(url)
            except NotFound:
                # Walking off the end of a numbered series is a normal finish,
                # not a failure.
                result.stop_reason = StopReason.EXHAUSTED
                break
            except HttpError as exc:
                result.errors.append(str(exc))
                result.stop_reason = StopReason.ERROR
                break

            result.pages_fetched += 1
            result.visited.append(url)

            payload = response.json() if json_mode else response.text
            added = 0
            for item in extract(payload, url):
                marker = self.key(item)
                if marker in seen_keys:
                    continue
                seen_keys.add(marker)
                result.items.append(item)
                added += 1

            following = next_url(payload, url, result.pages_fetched)
            if following is None:
                result.stop_reason = StopReason.EXHAUSTED
                break
            if added == 0:
                # The source claims more but gave us nothing new. Believing it
                # is how a pager spins forever.
                result.stop_reason = StopReason.NO_PROGRESS
                break

            url = urljoin(url, following)

        return result


# -- ready-made strategies --------------------------------------------------


def rel_next(payload: str, current_url: str, _page: int) -> str | None:
    """Follow `<link rel="next">` in the head — the declared next page."""
    link = soup_of(payload).select_one('link[rel="next"][href], a[rel="next"][href]')
    return link["href"] if link else None


def offset_next(step: int, param: str = "start") -> Callable[[Any, str, int], str | None]:
    """Advance an offset query parameter by a fixed step."""

    def advance(payload: Any, current_url: str, _page: int) -> str | None:
        parts = urlparse(current_url)
        query = parse_qs(parts.query)
        current = int(query.get(param, ["0"])[0])
        query[param] = [str(current + step)]
        return urlunparse(parts._replace(query=urlencode(query, doseq=True)))

    return advance


def json_offset_next(
    step: int, param: str = "offset", more_key: str = "hasMore"
) -> Callable[[Any, str, int], str | None]:
    """Advance a JSON API's offset while it reports more results.

    Trusts `hasMore` to stop, and the paginator's own no-progress check to stop
    anyway if the flag is wrong.
    """

    def advance(payload: Any, current_url: str, _page: int) -> str | None:
        if isinstance(payload, dict) and not payload.get(more_key):
            return None
        parts = urlparse(current_url)
        query = parse_qs(parts.query)
        current = int(query.get(param, ["0"])[0])
        query[param] = [str(current + step)]
        return urlunparse(parts._replace(query=urlencode(query, doseq=True)))

    return advance


def json_items(key: str = "items") -> Callable[[Any, str], list[Any]]:
    def extract(payload: Any, _url: str) -> list[Any]:
        return list(payload.get(key, [])) if isinstance(payload, dict) else []

    return extract


# ---------------------------------------------------------------------------
# Link crawling
# ---------------------------------------------------------------------------


class LinkCrawler:
    """Breadth-first crawl with a visited set and a page cap.

    Broken links are recorded and stepped over. One 404 in a link graph is
    normal; aborting the crawl because of it is not.
    """

    def __init__(
        self,
        client: HttpClient,
        *,
        max_pages: int = DEFAULT_MAX_PAGES,
        same_host_only: bool = True,
    ) -> None:
        self.client = client
        self.max_pages = max_pages
        self.same_host_only = same_host_only

    def crawl(self, start_url: str, link_filter: Callable[[str], bool] | None = None) -> CrawlResult:
        result = CrawlResult()
        visited: set[str] = set()
        queue: list[str] = [start_url]
        host = urlparse(start_url).netloc

        while queue:
            if result.pages_fetched >= self.max_pages:
                result.stop_reason = StopReason.MAX_PAGES
                break

            url = queue.pop(0)
            canonical = _canonical(url)
            if canonical in visited:
                continue
            visited.add(canonical)

            try:
                response = self.client.get(url)
            except HttpError as exc:
                # Logged and skipped: a link graph with a dead link is still
                # worth crawling.
                result.errors.append(f"{url}: {type(exc).__name__}: {exc}")
                continue

            result.pages_fetched += 1
            result.visited.append(url)
            result.items.append(response)

            for href in self._links(response.text, url):
                if self.same_host_only and urlparse(href).netloc != host:
                    continue
                if link_filter and not link_filter(href):
                    continue
                if _canonical(href) not in visited:
                    queue.append(href)

        return result

    @staticmethod
    def _links(html: str, base: str) -> Iterable[str]:
        seen: set[str] = set()
        for anchor in soup_of(html).select("a[href]"):
            href = urljoin(base, anchor["href"].strip())
            if href.startswith(("http://", "https://")) and href not in seen:
                seen.add(href)
                yield href

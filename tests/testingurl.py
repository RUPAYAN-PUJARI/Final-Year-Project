"""Offline replay of the testingurl.dev snapshots.

Every scraper test drives the real :class:`~src.scraping.http.HttpClient`
through :class:`ReplayTransport`, so retries, redirect following, loop
detection and cookie handling are exercised exactly as they would be against
the network — only the socket is replaced.

Refresh the snapshots with `python -m scripts.refresh_fixtures`.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from src.scraping.http import Response

BASE = "https://testingurl.dev"
FIXTURES = Path(__file__).parent / "fixtures" / "testingurl"


def available() -> bool:
    return FIXTURES.exists() and any(FIXTURES.glob("*.meta.json"))


def load(name: str) -> str:
    """One fixture body by name."""
    for suffix in ("html", "json"):
        path = FIXTURES / f"{name}.{suffix}"
        if path.exists():
            return path.read_text(encoding="utf-8")
    raise FileNotFoundError(f"no fixture body for {name!r} in {FIXTURES}")


def meta(name: str) -> dict:
    return json.loads((FIXTURES / f"{name}.meta.json").read_text(encoding="utf-8"))


def _canonical_path(url: str) -> str:
    """Compare on path+query only, so absolute and relative URLs both match."""
    parsed = urlparse(url)
    return urlunparse(("", "", parsed.path.rstrip("/") or "/", "", parsed.query, ""))


def _index() -> dict[str, str]:
    """path+query -> fixture name, built once from the captured metadata."""
    mapping: dict[str, str] = {}
    for meta_path in FIXTURES.glob("*.meta.json"):
        record = json.loads(meta_path.read_text(encoding="utf-8"))
        mapping[_canonical_path(record["url"])] = record["name"]
    return mapping


class ReplayTransport:
    """A transport that answers from snapshots instead of the network.

    Records every URL it was asked for, which is how the pagination and crawl
    tests assert *which* pages were walked and that none were walked twice.
    """

    def __init__(self, extra: dict[str, Response] | None = None) -> None:
        self.index = _index()
        #: Test-supplied overrides, keyed by path+query.
        self.extra = {_canonical_path(k): v for k, v in (extra or {}).items()}
        self.requested: list[str] = []

    def send(self, url: str, *, timeout: float = 20.0, cookie: str | None = None) -> Response:
        self.requested.append(url)
        key = _canonical_path(url)

        # The protected page is the one fixture whose response depends on
        # request state, so the transport has to model that: with a session
        # cookie it serves the captured authenticated page, without one the
        # captured redirect to the login form.
        if key == "/scraping/auth/dashboard":
            name = "auth_dashboard_authed" if cookie and "session=" in cookie else "auth_dashboard_anon"
            record = meta(name)
            return Response(
                url=url,
                status=record["status"],
                text=load(name) if record["bytes"] else "",
                headers=dict(record["headers"]),
            )

        if key in self.extra:
            recorded = self.extra[key]
            return Response(url=url, status=recorded.status,
                            text=recorded.text, headers=dict(recorded.headers))

        name = self.index.get(key)
        if name is None:
            # A 404 is the honest answer for a page we never captured, and it
            # keeps crawl tests realistic rather than blowing up on a KeyError.
            return Response(url=url, status=404, text="", headers={})

        record = meta(name)
        body = ""
        if record["bytes"]:
            try:
                body = load(name)
            except FileNotFoundError:
                body = ""
        return Response(
            url=url, status=record["status"], text=body, headers=dict(record["headers"])
        )

    def post(self, url: str, data: dict, *, timeout: float = 20.0,
             cookie: str | None = None) -> Response:
        """Only the sandbox's demo login is modelled."""
        self.requested.append(f"POST {url}")
        if data.get("username") == "demo" and data.get("password") == "demo":
            return Response(url=url, status=302,
                            headers={"Location": "/scraping/auth/dashboard",
                                     "Set-Cookie": "session=demo-session-token; Path=/"})
        return Response(url=url, status=401, text="bad credentials", headers={})


class SequenceTransport:
    """Replays a fixed list of responses, then repeats the last one.

    For behaviour a snapshot cannot express — a 429 that clears on retry, a
    timeout, a server that recovers — where the point is the *sequence*.
    """

    def __init__(self, responses: list[Response | Exception]) -> None:
        self.responses = list(responses)
        self.requested: list[str] = []

    def send(self, url: str, *, timeout: float = 20.0, cookie: str | None = None) -> Response:
        self.requested.append(url)
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return Response(url=url, status=item.status, text=item.text, headers=dict(item.headers))


def url(path: str) -> str:
    return f"{BASE}{path}"

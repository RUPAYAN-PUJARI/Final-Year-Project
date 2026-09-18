"""Cookie-backed session handling.

Scope, deliberately narrow: this exists so the **manual-import path** can hold a
session the user has themselves established on a site that permits it, and so
the behaviour is tested against a sandbox built for it rather than discovered
against a real retailer.

It is not sign-in automation, and it must not become that. Guardrail #1 stands:
this project does not log into real e-commerce sites. What is exercised here is
cookie persistence and expiry — the mechanics — using throwaway demo
credentials on a page whose entire purpose is to be logged into.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from http.cookies import SimpleCookie
from urllib.parse import urljoin

from src.scraping.http import HttpClient, Response, Transport


@dataclass
class CookieJar:
    """Just enough cookie handling for a session cookie.

    Not a general RFC 6265 implementation: no domain matching, no path scoping,
    no expiry parsing. A partial implementation that looked complete would be
    worse than an obviously small one.
    """

    cookies: dict[str, str] = field(default_factory=dict)

    def update_from(self, response: Response) -> None:
        header = response.header("Set-Cookie")
        if not header:
            return
        parsed = SimpleCookie()
        parsed.load(header)
        for key, morsel in parsed.items():
            # An empty value with Max-Age=0 is how a logout clears a cookie.
            if morsel.value == "" or morsel.get("max-age") == "0":
                self.cookies.pop(key, None)
            else:
                self.cookies[key] = morsel.value

    def header(self) -> str | None:
        if not self.cookies:
            return None
        return "; ".join(f"{k}={v}" for k, v in sorted(self.cookies.items()))

    def clear(self) -> None:
        self.cookies.clear()

    def __contains__(self, name: str) -> bool:
        return name in self.cookies


class SessionTransport:
    """Wraps a transport, attaching the jar's cookies and absorbing Set-Cookie."""

    def __init__(self, inner: Transport, jar: CookieJar) -> None:
        self.inner = inner
        self.jar = jar

    def send(self, url: str, *, timeout: float) -> Response:
        cookie = self.jar.header()
        response = (
            self.inner.send(url, timeout=timeout, cookie=cookie)  # type: ignore[call-arg]
            if _accepts_cookie(self.inner)
            else self.inner.send(url, timeout=timeout)
        )
        self.jar.update_from(response)
        return response

    def post(self, url: str, data: dict, *, timeout: float) -> Response:
        response = self.inner.post(url, data, timeout=timeout, cookie=self.jar.header())  # type: ignore[attr-defined]
        self.jar.update_from(response)
        return response


def _accepts_cookie(transport: object) -> bool:
    import inspect

    try:
        return "cookie" in inspect.signature(transport.send).parameters  # type: ignore[attr-defined]
    except (TypeError, ValueError):
        return False


class SessionClient:
    """Log in, hold the cookie across requests, log out."""

    def __init__(self, transport: Transport, *, base_url: str = "", **client_kwargs) -> None:
        self.jar = CookieJar()
        self.base_url = base_url
        self._transport = SessionTransport(transport, self.jar)
        self.client = HttpClient(self._transport, **client_kwargs)

    @property
    def authenticated(self) -> bool:
        return bool(self.jar.cookies)

    def _url(self, path: str) -> str:
        return urljoin(self.base_url, path) if self.base_url else path

    def login(self, path: str, username: str, password: str) -> Response:
        response = self._transport.post(
            self._url(path), {"username": username, "password": password}, timeout=self.client.timeout
        )
        return response

    def get(self, path: str) -> Response:
        return self.client.get(self._url(path))

    def logout(self, path: str) -> Response:
        response = self.client.get(self._url(path))
        # Belt and braces: honour an explicit clearing Set-Cookie, but also drop
        # the jar, because not every logout bothers to send one.
        self.jar.clear()
        return response

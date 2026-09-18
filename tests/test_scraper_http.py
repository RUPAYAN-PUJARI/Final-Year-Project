"""HTTP client semantics and session handling (task §5, §6).

Rate-limit behaviour is stateful, so it is covered twice. The offline tests
drive a scripted response sequence and assert the *mechanics* — how many
attempts, how long between them, whether `Retry-After` wins, what is raised when
the budget runs out. The `live` tests confirm the sandbox really does behave the
way the mocks assume, which is the part a fixture can never prove.

`live` is deselected by default. Run them with `pytest -m live`.
"""

from __future__ import annotations

import time

import pytest

from src.scraping.http import (
    ClientError,
    HttpClient,
    NotFound,
    RateLimited,
    Response,
    ServerError,
    Timeout,
    parse_retry_after,
)
from src.scraping.session import CookieJar, SessionClient
from tests import testingurl

offline = pytest.mark.skipif(
    not testingurl.available(),
    reason="testingurl fixtures missing; run `python -m scripts.refresh_fixtures`",
)


def ok(text: str = "{}") -> Response:
    return Response(url="", status=200, text=text)


def status(code: int, **headers: str) -> Response:
    return Response(url="", status=code, text="", headers=headers)


# ---------------------------------------------------------------------------
# §5 — status codes map to typed failures
# ---------------------------------------------------------------------------


@offline
class TestStatusMapping:
    @pytest.fixture
    def client(self) -> HttpClient:
        return HttpClient(testingurl.ReplayTransport(), sleep=lambda _: None)

    def test_404_raises_not_found(self, client: HttpClient) -> None:
        with pytest.raises(NotFound):
            client.get(testingurl.url("/http/status/404"))

    def test_500_raises_server_error(self, client: HttpClient) -> None:
        with pytest.raises(ServerError):
            client.get(testingurl.url("/http/status/500"))

    def test_503_raises_server_error(self, client: HttpClient) -> None:
        with pytest.raises(ServerError):
            client.get(testingurl.url("/http/status/503"))

    def test_200_returns_normally(self, client: HttpClient) -> None:
        assert client.get(testingurl.url("/http/status/200")).status == 200

    def test_404_is_not_retried(self) -> None:
        """Retrying a 404 wastes requests on a server that has already answered."""
        transport = testingurl.ReplayTransport()
        client = HttpClient(transport, sleep=lambda _: None)
        with pytest.raises(NotFound):
            client.get(testingurl.url("/http/status/404"))
        assert len(transport.requested) == 1

    def test_the_typed_errors_are_distinguishable(self) -> None:
        assert not issubclass(NotFound, ServerError)
        assert not issubclass(ClientError, ServerError)
        assert issubclass(RateLimited, Exception)


# ---------------------------------------------------------------------------
# §5 — retries and backoff
# ---------------------------------------------------------------------------


class TestRetryAndBackoff:
    def test_a_transient_500_is_retried_then_succeeds(self) -> None:
        transport = testingurl.SequenceTransport([status(500), status(500), ok('{"ok":true}')])
        client = HttpClient(transport, sleep=lambda _: None, backoff=0.1)

        assert client.get("https://x/y").status == 200
        assert len(transport.requested) == 3

    def test_gives_up_after_three_attempts(self) -> None:
        transport = testingurl.SequenceTransport([status(503)])
        client = HttpClient(transport, sleep=lambda _: None, max_attempts=3)

        with pytest.raises(ServerError):
            client.get("https://x/y")
        assert len(transport.requested) == 3, "exactly max_attempts, not more"

    def test_raises_rather_than_returning_partial_data(self) -> None:
        """The failure mode this guards: a caller that gets a Response back
        cannot tell a recovered request from an abandoned one."""
        transport = testingurl.SequenceTransport([status(500)])
        client = HttpClient(transport, sleep=lambda _: None)
        with pytest.raises(ServerError):
            client.get("https://x/y")

    def test_backoff_is_exponential(self) -> None:
        transport = testingurl.SequenceTransport([status(503)])
        client = HttpClient(transport, sleep=lambda _: None, backoff=0.5, max_attempts=4)

        with pytest.raises(ServerError):
            client.get("https://x/y")
        assert client.waits == [0.5, 1.0, 2.0]

    def test_429_is_retried(self) -> None:
        transport = testingurl.SequenceTransport([status(429), ok()])
        client = HttpClient(transport, sleep=lambda _: None)
        assert client.get("https://x/y").status == 200

    def test_429_that_never_clears_raises_rate_limited(self) -> None:
        transport = testingurl.SequenceTransport([status(429)])
        client = HttpClient(transport, sleep=lambda _: None, max_attempts=3)
        with pytest.raises(RateLimited):
            client.get("https://x/y")
        assert len(transport.requested) == 3

    def test_retry_after_overrides_the_backoff_schedule(self) -> None:
        transport = testingurl.SequenceTransport([status(429, **{"Retry-After": "7"}), ok()])
        client = HttpClient(transport, sleep=lambda _: None, backoff=0.5)

        client.get("https://x/y")
        assert client.waits == [7.0], "the server's instruction must win"

    def test_retry_after_is_capped(self) -> None:
        """A mistaken `Retry-After: 86400` must not park the crawler for a day."""
        transport = testingurl.SequenceTransport([status(429, **{"Retry-After": "86400"}), ok()])
        client = HttpClient(transport, sleep=lambda _: None, max_retry_after=30)

        client.get("https://x/y")
        assert client.waits == [30.0]

    def test_rate_limited_error_carries_retry_after(self) -> None:
        transport = testingurl.SequenceTransport([status(429, **{"Retry-After": "12"})])
        client = HttpClient(transport, sleep=lambda _: None, max_attempts=1)

        with pytest.raises(RateLimited) as caught:
            client.get("https://x/y")
        assert caught.value.retry_after == 12.0

    @pytest.mark.parametrize(
        "value,expected", [("5", 5.0), ("0", 0.0), ("2.5", 2.5), ("", None),
                           (None, None), ("Wed, 21 Oct 2015 07:28:00 GMT", None), ("-1", None)]
    )
    def test_retry_after_parsing(self, value, expected) -> None:
        assert parse_retry_after(value) == expected


class TestTimeouts:
    def test_timeout_is_raised_as_a_typed_error(self) -> None:
        transport = testingurl.SequenceTransport([Timeout("too slow")])
        client = HttpClient(transport, sleep=lambda _: None, max_attempts=1)
        with pytest.raises(Timeout):
            client.get("https://x/y")

    def test_a_timeout_is_retried_before_giving_up(self) -> None:
        transport = testingurl.SequenceTransport([Timeout("too slow")])
        client = HttpClient(transport, sleep=lambda _: None, max_attempts=3)
        with pytest.raises(Timeout):
            client.get("https://x/y")
        assert len(transport.requested) == 3

    def test_timeout_value_reaches_the_transport(self) -> None:
        seen: list[float] = []

        class Recorder:
            def send(self, url: str, *, timeout: float) -> Response:
                seen.append(timeout)
                return ok()

        HttpClient(Recorder(), timeout=3.5).get("https://x/y")
        assert seen == [3.5]


# ---------------------------------------------------------------------------
# §6 — session handling
# ---------------------------------------------------------------------------


class TestCookieJar:
    def test_absorbs_a_set_cookie(self) -> None:
        jar = CookieJar()
        jar.update_from(Response(url="", status=200, headers={"Set-Cookie": "session=abc; Path=/"}))
        assert jar.cookies["session"] == "abc"
        assert jar.header() == "session=abc"

    def test_an_empty_value_clears_the_cookie(self) -> None:
        jar = CookieJar({"session": "abc"})
        jar.update_from(Response(url="", status=200, headers={"Set-Cookie": "session=; Max-Age=0"}))
        assert "session" not in jar

    def test_no_header_means_no_cookies(self) -> None:
        assert CookieJar().header() is None


@offline
class TestSessionFlow:
    """Login, hold the cookie, lose access on logout.

    Throwaway demo credentials on a sandbox page built to be logged into. This
    is cookie mechanics for the manual-import path — not sign-in automation for
    any real site, which stays prohibited.
    """

    @pytest.fixture
    def session(self) -> SessionClient:
        return SessionClient(
            testingurl.ReplayTransport(), base_url=testingurl.BASE, sleep=lambda _: None
        )

    def test_starts_unauthenticated(self, session: SessionClient) -> None:
        assert not session.authenticated

    def test_dashboard_redirects_to_login_without_a_cookie(self, session: SessionClient) -> None:
        response = session.get("/scraping/auth/dashboard")
        assert response.url.endswith("/scraping/auth/login")

    def test_login_sets_a_session_cookie(self, session: SessionClient) -> None:
        session.login("/scraping/auth/login", "demo", "demo")
        assert session.authenticated
        assert "session" in session.jar

    def test_bad_credentials_do_not_authenticate(self, session: SessionClient) -> None:
        response = session.login("/scraping/auth/login", "demo", "wrong")
        assert response.status == 401
        assert not session.authenticated

    def test_cookie_persists_across_requests(self, session: SessionClient) -> None:
        session.login("/scraping/auth/login", "demo", "demo")
        before = session.jar.header()
        session.get("/scraping/auth/login")
        assert session.jar.header() == before

    def test_login_reaches_the_protected_page(self, session: SessionClient) -> None:
        """The point of §6: a held cookie actually gets you in."""
        session.login("/scraping/auth/login", "demo", "demo")
        response = session.get("/scraping/auth/dashboard")
        assert response.status == 200
        assert not response.url.endswith("/login")

    def test_access_is_lost_after_logout(self, session: SessionClient) -> None:
        session.login("/scraping/auth/login", "demo", "demo")
        assert session.get("/scraping/auth/dashboard").status == 200

        session.logout("/scraping/auth/logout")
        after = session.get("/scraping/auth/dashboard")
        assert after.url.endswith("/scraping/auth/login"), "logout must revoke access"

    def test_logout_clears_access(self, session: SessionClient) -> None:
        session.login("/scraping/auth/login", "demo", "demo")
        assert session.authenticated
        session.logout("/scraping/auth/logout")
        assert not session.authenticated
        assert session.jar.header() is None


# ---------------------------------------------------------------------------
# Live tests — the part a fixture cannot prove
# ---------------------------------------------------------------------------

LIVE_UA = "TrustLens-test-harness/1.0 (academic project; public sandbox)"


@pytest.fixture
def live_client() -> HttpClient:
    from src.scraping.http import RequestsTransport

    return HttpClient(RequestsTransport(LIVE_UA), timeout=30)


@pytest.mark.live
class TestLiveHttp:
    def test_status_codes_are_what_the_fixtures_claim(self, live_client: HttpClient) -> None:
        assert live_client.get(f"{testingurl.BASE}/http/status/200").status == 200
        with pytest.raises(NotFound):
            live_client.get(f"{testingurl.BASE}/http/status/404")
        with pytest.raises(ServerError):
            live_client.get(f"{testingurl.BASE}/http/status/503")

    def test_rate_limit_trips_on_the_sixth_request_and_the_client_survives(self) -> None:
        """The sandbox allows 5 requests per 60s, then 429s.

        Stateful, so no fixture can reproduce it. Retries are disabled here so
        the raw behaviour is visible rather than papered over.
        """
        from src.scraping.http import RequestsTransport

        client = HttpClient(RequestsTransport(LIVE_UA), max_attempts=1, timeout=30)
        url = f"{testingurl.BASE}/http/rate-limit"

        seen_429 = False
        for _ in range(6):
            try:
                client.get(url)
            except RateLimited as exc:
                seen_429 = True
                assert exc.status == 429
                break
            time.sleep(0.2)

        assert seen_429, "expected a 429 within 6 requests"

        # Recovery, not a crash: a fresh request after backing off still works.
        recovered = HttpClient(RequestsTransport(LIVE_UA), max_attempts=4, backoff=2.0, timeout=30)
        assert recovered.get(f"{testingurl.BASE}/http/status/200").status == 200

    def test_delay_endpoint_triggers_the_configured_timeout(self) -> None:
        from src.scraping.http import RequestsTransport

        client = HttpClient(RequestsTransport(LIVE_UA), timeout=1.0, max_attempts=1)
        with pytest.raises(Timeout):
            client.get(f"{testingurl.BASE}/http/delay/5")

    def test_redirect_loop_is_detected_against_the_real_site(self, live_client: HttpClient) -> None:
        from src.scraping.http import RedirectLoop

        with pytest.raises(RedirectLoop):
            live_client.get(f"{testingurl.BASE}/scraping/redirect-mechanisms/loop/a")

    def test_redirect_chain_reaches_its_destination(self, live_client: HttpClient) -> None:
        response = live_client.get(f"{testingurl.BASE}/scraping/links/redirect-chain/5")
        assert response.status == 200

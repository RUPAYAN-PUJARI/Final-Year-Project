"""Re-fetch the testingurl.dev snapshots the scraper test suite replays.

    python -m scripts.refresh_fixtures            # capture everything
    python -m scripts.refresh_fixtures --only markup
    python -m scripts.refresh_fixtures --dry-run  # list what would be fetched

**This is the only file in the repository that is allowed to touch the network
during a test workflow.** Everything under `tests/` replays what this writes, so
`pytest` runs offline, fast, and identically in CI.

Politeness, since this points at somebody's free service:

* one request per second, serialised — no concurrency;
* a User-Agent that names the project and says why it is here;
* redirects are *not* followed for fixtures that exist to test redirects, so the
  302 and its `Location` survive into the snapshot.

Each fixture is written as two files: the raw body (`.html` / `.json`) and a
`.meta.json` carrying status, headers, the final URL and the capture time. Tests
need the metadata to replay status codes and `Location` headers faithfully; a
body alone cannot reproduce a 404 or a redirect chain.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE = "https://testingurl.dev"
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "testingurl"

USER_AGENT = (
    "TrustLens-test-harness/1.0 (final-year academic project; "
    "scraper test suite; testingurl.dev is a public sandbox)"
)
DELAY_SECONDS = 1.0
TIMEOUT = 30


@dataclass(frozen=True)
class Fixture:
    """One page to snapshot."""

    name: str
    path: str
    group: str
    #: Redirect fixtures must keep their 3xx and Location, so they opt out.
    follow_redirects: bool = True
    suffix: str = "html"
    note: str = ""

    @property
    def url(self) -> str:
        return f"{BASE}{self.path}"


def manifest() -> list[Fixture]:
    """Every page the suite replays, grouped by the task section it serves."""
    items: list[Fixture] = []

    # -- §2 parser robustness: same product, four levels of markup mess ----
    for variant in ("clean", "div-soup", "obfuscated", "data-attrs"):
        items.append(
            Fixture(
                name=f"markup_{variant.replace('-', '_')}",
                path=f"/scraping/markup/{variant}",
                group="markup",
                note="same product data, progressively harder markup",
            )
        )

    # -- §3 structured data -----------------------------------------------
    items.append(
        Fixture("sd_reviews", "/scraping/structured-data/reviews", "structured-data",
                note="visible reviews + Review/AggregateRating JSON-LD")
    )
    for variant in ("json-ld", "microdata", "open-graph", "combined"):
        items.append(
            Fixture(
                name=f"sd_product_{variant.replace('-', '_')}",
                path=f"/scraping/structured-data/product-{variant}",
                group="structured-data",
                note="product-datalayer is deliberately excluded: it needs JS",
            )
        )

    # -- §4 pagination -----------------------------------------------------
    for page in range(1, 8):
        items.append(
            Fixture(f"pagination_page_{page}", f"/scraping/pagination/page/{page}", "pagination")
        )
    for start in (0, 10, 20, 30, 40, 50, 60):
        items.append(
            Fixture(
                f"pagination_offset_{start}",
                f"/scraping/pagination/offset?start={start}&limit=10",
                "pagination",
            )
        )
    # Both APIs return 10 items per call regardless of the offset you ask for,
    # so the offsets must step by 10. Stepping by 12 (as this manifest first
    # did) silently skips items 11-12, 23-24 and so on, and the crawler test
    # would then "pass" against an incomplete expected set.
    for offset in (0, 10, 20, 30, 40, 50, 60):
        items.append(
            Fixture(f"loadmore_api_{offset}", f"/scraping/load-more/api?offset={offset}",
                    "pagination", suffix="json")
        )
        items.append(
            Fixture(f"infinitescroll_api_{offset}",
                    f"/scraping/infinite-scroll/api?offset={offset}", "pagination", suffix="json")
        )
    items.append(Fixture("loadmore_page", "/scraping/load-more", "pagination"))
    items.append(Fixture("infinitescroll_page", "/scraping/infinite-scroll", "pagination"))

    # -- §5 HTTP semantics -------------------------------------------------
    for code in (200, 404, 500, 503):
        items.append(
            Fixture(f"http_status_{code}", f"/http/status/{code}", "http",
                    follow_redirects=False, suffix="json",
                    note="status-code mapping to typed exceptions")
        )
    # Redirects keep their 3xx: following them here would erase what we test.
    for n in (1, 3, 5):
        items.append(
            Fixture(f"http_redirect_{n}", f"/http/redirect/{n}", "http",
                    follow_redirects=False, suffix="json")
        )
    items.append(
        Fixture("http_rate_limit", "/http/rate-limit", "http", suffix="json",
                note="429 behaviour is stateful; the snapshot is only the happy path")
    )

    # -- §6 session handling ----------------------------------------------
    items.append(Fixture("auth_login_form", "/scraping/auth/login", "auth"))
    items.append(
        Fixture("auth_dashboard_anon", "/scraping/auth/dashboard", "auth",
                follow_redirects=False, note="redirects to login without a cookie")
    )
    items.append(
        Fixture("auth_logout", "/scraping/auth/logout", "auth", follow_redirects=False,
                note="clears the session cookie")
    )

    # -- §7 crawl safety ---------------------------------------------------
    for node in ("a", "b"):
        items.append(
            Fixture(f"redirect_loop_{node}", f"/scraping/redirect-mechanisms/loop/{node}",
                    "crawl-safety", follow_redirects=False,
                    note="two 302s pointing at each other")
        )
    items.append(Fixture("links_circular", "/scraping/links/circular", "crawl-safety"))
    # The cycle's other nodes are only reachable from each other, so the first
    # page does not reveal them all. A visited-set test needs every node.
    for node in ("b", "c"):
        items.append(
            Fixture(f"links_circular_{node}", f"/scraping/links/circular/{node}", "crawl-safety")
        )
    items.append(Fixture("links_broken", "/scraping/links/broken", "crawl-safety"))
    # 0 is the chain's destination — without it the chain test cannot assert
    # where following actually lands.
    for n in (5, 4, 3, 2, 1, 0):
        items.append(
            Fixture(f"redirect_chain_{n}", f"/scraping/links/redirect-chain/{n}",
                    "crawl-safety", follow_redirects=False)
        )

    return items


@dataclass
class Report:
    captured: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


class Fetcher:
    """Serialised, rate-limited, self-identifying."""

    def __init__(self, delay: float = DELAY_SECONDS) -> None:
        self.delay = delay
        self._last = 0.0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})

    def get(self, url: str, follow_redirects: bool) -> requests.Response:
        wait = self.delay - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        return self.session.get(url, timeout=TIMEOUT, allow_redirects=follow_redirects)


def _write_meta(out: Path, name: str, payload: dict) -> None:
    (out / f"{name}.meta.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )


def capture(fixture: Fixture, fetcher: Fetcher, out: Path) -> tuple[bool, str]:
    try:
        response = fetcher.get(fixture.url, fixture.follow_redirects)
    except requests.RequestException as exc:
        return False, f"{type(exc).__name__}: {exc}"

    (out / f"{fixture.name}.{fixture.suffix}").write_text(response.text, encoding="utf-8")
    _write_meta(
        out,
        fixture.name,
        {
            "name": fixture.name,
            "group": fixture.group,
            "url": fixture.url,
            "status": response.status_code,
            "final_url": response.url,
            "followed_redirects": fixture.follow_redirects,
            "redirect_history": [r.headers.get("Location", "") for r in response.history],
            # Only the headers a test could legitimately assert on. Storing every
            # header would bake in per-request noise (dates, request ids) and
            # make the snapshots churn on each refresh.
            "headers": {
                key: response.headers[key]
                for key in ("Content-Type", "Location", "Retry-After", "Link", "Set-Cookie")
                if key in response.headers
            },
            "bytes": len(response.content),
            "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": fixture.note,
        },
    )
    return True, f"HTTP {response.status_code}, {len(response.content):,} bytes"


def capture_authenticated_dashboard(fetcher: Fetcher, out: Path) -> tuple[bool, str]:
    """Log in with the sandbox's demo credentials and snapshot the protected page.

    The anonymous redirect alone shows only that a session is *required*, not
    that one works. These are throwaway credentials on a page whose entire
    purpose is to be logged into — this is not sign-in automation for any real
    site, which stays prohibited.
    """
    try:
        time.sleep(fetcher.delay)
        login = fetcher.session.post(
            f"{BASE}/scraping/auth/login",
            data={"username": "demo", "password": "demo"},
            timeout=TIMEOUT,
            allow_redirects=False,
        )
        time.sleep(fetcher.delay)
        dashboard = fetcher.session.get(
            f"{BASE}/scraping/auth/dashboard", timeout=TIMEOUT, allow_redirects=False
        )
    except requests.RequestException as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        # Never leave the refresh session holding a live cookie.
        try:
            fetcher.session.get(f"{BASE}/scraping/auth/logout", timeout=TIMEOUT)
        except requests.RequestException:
            pass
        fetcher.session.cookies.clear()

    (out / "auth_dashboard_authed.html").write_text(dashboard.text, encoding="utf-8")
    _write_meta(
        out,
        "auth_dashboard_authed",
        {
            "name": "auth_dashboard_authed",
            "group": "auth",
            "url": f"{BASE}/scraping/auth/dashboard",
            "status": dashboard.status_code,
            "final_url": dashboard.url,
            "followed_redirects": False,
            "redirect_history": [],
            "headers": {
                key: dashboard.headers[key]
                for key in ("Content-Type", "Location")
                if key in dashboard.headers
            },
            "bytes": len(dashboard.content),
            "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": "captured while holding a demo session cookie",
            "login_status": login.status_code,
        },
    )
    return True, f"login {login.status_code}, dashboard {dashboard.status_code}"


def prune_orphans(out: Path, fixtures: list[Fixture]) -> set[str]:
    """Delete snapshots no longer in the manifest.

    A stale fixture is worse than a missing one: it keeps answering requests
    with data nothing captured any more, so a test can pass against a page the
    manifest no longer describes.
    """
    keep = {f.name for f in fixtures} | {"auth_dashboard_authed"}
    removed: set[str] = set()
    for meta_path in out.glob("*.meta.json"):
        name = meta_path.stem.removesuffix(".meta")
        if name in keep:
            continue
        removed.add(name)
        meta_path.unlink()
        for suffix in ("html", "json"):
            body = out / f"{name}.{suffix}"
            if body.exists():
                body.unlink()
    return removed


def write_readme(out: Path, fixtures: list[Fixture], report: Report) -> None:
    groups: dict[str, list[Fixture]] = {}
    for f in fixtures:
        groups.setdefault(f.group, []).append(f)

    lines = [
        "# testingurl.dev snapshots",
        "",
        "## Where these came from",
        "",
        f"Captured from **{BASE}** by `scripts/refresh_fixtures.py` on "
        f"**{datetime.now(timezone.utc):%Y-%m-%d}** (UTC).",
        "",
        "testingurl.dev is a free, public sandbox built specifically for practising",
        "scraping and HTTP-client development. Its `robots.txt` allows every path and",
        "states that crawlers and AI agents are welcome; its `llms.txt` says every page",
        "returns the same content on every request so that automated tests can safely be",
        "built against it.",
        "",
        "## These are test infrastructure, not data",
        "",
        "**Nothing here is research data.** The products, prices, reviews and ratings on",
        "these pages are invented by the sandbox to have a known shape. They carry no",
        "information about any real product, seller or reviewer, and they say nothing",
        "whatsoever about review manipulation.",
        "",
        "They exist to answer one question: *does the parsing and crawling code do what",
        "it claims when pointed at markup it has not seen?* They must never reach",
        "`src/experiments/`, `reports/`, or any table or figure in the thesis.",
        "",
        "## Why snapshots instead of live requests",
        "",
        "The suite replays these files so that `pytest` runs offline, in seconds, and",
        "identically in CI — and so a test run costs the sandbox nothing. Only",
        "`scripts/refresh_fixtures.py` and tests marked `@pytest.mark.live` touch the",
        "network, and `live` is deselected by default.",
        "",
        "## Layout",
        "",
        "Each fixture is two files:",
        "",
        "- `<name>.html` / `<name>.json` — the raw response body",
        "- `<name>.meta.json` — status, final URL, redirect history and the few headers",
        "  a test may assert on (`Location`, `Retry-After`, `Link`, `Set-Cookie`,",
        "  `Content-Type`)",
        "",
        "Metadata is separate because a body alone cannot reproduce a 404, a 302 or a",
        "`Retry-After`, and those are exactly what the HTTP and crawl-safety tests need.",
        "Volatile headers (dates, request ids) are deliberately not stored, so a refresh",
        "does not churn the snapshots.",
        "",
        "Redirect fixtures are captured with redirect-following **off**, so the 3xx and",
        "its `Location` survive.",
        "",
        "`auth_dashboard_authed` is captured while holding a demo session cookie, so the",
        "session test can prove a login actually reaches the protected page rather than",
        "only that one is required. The refresh script logs out and clears its cookies",
        "afterwards.",
        "",
        "## Contents",
        "",
    ]

    for group in sorted(groups):
        lines += [f"### {group}", "", "| Fixture | Path |", "| --- | --- |"]
        for f in sorted(groups[group], key=lambda x: x.name):
            lines.append(f"| `{f.name}` | `{f.path}` |")
        lines.append("")

    lines += [
        "## Refreshing",
        "",
        "```bash",
        "python -m scripts.refresh_fixtures",
        "```",
        "",
        "Rate-limited to one request per second with a User-Agent naming this project.",
        "Re-run it if the sandbox changes shape and the suite starts failing on parsing",
        "rather than on logic.",
        "",
        f"Last run captured {len(report.captured)} of {len(fixtures) + 1} fixtures.",
        "",
    ]
    (out / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh testingurl.dev test snapshots.")
    parser.add_argument("--only", help="capture just one group (markup, http, pagination, …)")
    parser.add_argument("--dry-run", action="store_true", help="list what would be fetched")
    parser.add_argument("--delay", type=float, default=DELAY_SECONDS)
    args = parser.parse_args()

    all_fixtures = manifest()
    fixtures = all_fixtures
    if args.only:
        fixtures = [f for f in all_fixtures if f.group == args.only]
        if not fixtures:
            print(f"no fixtures in group {args.only!r}")
            return 1

    if args.dry_run:
        for f in fixtures:
            print(f"  {f.group:<14} {f.name:<28} {f.url}")
        print(f"\n{len(fixtures)} fixtures, ~{len(fixtures) * args.delay:.0f}s at "
              f"{args.delay}s/request")
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    fetcher = Fetcher(args.delay)
    report = Report()

    print(f"capturing {len(fixtures)} fixtures from {BASE} at {args.delay}s/request")
    for i, fixture in enumerate(fixtures, 1):
        ok, detail = capture(fixture, fetcher, OUT)
        print(f"  [{i:>2}/{len(fixtures)}] {'ok  ' if ok else 'FAIL'} "
              f"{fixture.name:<28} {detail}")
        (report.captured if ok else report.failed).append(fixture.name)

    if args.only in (None, "auth"):
        ok, detail = capture_authenticated_dashboard(fetcher, OUT)
        print(f"  [ +  ] {'ok  ' if ok else 'FAIL'} auth_dashboard_authed        {detail}")
        (report.captured if ok else report.failed).append("auth_dashboard_authed")

    if args.only is None:
        pruned = prune_orphans(OUT, all_fixtures)
        if pruned:
            print(f"  pruned {len(pruned)} stale snapshot(s): {', '.join(sorted(pruned))}")

    write_readme(OUT, all_fixtures, report)
    print(f"\n{len(report.captured)} captured, {len(report.failed)} failed -> {OUT}")
    if report.failed:
        print("failed:", ", ".join(report.failed))
    return 0 if not report.failed else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""robots.txt, honoured before anything is fetched.

A scraper that ships has to ask permission. The rules live at the site root,
they are cached per host for the life of a run, and a host that does not answer
is treated as *allowed* — the convention robots.txt itself sets out, since an
absent file means no restrictions.

A site that disallows a path is not fetched. There is deliberately no flag to
disable this: the project's guardrail is that nothing in the analysis pipeline
depends on scraping at all, so the escape hatch for a site that says no is to
use a dataset or an upload instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

from src.logging_conf import get_logger
from src.scraping.http import HttpClient, HttpError

log = get_logger(__name__)

USER_AGENT = "TrustLensBot"


@dataclass
class RobotsPolicy:
    """What one host permits, fetched once and remembered."""

    client: HttpClient
    user_agent: str = USER_AGENT
    _parsers: dict[str, RobotFileParser | None] = field(default_factory=dict)

    def _parser(self, url: str) -> RobotFileParser | None:
        parts = urlparse(url)
        host = f"{parts.scheme}://{parts.netloc}"
        if host in self._parsers:
            return self._parsers[host]

        parser: RobotFileParser | None = None
        try:
            response = self.client.get(f"{host}/robots.txt")
            if response.status == 200:
                parser = RobotFileParser()
                parser.parse(response.text.splitlines())
            else:
                log.info("robots: %s returned %d; treating as no restrictions", host, response.status)
        except HttpError as exc:
            # No robots.txt, or it could not be read. Both mean "unrestricted"
            # by convention, and neither is a reason to abandon the run.
            log.info("robots: %s unavailable (%s); treating as no restrictions", host, type(exc).__name__)
        self._parsers[host] = parser
        return parser

    def allowed(self, url: str) -> bool:
        parser = self._parser(url)
        if parser is None:
            return True
        return parser.can_fetch(self.user_agent, url)

    def crawl_delay(self, url: str, default: float) -> float:
        """The site's requested delay, or `default` when it asks for none."""
        parser = self._parser(url)
        if parser is None:
            return default
        try:
            requested = parser.crawl_delay(self.user_agent)
        except AttributeError:  # pragma: no cover - very old parsers
            requested = None
        return max(float(requested), default) if requested else default

"""The scraper.

A scrape reads a review listing once and writes it to a stored corpus, which is
then registered exactly like an uploaded CSV. Everything downstream — the
picker, a run, the cross-dataset audit — reads that stored copy, so a site that
changes its markup, blocks the scraper or disappears cannot alter a result
already taken, and cannot break the demo mid-viva.

**The dependency points one way only.** Nothing in the analysis pipeline
imports this package; `make pipeline` never touches the network. The two places
that offer a scrape — the `scrape` CLI command and `/api/v1/scrape` — import it
from inside the command and the handler, so neither the CLI nor the API loads
the optional HTML stack unless somebody actually scrapes.
`tests/test_scraper_isolation.py` asserts both halves of that, by AST and
against a live interpreter.

Contents:

* `http`    — typed failures, bounded retries, redirect caps and loop detection
* `extract` — markup-robust product and review extraction
* `crawl`   — pagination and link crawling, both bounded
* `robots`  — robots.txt permission and the site's own crawl delay
* `ingest`  — the join to `src.datasets`: scraped pages to §5-contract rows
* `jobs`    — scrapes as polled background work, one at a time
* `session` — cookie persistence; built for the sandbox harness, wired to
  nothing in the app, and deliberately not sign-in automation
"""

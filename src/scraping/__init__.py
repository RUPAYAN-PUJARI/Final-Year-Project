"""Optional scraping toolkit (BUILD_SPEC §12.4).

Nothing in the core pipeline imports this package: `make pipeline` never touches
the network. The dependency points one way only, and
`tests/test_scraper_isolation.py` asserts it by walking the imports of every
core module.

Contents:

* `http`    — typed failures, bounded retries, redirect caps and loop detection
* `extract` — markup-robust product and review extraction
* `crawl`   — pagination and link crawling, both bounded
* `session` — cookie persistence for the manual-import path
"""

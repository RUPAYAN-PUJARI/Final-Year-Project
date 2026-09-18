# Task: Scraper Test Harness

**Scope:** one session. Deliverable is `tests/` plus one fixture-refresh script. Do not modify `src/` except where a test uncovers a genuine bug — and in that case report it before fixing it.

**Target:** `https://testingurl.dev` — a public scraping sandbox. Its robots.txt allows every path, it is deterministic between requests, and it is explicitly built to be scraped. It is **test infrastructure only**. Nothing from it is research data and none of it goes anywhere near `src/experiments/` or the thesis.

---

## 1. The rule that matters most

**Tests must run offline by default.** Fetch each page once, snapshot the raw response to `tests/fixtures/testingurl/`, and have every test replay the snapshot. A suite that hits the network on each run is slow, breaks when the site is down, breaks in CI, and hammers a free service for no reason.

Structure it as:

```
tests/fixtures/testingurl/          # committed snapshots
scripts/refresh_fixtures.py         # re-fetches and overwrites snapshots
```

Network access lives only in `refresh_fixtures.py` and in tests explicitly marked `@pytest.mark.live`, which are deselected by default via `pyproject.toml`:

```toml
[tool.pytest.ini_options]
markers = ["live: hits the network, deselected by default"]
addopts = "-m 'not live'"
```

`refresh_fixtures.py` rate-limits itself to 1 request/sec and sets a real User-Agent identifying the project.

---

## 2. Parser robustness

The same product data is served four ways, progressively messier:

| Page                          | What it tests                                   |
| ----------------------------- | ----------------------------------------------- |
| `/scraping/markup/clean`      | Semantic HTML, meaningful class names           |
| `/scraping/markup/div-soup`   | All divs and spans, no semantic tags or classes |
| `/scraping/markup/obfuscated` | Hashed, randomised-looking class names          |
| `/scraping/markup/data-attrs` | Data lives in `data-*` attributes               |

**Test:** the product extractor returns the _same_ normalised record from all four. Parameterise over the four fixtures and assert equality against one expected dict.

This is the highest-value test in the suite. If the extractor survives all four, it will survive most real pages — and it will force the extraction logic away from brittle class-name selectors toward something structural.

---

## 3. Review extraction

`/scraping/structured-data/reviews` — a product with visible reviews plus `Review` / `AggregateRating` JSON-LD.

Test both paths independently:

- JSON-LD parsing: pull reviews from the `<script type="application/ld+json">` block
- DOM fallback: extract the same reviews from visible markup when JSON-LD is absent

Then assert both produce records that validate against the canonical schema in `src/data/schema.py`.

Also snapshot the four format variants — `/scraping/structured-data/product-json-ld`, `-microdata`, `-open-graph`, `-combined` — and assert the extractor picks the right source when several are present at once. `-combined` is the realistic messy case and the one worth getting right.

Skip `product-datalayer`; it requires JS execution and is out of scope here.

---

## 4. Pagination

| Page                                           | Pattern                                                            |
| ---------------------------------------------- | ------------------------------------------------------------------ |
| `/scraping/pagination/page/1`                  | Numbered `?page=N`, 10 per page, `rel="next"`/`"prev"` in `<head>` |
| `/scraping/pagination/offset?start=0&limit=10` | Offset/limit query params                                          |
| `/scraping/load-more`                          | Additional items via a JSON API on click                           |
| `/scraping/infinite-scroll`                    | Loads more on scroll                                               |

**Tests:** the crawler walks every page, collects the full item set without duplicates, and **terminates**. Assert an exact expected item count, and assert the loop exits rather than spinning.

Add a hard `max_pages` cap to the pagination logic and a test proving it trips. An unbounded pager pointed at a live API is how you burn a rate limit in ninety seconds.

For `load-more` and `infinite-scroll`, test against the underlying JSON endpoint rather than driving a browser.

---

## 5. Rate limiting and backoff

`/http/rate-limit` returns 429 after 5 requests within 60 seconds from the same client.

This is the one place a `@pytest.mark.live` test earns its keep, because 429 behaviour is stateful and a fixture cannot reproduce it. Write both:

- **Offline:** mock a 429 response sequence and assert the client retries with exponential backoff, honours `Retry-After` if present, gives up after 3 attempts, and raises a typed error rather than returning partial data.
- **Live (`@pytest.mark.live`):** fire 6 requests, confirm the 6th returns 429, and confirm the client recovers rather than crashing.

Your connector spec requires this behaviour and it is currently untested. Finding out it doesn't work by pointing it at Etsy is the worst available option.

Related, worth covering with the same client:

- `/http/status/{code}` — assert 404, 500, 503 each map to the right typed exception
- `/http/delay/{n}` — assert the timeout config actually fires
- `/http/redirect/{n}` — assert redirect following works and is capped

---

## 6. Session handling

- `/scraping/auth/login` — POST `demo` / `demo`, sets a session cookie
- `/scraping/auth/dashboard` — redirects to login unless a valid cookie is present
- `/scraping/auth/logout` — clears it

**Test:** the session client logs in, persists the cookie across requests, reaches the protected page, then loses access after logout.

This exercises the cookie handling the manual-import path needs, using throwaway demo credentials on a sandbox built for it. Do not generalise this into sign-in automation for any real site — that stays prohibited under guardrail #1.

---

## 7. Crawl safety

| Page                                   | Assert                                                                            |
| -------------------------------------- | --------------------------------------------------------------------------------- |
| `/scraping/redirect-mechanisms/loop/a` | Two 302s pointing at each other forever — the crawler detects the loop and aborts |
| `/scraping/links/circular`             | Three pages linking in a cycle — visited-set prevents infinite crawl              |
| `/scraping/links/broken`               | Mixed valid links and 404s — the crawler logs and continues rather than dying     |
| `/scraping/links/redirect-chain/5`     | Chain is followed to its destination, within the cap                              |

Loop detection is the one that matters. Without it, a single malformed link graph hangs your pipeline indefinitely.

---

## 8. Definition of done

- [ ] `pytest` runs fully offline and green, in under 10 seconds
- [ ] `pytest -m live` runs separately and passes against the network
- [ ] `scripts/refresh_fixtures.py` regenerates every snapshot, rate-limited
- [ ] Coverage on the parsing and pagination modules reported
- [ ] `tests/fixtures/testingurl/README.md` states where the fixtures came from, when they were captured, and that the source is a sandbox with no research value
- [ ] Any `src/` bug found is reported in the summary, not silently patched

Report at the end: what passed, what failed, and every place the extractor or crawler turned out to be more brittle than expected. The failures are the point — that's what this session is for.

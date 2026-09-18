# testingurl.dev snapshots

## Where these came from

Captured from **https://testingurl.dev** by `scripts/refresh_fixtures.py` on **2026-09-18** (UTC).

testingurl.dev is a free, public sandbox built specifically for practising
scraping and HTTP-client development. Its `robots.txt` allows every path and
states that crawlers and AI agents are welcome; its `llms.txt` says every page
returns the same content on every request so that automated tests can safely be
built against it.

## These are test infrastructure, not data

**Nothing here is research data.** The products, prices, reviews and ratings on
these pages are invented by the sandbox to have a known shape. They carry no
information about any real product, seller or reviewer, and they say nothing
whatsoever about review manipulation.

They exist to answer one question: *does the parsing and crawling code do what
it claims when pointed at markup it has not seen?* They must never reach
`src/experiments/`, `reports/`, or any table or figure in the thesis.

## Why snapshots instead of live requests

The suite replays these files so that `pytest` runs offline, in seconds, and
identically in CI — and so a test run costs the sandbox nothing. Only
`scripts/refresh_fixtures.py` and tests marked `@pytest.mark.live` touch the
network, and `live` is deselected by default.

## Layout

Each fixture is two files:

- `<name>.html` / `<name>.json` — the raw response body
- `<name>.meta.json` — status, final URL, redirect history and the few headers
  a test may assert on (`Location`, `Retry-After`, `Link`, `Set-Cookie`,
  `Content-Type`)

Metadata is separate because a body alone cannot reproduce a 404, a 302 or a
`Retry-After`, and those are exactly what the HTTP and crawl-safety tests need.
Volatile headers (dates, request ids) are deliberately not stored, so a refresh
does not churn the snapshots.

Redirect fixtures are captured with redirect-following **off**, so the 3xx and
its `Location` survive.

`auth_dashboard_authed` is captured while holding a demo session cookie, so the
session test can prove a login actually reaches the protected page rather than
only that one is required. The refresh script logs out and clears its cookies
afterwards.

## Contents

### auth

| Fixture | Path |
| --- | --- |
| `auth_dashboard_anon` | `/scraping/auth/dashboard` |
| `auth_login_form` | `/scraping/auth/login` |
| `auth_logout` | `/scraping/auth/logout` |

### crawl-safety

| Fixture | Path |
| --- | --- |
| `links_broken` | `/scraping/links/broken` |
| `links_circular` | `/scraping/links/circular` |
| `links_circular_b` | `/scraping/links/circular/b` |
| `links_circular_c` | `/scraping/links/circular/c` |
| `redirect_chain_0` | `/scraping/links/redirect-chain/0` |
| `redirect_chain_1` | `/scraping/links/redirect-chain/1` |
| `redirect_chain_2` | `/scraping/links/redirect-chain/2` |
| `redirect_chain_3` | `/scraping/links/redirect-chain/3` |
| `redirect_chain_4` | `/scraping/links/redirect-chain/4` |
| `redirect_chain_5` | `/scraping/links/redirect-chain/5` |
| `redirect_loop_a` | `/scraping/redirect-mechanisms/loop/a` |
| `redirect_loop_b` | `/scraping/redirect-mechanisms/loop/b` |

### http

| Fixture | Path |
| --- | --- |
| `http_rate_limit` | `/http/rate-limit` |
| `http_redirect_1` | `/http/redirect/1` |
| `http_redirect_3` | `/http/redirect/3` |
| `http_redirect_5` | `/http/redirect/5` |
| `http_status_200` | `/http/status/200` |
| `http_status_404` | `/http/status/404` |
| `http_status_500` | `/http/status/500` |
| `http_status_503` | `/http/status/503` |

### markup

| Fixture | Path |
| --- | --- |
| `markup_clean` | `/scraping/markup/clean` |
| `markup_data_attrs` | `/scraping/markup/data-attrs` |
| `markup_div_soup` | `/scraping/markup/div-soup` |
| `markup_obfuscated` | `/scraping/markup/obfuscated` |

### pagination

| Fixture | Path |
| --- | --- |
| `infinitescroll_api_0` | `/scraping/infinite-scroll/api?offset=0` |
| `infinitescroll_api_10` | `/scraping/infinite-scroll/api?offset=10` |
| `infinitescroll_api_20` | `/scraping/infinite-scroll/api?offset=20` |
| `infinitescroll_api_30` | `/scraping/infinite-scroll/api?offset=30` |
| `infinitescroll_api_40` | `/scraping/infinite-scroll/api?offset=40` |
| `infinitescroll_api_50` | `/scraping/infinite-scroll/api?offset=50` |
| `infinitescroll_api_60` | `/scraping/infinite-scroll/api?offset=60` |
| `infinitescroll_page` | `/scraping/infinite-scroll` |
| `loadmore_api_0` | `/scraping/load-more/api?offset=0` |
| `loadmore_api_10` | `/scraping/load-more/api?offset=10` |
| `loadmore_api_20` | `/scraping/load-more/api?offset=20` |
| `loadmore_api_30` | `/scraping/load-more/api?offset=30` |
| `loadmore_api_40` | `/scraping/load-more/api?offset=40` |
| `loadmore_api_50` | `/scraping/load-more/api?offset=50` |
| `loadmore_api_60` | `/scraping/load-more/api?offset=60` |
| `loadmore_page` | `/scraping/load-more` |
| `pagination_offset_0` | `/scraping/pagination/offset?start=0&limit=10` |
| `pagination_offset_10` | `/scraping/pagination/offset?start=10&limit=10` |
| `pagination_offset_20` | `/scraping/pagination/offset?start=20&limit=10` |
| `pagination_offset_30` | `/scraping/pagination/offset?start=30&limit=10` |
| `pagination_offset_40` | `/scraping/pagination/offset?start=40&limit=10` |
| `pagination_offset_50` | `/scraping/pagination/offset?start=50&limit=10` |
| `pagination_offset_60` | `/scraping/pagination/offset?start=60&limit=10` |
| `pagination_page_1` | `/scraping/pagination/page/1` |
| `pagination_page_2` | `/scraping/pagination/page/2` |
| `pagination_page_3` | `/scraping/pagination/page/3` |
| `pagination_page_4` | `/scraping/pagination/page/4` |
| `pagination_page_5` | `/scraping/pagination/page/5` |
| `pagination_page_6` | `/scraping/pagination/page/6` |
| `pagination_page_7` | `/scraping/pagination/page/7` |

### structured-data

| Fixture | Path |
| --- | --- |
| `sd_product_combined` | `/scraping/structured-data/product-combined` |
| `sd_product_json_ld` | `/scraping/structured-data/product-json-ld` |
| `sd_product_microdata` | `/scraping/structured-data/product-microdata` |
| `sd_product_open_graph` | `/scraping/structured-data/product-open-graph` |
| `sd_reviews` | `/scraping/structured-data/reviews` |

## Refreshing

```bash
python -m scripts.refresh_fixtures
```

Rate-limited to one request per second with a User-Agent naming this project.
Re-run it if the sandbox changes shape and the suite starts failing on parsing
rather than on logic.

Last run captured 63 of 63 fixtures.

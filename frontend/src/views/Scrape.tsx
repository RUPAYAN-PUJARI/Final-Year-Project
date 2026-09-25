import { useEffect, useMemo, useState } from 'react'
import { api } from '../lib/api'
import type {
  ProductHit,
  ProductScrapeReport,
  ScrapeJob,
  ScrapeReport,
  ScrapeTarget,
  SearchReport,
  SiteOutcome,
} from '../lib/api'
import { useAsync } from '../lib/hooks'
import { Button, ErrorState, LoadingPanel, Panel, StatTile, Tag } from '../components/primitives'
import { count } from '../lib/format'

/**
 * Getting a corpus out of a live site.
 *
 * Two ways in. **Find a product** searches the configured storefronts by name
 * and pulls that product's reviews — the usual case, because a person thinks
 * of a product, not of a URL. **Read a listing page** walks a single review
 * page for a site that is not one of the configured storefronts.
 *
 * Either way the result is an ordinary stored corpus, so the picker, a run and
 * the audit all treat it exactly like an uploaded file and never touch the
 * network again.
 *
 * Everything runs as a polled background job: a storefront on free hosting can
 * take twenty seconds just to wake up, which is far longer than a request
 * should stay open.
 */
export function Scrape({ onStarted }: { onStarted: (datasetId: string) => void }) {
  const [mode, setMode] = useState<'product' | 'url'>('product')

  return (
    <div className="space-y-3.5">
      <div className="flex items-center gap-1.5" role="tablist" aria-label="How to fetch reviews">
        <Button active={mode === 'product'} onClick={() => setMode('product')}>
          Find a product
        </Button>
        <Button active={mode === 'url'} onClick={() => setMode('url')}>
          Read a listing page
        </Button>
      </div>
      {mode === 'product' ? <FindProduct onStarted={onStarted} /> : <ScrapeUrl onStarted={onStarted} />}
    </div>
  )
}

/* ------------------------------------------------------------ by product -- */

function FindProduct({ onStarted }: { onStarted: (datasetId: string) => void }) {
  const stores = useAsync(() => api.storefronts(), [])
  const [query, setQuery] = useState('')
  const [searchJob, setSearchJob] = useState<string | null>(null)
  const [scrapeJob, setScrapeJob] = useState<string | null>(null)
  const [chosen, setChosen] = useState<Record<string, ProductHit>>({})
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    setError(null)
    setBusy(true)
    setScrapeJob(null)
    setChosen({})
    try {
      const job = await api.productSearch(query.trim())
      setSearchJob(job.job_id)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const start = async () => {
    const selections = Object.values(chosen).map((h) => ({
      site_id: h.site_id,
      product_id: h.product_id,
    }))
    if (!selections.length) return
    setError(null)
    setBusy(true)
    try {
      const job = await api.productScrape({ selections, query: query.trim() })
      setScrapeJob(job.job_id)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const selectedCount = Object.keys(chosen).length
  const selectedReviews = Object.values(chosen).reduce((sum, h) => sum + (h.review_count ?? 0), 0)

  return (
    <>
      <Panel
        title="Find a product"
        hint="Searches every configured storefront by name, then pulls that product's reviews into a corpus you can audit."
      >
        <form onSubmit={submit} className="flex flex-wrap items-end gap-2.5">
          <label className="flex-1 min-w-[16rem]">
            <span className="block label mb-1">Product name</span>
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="e.g. powerbank, headphones, monitor"
              required
              minLength={2}
              className="w-full bg-surface border border-rule rounded-[2px] px-2 py-1 text-ink"
            />
          </label>
          <Button type="submit" disabled={busy || query.trim().length < 2}>
            {busy ? 'Working…' : 'Search'}
          </Button>
        </form>
        {stores.data && (
          <p className="text-[11px] text-muted mt-2.5 leading-relaxed">
            Searching {stores.data.storefronts.map((s) => s.name).join(', ')}. Up to{' '}
            {count(stores.data.max_reviews_per_product)} reviews are taken per product.
          </p>
        )}
        {error && <p className="text-[11px] text-alert mt-2 leading-relaxed">{error}</p>}
      </Panel>

      {searchJob && !scrapeJob && (
        <JobPanel
          jobId={searchJob}
          waitingTitle="Searching"
          render={(job) => (
            <SearchResults
              job={job}
              chosen={chosen}
              onToggle={(hit) =>
                setChosen((current) => {
                  const next = { ...current }
                  if (next[hit.key]) delete next[hit.key]
                  else next[hit.key] = hit
                  return next
                })
              }
              selectedCount={selectedCount}
              selectedReviews={selectedReviews}
              onStart={start}
              busy={busy}
            />
          )}
        />
      )}

      {scrapeJob && (
        <JobPanel
          jobId={scrapeJob}
          waitingTitle="Collecting reviews"
          render={(job) => <ProductResult job={job} onStarted={onStarted} />}
        />
      )}
    </>
  )
}

function SearchResults({
  job,
  chosen,
  onToggle,
  selectedCount,
  selectedReviews,
  onStart,
  busy,
}: {
  job: ScrapeJob
  chosen: Record<string, ProductHit>
  onToggle: (hit: ProductHit) => void
  selectedCount: number
  selectedReviews: number
  onStart: () => void
  busy: boolean
}) {
  const report = job.report as SearchReport | null
  const hits = report?.hits ?? []

  if (!hits.length) {
    return (
      <Panel title="Nothing matched" hint={`No product matching “${report?.query ?? ''}”.`}>
        <SiteTable sites={report?.sites ?? []} />
        <p className="text-[11px] text-muted mt-3 leading-relaxed">
          Try a shorter or more general word — a brand, or a category like “headphones”.
        </p>
      </Panel>
    )
  }

  return (
    <Panel
      title={`${hits.length} match${hits.length === 1 ? '' : 'es'}`}
      hint="Pick one, or several — reviews for the same product on different storefronts become one corpus, each row keeping the site it came from."
      actions={
        <Button onClick={onStart} disabled={busy || selectedCount === 0}>
          {busy
            ? 'Starting…'
            : selectedCount === 0
              ? 'Select a product'
              : `Get ${count(selectedReviews)} reviews`}
        </Button>
      }
    >
      <ul className="divide-y divide-rule-soft -my-1">
        {hits.map((hit) => {
          const picked = Boolean(chosen[hit.key])
          return (
            <li key={hit.key}>
              <label className="flex items-center gap-3 py-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={picked}
                  onChange={() => onToggle(hit)}
                  className="accent-ink"
                />
                <span className="flex-1 min-w-0">
                  <span className="block text-ink text-xs truncate">{hit.name}</span>
                  <span className="block text-[11px] text-muted truncate">
                    {hit.site_name}
                    {hit.brand ? ` · ${hit.brand}` : ''}
                    {hit.category ? ` · ${hit.category}` : ''}
                  </span>
                </span>
                <span className="num text-[11px] text-ink-soft tabular-nums whitespace-nowrap">
                  {hit.review_count === null ? '—' : `${count(hit.review_count)} reviews`}
                </span>
              </label>
            </li>
          )
        })}
      </ul>
      <div className="mt-3 pt-3 border-t border-rule-soft">
        <SiteTable sites={report?.sites ?? []} />
      </div>
    </Panel>
  )
}

/** What each storefront contributed — including the ones that failed. */
function SiteTable({ sites }: { sites: SiteOutcome[] }) {
  if (!sites.length) return null
  return (
    <ul className="space-y-1">
      {sites.map((site) => (
        <li key={site.site_id} className="flex items-baseline gap-2 text-[11px]">
          <span className="text-ink-soft w-36 shrink-0 truncate">{site.site_name}</span>
          {site.error ? (
            <span className="text-alert truncate" title={site.error}>
              unreachable — {site.error}
            </span>
          ) : (
            <span className="text-muted num">
              {count(site.products_seen)} products searched · {site.matches} matched
            </span>
          )}
        </li>
      ))}
    </ul>
  )
}

function ProductResult({
  job,
  onStarted,
}: {
  job: ScrapeJob
  onStarted: (datasetId: string) => void
}) {
  const report = job.report as ProductScrapeReport | null
  const pulled = report?.products?.filter((p) => !p.error) ?? []

  return (
    <Panel
      title="Collected"
      hint="Stored as a corpus. Analyse it exactly like any uploaded file."
      actions={
        job.dataset_id ? (
          <Button onClick={() => onStarted(job.dataset_id!)}>Analyse it</Button>
        ) : undefined
      }
    >
      <div className="grid grid-cols-2 sm:grid-cols-3 gap-4">
        <StatTile label="Reviews" value={count(report?.reviews_found ?? 0)} sub="mapped to the contract" />
        <StatTile label="Products" value={String(pulled.length)} sub="pulled in full" />
        <StatTile
          label="Storefronts"
          value={String(new Set(pulled.map((p) => p.site_id)).size)}
          sub="recorded per row"
        />
      </div>
      {report?.products?.length ? (
        <ul className="mt-3.5 pt-3 border-t border-rule-soft space-y-1">
          {report.products.map((p) => (
            <li key={`${p.site_id}-${p.product_id}`} className="flex items-baseline gap-2 text-[11px]">
              <span className="text-ink-soft w-32 shrink-0 truncate">{p.site_name}</span>
              <span className="flex-1 truncate text-muted">{p.name}</span>
              {p.error ? (
                <span className="text-alert truncate max-w-[16rem]" title={p.error}>
                  {p.error}
                </span>
              ) : (
                <span className="num text-ink-soft">{count(p.reviews)}</span>
              )}
            </li>
          ))}
        </ul>
      ) : null}
      {report?.notes?.length ? (
        <ul className="mt-3 space-y-1">
          {report.notes.map((note) => (
            <li key={note} className="text-[11px] text-muted leading-relaxed">
              — {note}
            </li>
          ))}
        </ul>
      ) : null}
    </Panel>
  )
}

/* ---------------------------------------------------------------- by URL -- */

function ScrapeUrl({ onStarted }: { onStarted: (datasetId: string) => void }) {
  const targets = useAsync(() => api.scrapeTargets(), [])
  const [jobId, setJobId] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [form, setForm] = useState({
    url: '',
    display_name: '',
    licence: '',
    licence_source: '',
    max_pages: 5,
  })

  // Prefill from the first configured target, placeholder or not: seeing the
  // shape of what is expected is more use than an empty box.
  useEffect(() => {
    const first = targets.data?.targets?.[0]
    if (first && !form.url) {
      setForm((f) => ({
        ...f,
        url: first.url,
        display_name: first.name,
        licence: first.licence,
        licence_source: first.licence_source,
      }))
    }
  }, [targets.data, form.url])

  const submit = async (event: React.FormEvent) => {
    event.preventDefault()
    setError(null)
    setBusy(true)
    try {
      const job = await api.scrapeStart({
        url: form.url.trim(),
        display_name: form.display_name.trim(),
        licence: form.licence.trim(),
        licence_source: form.licence_source.trim(),
        max_pages: Number(form.max_pages) || undefined,
      })
      setJobId(job.job_id)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  const field = (key: keyof typeof form, label: string, placeholder = '', type = 'text') => (
    <label className={key === 'url' ? 'sm:col-span-2' : ''}>
      <span className="block label mb-1">{label}</span>
      <input
        type={type}
        value={String(form[key])}
        placeholder={placeholder}
        required={key !== 'max_pages'}
        onChange={(e) => setForm((f) => ({ ...f, [key]: e.target.value }))}
        className={`w-full bg-surface border border-rule rounded-[2px] px-2 py-1 text-ink ${
          key === 'url' ? 'num' : ''
        }`}
      />
    </label>
  )

  return (
    <>
      <Panel
        title="Read a listing page"
        hint="For a site that is not one of the configured storefronts. The pages are read once and stored, so a site changing later cannot alter a result you have already taken."
      >
        <form onSubmit={submit} className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
          {field('url', 'Review listing URL', 'https://…/product/reviews')}
          {field('display_name', 'Name for the corpus', 'e.g. Example product reviews')}
          {field('max_pages', 'Maximum pages', '5', 'number')}
          {field('licence', 'Terms you hold this text under', 'e.g. site terms permit research use')}
          {field('licence_source', 'Where those terms come from', 'e.g. their /terms page, read today')}
          <div className="sm:col-span-2 flex items-center gap-3 flex-wrap">
            <Button type="submit" disabled={busy || !form.url}>
              {busy ? 'Starting…' : 'Scrape'}
            </Button>
            <p className="text-[11px] text-muted leading-relaxed">
              robots.txt is honoured and the site's own crawl delay respected. Scraped reviews are
              somebody else's words, so the terms are recorded with the corpus.
            </p>
          </div>
          {error && <p className="sm:col-span-2 text-[11px] text-alert leading-relaxed">{error}</p>}
        </form>
      </Panel>

      {targets.data && targets.data.targets.length > 0 && (
        <Panel title="Configured targets" hint="From `scraping.targets` in config/config.yaml.">
          <ul className="space-y-1.5">
            {targets.data.targets.map((t: ScrapeTarget) => (
              <li key={t.url} className="flex items-baseline gap-2.5 text-xs">
                <button
                  onClick={() =>
                    setForm((f) => ({
                      ...f,
                      url: t.url,
                      display_name: t.name,
                      licence: t.licence,
                      licence_source: t.licence_source,
                    }))
                  }
                  className="text-ink hover:underline"
                >
                  {t.name}
                </button>
                <span className="num text-muted truncate max-w-[26rem]">{t.url}</span>
                {t.is_placeholder && <Tag>placeholder — replace it in config.yaml</Tag>}
              </li>
            ))}
          </ul>
        </Panel>
      )}

      {jobId && (
        <JobPanel
          jobId={jobId}
          waitingTitle="Scraping"
          render={(job) => <UrlResult job={job} onStarted={onStarted} />}
        />
      )}
    </>
  )
}

function UrlResult({ job, onStarted }: { job: ScrapeJob; onStarted: (datasetId: string) => void }) {
  const report = job.report as ScrapeReport | null
  return (
    <Panel
      title="Scraped"
      hint="Stored as a corpus. Analyse it exactly like any uploaded file."
      actions={
        job.dataset_id ? (
          <Button onClick={() => onStarted(job.dataset_id!)}>Analyse it</Button>
        ) : undefined
      }
    >
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <StatTile label="Reviews" value={count(report?.reviews_found ?? 0)} sub="mapped to the contract" />
        <StatTile label="Pages read" value={String(report?.pages_fetched ?? 0)} sub="walked in order" />
        <StatTile
          label="Blocked"
          value={String(report?.pages_blocked ?? 0)}
          sub="robots.txt said no"
          alert={(report?.pages_blocked ?? 0) > 0}
        />
        <StatTile label="Stopped" value={report?.stop_reason ?? '—'} sub="why it finished" />
      </div>
      {report?.notes?.length ? (
        <ul className="mt-3.5 pt-3 border-t border-rule-soft space-y-1">
          {report.notes.map((note) => (
            <li key={note} className="text-[11px] text-muted leading-relaxed">
              — {note}
            </li>
          ))}
        </ul>
      ) : null}
      <p className="text-[11px] text-muted mt-3 leading-relaxed">
        Review markup rarely carries a date, so a scraped corpus is usually text and product
        structure only. The result will say which evidence it could and could not use.
      </p>
    </Panel>
  )
}

/* ----------------------------------------------------------------- jobs -- */

/**
 * Poll one job and hand the finished record to `render`.
 *
 * Shared by all three job kinds so the waiting, failure and retry behaviour is
 * written once — a search that hangs and a scrape that hangs should not read
 * differently to the person waiting on them.
 */
function JobPanel({
  jobId,
  waitingTitle,
  render,
}: {
  jobId: string
  waitingTitle: string
  render: (job: ScrapeJob) => React.ReactNode
}) {
  const job = useAsync(() => api.scrapeJob(jobId), [jobId])
  const state = job.data?.status
  const reload = job.reload

  // Poll while it is in flight, keyed on the state alone so an unchanged
  // message cannot silently end the loop.
  useEffect(() => {
    if (state !== 'queued' && state !== 'running') return
    const timer = setInterval(reload, 1500)
    return () => clearInterval(timer)
  }, [state, reload])

  const waiting = useMemo(
    () => (
      <Panel title={waitingTitle}>
        <LoadingPanel label={job.data?.message ?? 'Starting'} rows={2} />
        <p className="text-[11px] text-muted mt-2 leading-relaxed">
          Storefronts on free hosting sleep when idle, so the first request can take twenty seconds
          or so to wake one up.
        </p>
      </Panel>
    ),
    [waitingTitle, job.data?.message],
  )

  if (job.error) return <ErrorState error={job.error} onRetry={job.reload} />
  if (!job.data) return waiting
  if (job.data.status === 'failed') {
    return (
      <Panel title="That did not finish">
        <p className="text-xs text-alert leading-relaxed">{job.data.error}</p>
        <p className="text-[11px] text-muted mt-2 leading-relaxed">
          Nothing was stored. If the sites were asleep, trying once more usually works.
        </p>
      </Panel>
    )
  }
  if (job.data.status !== 'done') return waiting
  return <>{render(job.data)}</>
}

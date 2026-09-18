import { Suspense, lazy, useEffect, useState } from 'react'
import { api } from './lib/api'
import { useAsync, useTheme } from './lib/hooks'
import { ProductSelector } from './components/ProductSelector'
import { Button, ErrorState, LoadingPanel, Panel } from './components/primitives'
import { Overview } from './views/Overview'
import { Reviews } from './views/Reviews'
import { count, fixed, percent, shortDate } from './lib/format'

// Recharts and d3-force together are most of the bundle, and neither is needed
// to paint the overview — which is the view that answers the question people
// arrive with. They load when their tab is opened.
const Network = lazy(() => import('./views/Network').then((m) => ({ default: m.Network })))
const Timeline = lazy(() => import('./views/Timeline').then((m) => ({ default: m.Timeline })))

type Tab = 'overview' | 'reviews' | 'network' | 'timeline'

const TABS: { key: Tab; label: string }[] = [
  { key: 'overview', label: 'Overview' },
  { key: 'reviews', label: 'Reviews' },
  { key: 'network', label: 'Network' },
  { key: 'timeline', label: 'Timeline' },
]

export default function App() {
  const [productId, setProductId] = useState<string | null>(null)
  const [tab, setTab] = useState<Tab>('overview')
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [theme, setTheme] = useTheme()

  const health = useAsync(() => api.health(), [])
  const overview = useAsync(() => api.overview(), [], health.data?.corpus_loaded === true)

  // Deep links: /?product=P0042#reviews. Keeps a finding shareable.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    const initial = params.get('product')
    if (initial) setProductId(initial)
    const hash = window.location.hash.replace('#', '') as Tab
    if (TABS.some((t) => t.key === hash)) setTab(hash)
  }, [])

  useEffect(() => {
    if (!productId) return
    const url = new URL(window.location.href)
    url.searchParams.set('product', productId)
    url.hash = tab
    window.history.replaceState(null, '', url)
  }, [productId, tab])

  const corpusMissing = health.data && !health.data.corpus_loaded

  return (
    <div className="min-h-screen flex flex-col">
      <header className="border-b border-rule bg-surface sticky top-0 z-30">
        <div className="px-4 sm:px-5 h-14 flex items-center gap-4">
          <button
            className="lg:hidden text-xs border border-rule px-2 py-1 rounded-[2px]"
            onClick={() => setDrawerOpen((v) => !v)}
            aria-expanded={drawerOpen}
            aria-controls="product-drawer"
          >
            Products
          </button>

          <div className="flex items-baseline gap-2.5 min-w-0">
            <Wordmark />
            <span className="hidden sm:inline text-[11px] text-muted truncate">
              trust-weighted review sentiment
            </span>
          </div>

          <div className="ml-auto flex items-center gap-4">
            {overview.data && (
              <dl className="hidden md:flex items-center gap-5 text-[11px]">
                <HeaderStat label="reviews" value={count(overview.data.reviews)} />
                <HeaderStat label="products" value={count(overview.data.products)} />
                <HeaderStat
                  label="distrusted"
                  value={percent(overview.data.low_credibility_share, 1)}
                  signal
                />
                <HeaderStat label="mean w" value={fixed(overview.data.mean_weight, 3)} />
              </dl>
            )}
            <button
              onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
              className="text-xs border border-rule px-2 py-1 rounded-[2px] hover:bg-raised transition-colors"
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            >
              {theme === 'dark' ? '☾' : '☀'}
            </button>
          </div>
        </div>
      </header>

      {corpusMissing ? (
        <main className="flex-1 grid place-items-center p-6">
          <Panel className="max-w-lg" title="No corpus loaded">
            <p className="text-xs text-ink-soft leading-relaxed">
              {health.data?.message ??
                'The API is running but has no scored corpus to serve.'}
            </p>
            <pre className="num text-[11px] bg-ground border border-rule rounded-[2px] p-3 mt-3 overflow-x-auto">
              python -m src.cli pipeline
            </pre>
            <p className="text-xs text-muted mt-2 leading-relaxed">
              That runs ingestion through scoring. Restart the API afterwards, then reload
              this page.
            </p>
            <div className="mt-3">
              <Button onClick={health.reload}>Check again</Button>
            </div>
          </Panel>
        </main>
      ) : (
        <div className="flex-1 flex min-h-0">
          <aside
            id="product-drawer"
            className={`${
              drawerOpen ? 'fixed inset-y-14 left-0 z-20 w-72 shadow-xl' : 'hidden'
            } lg:static lg:block lg:w-[268px] shrink-0 bg-surface border-r border-rule`}
          >
            <ProductSelector
              selected={productId}
              onSelect={setProductId}
              onNavigateAway={() => setDrawerOpen(false)}
            />
          </aside>

          {drawerOpen && (
            <button
              className="lg:hidden fixed inset-0 top-14 bg-ink/25 z-10"
              onClick={() => setDrawerOpen(false)}
              aria-label="Close product list"
            />
          )}

          <main className="flex-1 min-w-0 flex flex-col">
            <div className="border-b border-rule bg-surface px-4 sm:px-5">
              <div className="flex items-end justify-between gap-4 pt-3">
                <div className="min-w-0">
                  <h1 className="num text-base text-ink truncate">
                    {productId ?? 'Select a product'}
                  </h1>
                  <p className="text-[11px] text-muted mt-0.5">
                    {overview.data
                      ? `corpus ${shortDate(overview.data.date_range.start)} – ${shortDate(
                          overview.data.date_range.end,
                        )} · configuration ${overview.data.configuration}`
                      : ' '}
                  </p>
                </div>
              </div>

              <nav className="flex gap-0.5 mt-2.5 -mb-px" aria-label="Views">
                {TABS.map((entry) => (
                  <button
                    key={entry.key}
                    onClick={() => setTab(entry.key)}
                    aria-current={tab === entry.key ? 'page' : undefined}
                    className={`px-3 py-2 text-xs border-b-2 transition-colors ${
                      tab === entry.key
                        ? 'border-ink text-ink'
                        : 'border-transparent text-muted hover:text-ink'
                    }`}
                  >
                    {entry.label}
                  </button>
                ))}
              </nav>
            </div>

            <div className="flex-1 p-4 sm:p-5 min-w-0">
              {!productId ? (
                <Panel>
                  <LoadingPanel label="Loading products" rows={4} />
                </Panel>
              ) : (
                <ProductViews productId={productId} tab={tab} />
              )}
            </div>
          </main>
        </div>
      )}

      <footer className="border-t border-rule bg-surface px-4 sm:px-5 py-3">
        <p className="text-[11px] text-muted leading-relaxed max-w-4xl">
          TrustLens reports a statistical likelihood, not a finding of fraud. A low credibility
          weight means the system observed patterns that often accompany inauthentic reviews; it
          does not establish that any person acted dishonestly. Reviewer identifiers are
          pseudonymised throughout.
        </p>
      </footer>
    </div>
  )
}

function ProductViews({ productId, tab }: { productId: string; tab: Tab }) {
  const report = useAsync(() => api.report(productId), [productId])

  if (tab === 'reviews') return <Reviews productId={productId} />
  if (tab === 'network') {
    return (
      <Suspense fallback={<Panel title="Network"><LoadingPanel label="Loading the graph view" rows={6} /></Panel>}>
        <Network productId={productId} />
      </Suspense>
    )
  }
  if (tab === 'timeline') {
    return (
      <Suspense fallback={<Panel title="Timeline"><LoadingPanel label="Loading the timeline view" rows={6} /></Panel>}>
        <Timeline productId={productId} />
      </Suspense>
    )
  }

  if (report.error) return <ErrorState error={report.error} onRetry={report.reload} />
  if (!report.data) {
    return (
      <div className="space-y-3.5">
        <Panel title="Credibility of this corpus">
          <LoadingPanel label="Computing the report" rows={5} />
        </Panel>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
          <Panel>
            <LoadingPanel label="Loading" rows={4} />
          </Panel>
          <Panel>
            <LoadingPanel label="Loading" rows={4} />
          </Panel>
        </div>
      </div>
    )
  }
  return (
    <div className="animate-fade-up">
      <Overview report={report.data} />
    </div>
  )
}

function HeaderStat({
  label,
  value,
  signal = false,
}: {
  label: string
  value: string
  signal?: boolean
}) {
  return (
    <div className="text-right">
      <dt className="label leading-none">{label}</dt>
      <dd className={`num mt-0.5 ${signal ? 'text-signal' : 'text-ink'}`}>{value}</dd>
    </div>
  )
}

function Wordmark() {
  return (
    <span className="flex items-center gap-2">
      <span aria-hidden className="flex items-end gap-[2px] h-4">
        <i className="w-[2px] h-2 bg-signal" />
        <i className="w-[2px] h-3 bg-muted" />
        <i className="w-[2px] h-4 bg-ink" />
        <i className="w-[2px] h-3 bg-ink" />
        <i className="w-[2px] h-4 bg-ink" />
      </span>
      <span
        className="text-[15px] tracking-tight text-ink"
        style={{ fontFamily: 'var(--font-display)', fontWeight: 700 }}
      >
        TrustLens
      </span>
    </span>
  )
}

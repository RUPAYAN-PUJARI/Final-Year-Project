import { Suspense, lazy, useCallback, useEffect, useState } from 'react'
import { api } from './lib/api'
import type { RunStatus } from './lib/api'
import { useAsync, useTheme } from './lib/hooks'
import { DatasetPicker } from './components/DatasetPicker'
import { ErrorBoundary } from './components/ErrorBoundary'
import { CancelControl, RunProgress } from './components/RunProgress'
import { Button, EmptyState, ErrorState, LoadingPanel, Panel } from './components/primitives'
import { Verdict } from './views/Verdict'
import { Reviews } from './views/Reviews'
import { Compare } from './views/Compare'
import { Scrape } from './views/Scrape'
import { count, shortDate, signed } from './lib/format'

// Recharts and d3-force are most of the bundle and neither is needed to paint
// the verdict, which is the view people arrive for. They load with their tabs.
const Network = lazy(() => import('./views/Network').then((m) => ({ default: m.Network })))
const Timeline = lazy(() => import('./views/Timeline').then((m) => ({ default: m.Timeline })))

type Screen = 'datasets' | 'run' | 'runs' | 'compare' | 'scrape'
type Tab = 'verdict' | 'reviews' | 'network' | 'timeline'

const TABS: { key: Tab; label: string }[] = [
  { key: 'verdict', label: 'Verdict' },
  { key: 'reviews', label: 'Reviews' },
  { key: 'network', label: 'Network' },
  { key: 'timeline', label: 'Timeline' },
]

export default function App() {
  const [screen, setScreen] = useState<Screen>('datasets')
  const [runId, setRunId] = useState<string | null>(null)
  const [tab, setTab] = useState<Tab>('verdict')
  const [theme, setTheme] = useTheme()
  // Set when a scrape finishes: the picker opens on the corpus it produced.
  const [pendingDataset, setPendingDataset] = useState<string | null>(null)

  const health = useAsync(() => api.health(), [])
  const runs = useAsync(() => api.runs(), [screen], screen === 'runs' || screen === 'compare')

  // Keep the Runs list live while anything is in flight, so progress, the
  // queue and a cancel show up without pressing Refresh.
  const inFlight = screen === 'runs' && (runs.data ?? []).some((r) => r.status === 'queued' || r.status === 'running')
  const reloadRuns = runs.reload
  useEffect(() => {
    if (!inFlight) return
    const timer = setInterval(reloadRuns, 3000)
    return () => clearInterval(timer)
  }, [inFlight, reloadRuns])

  // Deep links: /?run=run-2026…#reviews keeps a finding shareable.
  useEffect(() => {
    const params = new URLSearchParams(window.location.search)
    const initial = params.get('run')
    if (initial) {
      setRunId(initial)
      setScreen('run')
    }
    const hash = window.location.hash.replace('#', '') as Tab
    if (TABS.some((t) => t.key === hash)) setTab(hash)

    // A deep link pasted into a tab that already has the app open changes only
    // the hash, which reloads nothing; follow it. (`replaceState` below does
    // not fire this event, so the two cannot chase each other.)
    const follow = () => {
      const next = window.location.hash.replace('#', '') as Tab
      if (TABS.some((t) => t.key === next)) setTab(next)
    }
    window.addEventListener('hashchange', follow)
    return () => window.removeEventListener('hashchange', follow)
  }, [])

  useEffect(() => {
    const url = new URL(window.location.href)
    if (runId && screen === 'run') {
      url.searchParams.set('run', runId)
      url.hash = tab
    } else {
      url.searchParams.delete('run')
      url.hash = ''
    }
    window.history.replaceState(null, '', url)
  }, [runId, screen, tab])

  const open = useCallback((id: string) => {
    setRunId(id)
    setScreen('run')
    setTab('verdict')
  }, [])

  return (
    <div className="min-h-screen flex flex-col">
      <header className="border-b border-rule bg-surface sticky top-0 z-30">
        <div className="px-4 sm:px-5 h-14 flex items-center gap-4">
          <Wordmark />
          <nav className="flex items-center gap-0.5" aria-label="Sections">
            {(
              [
                ['datasets', 'Datasets'],
                ['runs', 'Runs'],
                ['compare', 'Compare'],
                ['scrape', 'Scrape'],
              ] as [Screen, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                onClick={() => setScreen(key)}
                aria-current={screen === key ? 'page' : undefined}
                className={`px-2.5 py-1 text-xs rounded-[2px] transition-colors ${
                  screen === key ? 'text-ink bg-raised' : 'text-muted hover:text-ink'
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-4">
            {health.data && (
              <span
                className="hidden md:block text-[11px] text-muted num"
                title={
                  health.data.instrument.built
                    ? `Instrument trained ${shortDate(health.data.instrument.trained_at)}`
                    : (health.data.instrument.message ?? '')
                }
              >
                {health.data.instrument.built ? health.data.instrument.id : 'no instrument'}
              </span>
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

      <main className="flex-1 p-4 sm:p-5 min-w-0 max-w-[1400px] w-full mx-auto">
        {screen === 'datasets' && (
          <ErrorBoundary label="The dataset picker">
            <DatasetPicker onStarted={open} highlight={pendingDataset} />
          </ErrorBoundary>
        )}
        {screen === 'runs' && (
          <ErrorBoundary label="The run list" onReset={runs.reload}>
            <RunList runs={runs.data ?? []} loading={runs.loading} onOpen={open} onRefresh={runs.reload} />
          </ErrorBoundary>
        )}
        {screen === 'compare' && (
          <ErrorBoundary label="The comparison" onReset={runs.reload}>
            <Compare runs={runs.data ?? []} onOpen={open} />
          </ErrorBoundary>
        )}
        {screen === 'scrape' && (
          <ErrorBoundary label="Scraping">
            <Scrape
              onStarted={(datasetId) => {
                setPendingDataset(datasetId)
                setScreen('datasets')
              }}
            />
          </ErrorBoundary>
        )}
        {screen === 'run' && runId && (
          <ErrorBoundary key={runId} label="This run">
            <RunScreen runId={runId} tab={tab} setTab={setTab} />
          </ErrorBoundary>
        )}
      </main>

      <footer className="border-t border-rule bg-surface px-4 sm:px-5 py-3">
        <p className="text-[11px] text-muted leading-relaxed max-w-4xl">
          TrustLens reports a statistical likelihood, not a finding of fraud. A low credibility weight
          means the system observed patterns that often accompany inauthentic reviews; it does not
          establish that any person acted dishonestly. Reviewer identifiers are pseudonymised
          throughout, and every corpus is used under the licence shown with it.
        </p>
      </footer>
    </div>
  )
}

function RunScreen({ runId, tab, setTab }: { runId: string; tab: Tab; setTab: (tab: Tab) => void }) {
  const status = useAsync(() => api.run(runId), [runId])
  const state = status.data?.status
  const reload = status.reload

  // Poll while the run is in flight, then stop: a finished run never changes.
  //
  // Keyed on the run's state alone, and on an interval rather than a chain of
  // timeouts. It used to depend on `progress` too and re-arm a single timeout:
  // when two consecutive polls reported the same percentage — which happens
  // whenever a stage takes longer than the poll interval, and immediately at
  // the 8% hand-off into extraction when the caches are warm — the effect saw
  // unchanged dependencies, never re-ran, and the poll loop died silently with
  // the bar frozen while the run carried on to completion server-side.
  useEffect(() => {
    if (state !== 'queued' && state !== 'running') return
    const timer = setInterval(reload, 1500)
    return () => clearInterval(timer)
  }, [state, reload])

  const report = useAsync(() => api.report(runId), [runId], state === 'done')

  if (status.error) return <ErrorState error={status.error} onRetry={status.reload} />
  if (!status.data) {
    return (
      <Panel title="Loading run">
        <LoadingPanel label="Loading run" rows={4} />
      </Panel>
    )
  }
  if (status.data.status !== 'done') return <RunProgress run={status.data} onChanged={status.reload} />
  if (report.error) return <ErrorState error={report.error} onRetry={report.reload} />
  if (!report.data) {
    return (
      <Panel title="Loading results">
        <LoadingPanel label="Loading results" rows={6} />
      </Panel>
    )
  }

  const data = report.data
  return (
    <div className="space-y-3.5">
      <div className="flex items-end justify-between gap-4 flex-wrap border-b border-rule pb-2.5">
        <div className="min-w-0">
          <h1 className="text-base text-ink truncate">
            {data.dataset.display_name}{' '}
            <span className="text-muted">/ {data.dataset.slice_label}</span>
          </h1>
          <p className="text-[11px] text-muted mt-0.5 num">
            {count(data.verdict.n)} reviews · Δ {signed(data.verdict.manipulation_index, 4)} ·{' '}
            {data.plan.tier.level} confidence · {runId}
          </p>
        </div>
        <div className="flex items-center gap-1.5">
          <a href={api.exportUrl(runId, 'csv')} download>
            <Button>Export CSV</Button>
          </a>
          <a href={api.exportUrl(runId, 'pdf')} download>
            <Button>Export PDF</Button>
          </a>
        </div>
      </div>

      <nav className="flex gap-0.5 -mb-px" aria-label="Views">
        {TABS.map((entry) => (
          <button
            key={entry.key}
            onClick={() => setTab(entry.key)}
            aria-current={tab === entry.key ? 'page' : undefined}
            className={`px-3 py-2 text-xs border-b-2 transition-colors ${
              tab === entry.key ? 'border-ink text-ink' : 'border-transparent text-muted hover:text-ink'
            }`}
          >
            {entry.label}
          </button>
        ))}
      </nav>

      <div className="animate-fade-up">
        <ErrorBoundary key={tab} label={`The ${tab} view`}>
        {tab === 'verdict' && <Verdict report={data} onOpenReviews={() => setTab('reviews')} />}
        {tab === 'reviews' && <Reviews runId={runId} templateWarning={data.template?.warning ?? null} />}
        {tab === 'network' && (
          <Suspense fallback={<Panel title="Network"><LoadingPanel label="Loading the graph" rows={6} /></Panel>}>
            <Network network={data.network} />
          </Suspense>
        )}
        {tab === 'timeline' && (
          <Suspense fallback={<Panel title="Timeline"><LoadingPanel label="Loading the timeline" rows={6} /></Panel>}>
            <Timeline timeline={data.timeline} />
          </Suspense>
        )}
        </ErrorBoundary>
      </div>
    </div>
  )
}

function RunList({
  runs,
  loading,
  onOpen,
  onRefresh,
}: {
  runs: RunStatus[]
  loading: boolean
  onOpen: (runId: string) => void
  onRefresh: () => void
}) {
  if (loading && runs.length === 0) {
    return (
      <Panel title="Runs">
        <LoadingPanel label="Loading runs" rows={5} />
      </Panel>
    )
  }
  if (runs.length === 0) {
    return (
      <Panel title="Runs">
        <EmptyState
          title="No runs yet"
          body="Pick a dataset and press Analyse. Every run is kept, so results can be compared later."
        />
      </Panel>
    )
  }
  return (
    <Panel
      title="Runs"
      hint="Every analysis is stored. Re-running a slice is always an explicit action, never automatic."
      actions={<Button onClick={onRefresh}>Refresh</Button>}
      bodyClassName="overflow-x-auto"
    >
      <table className="w-full text-xs min-w-[44rem]">
        <thead>
          <tr className="text-left text-muted border-b border-rule">
            <th className="font-normal py-2">Corpus</th>
            <th className="font-normal">Status</th>
            <th className="font-normal text-right">n</th>
            <th className="font-normal text-right">Δ</th>
            <th className="font-normal text-right">E</th>
            <th className="font-normal">Tier</th>
            <th className="font-normal">Finished</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr key={run.run_id} className="border-b border-rule-soft/60">
              <td className="py-1.5">
                <button onClick={() => onOpen(run.run_id)} className="text-ink hover:underline text-left">
                  {run.summary?.dataset ?? run.dataset_id}
                </button>
                <span className="text-muted"> / {run.summary?.slice ?? run.slice_id}</span>
              </td>
              <td className={run.status === 'failed' ? 'text-alert' : 'text-muted'}>
                <div className="flex items-center gap-2 flex-wrap">
                  <span>
                    {run.status === 'running'
                      ? `${run.stage} ${Math.round(run.progress * 100)}%`
                      : run.status === 'queued' && run.queue?.running
                        ? `queued · ${run.queue.ahead} ahead`
                        : run.status}
                  </span>
                  <CancelControl run={run} onChanged={onRefresh} />
                </div>
              </td>
              <td className="num text-right">{run.summary ? count(run.summary.n) : '—'}</td>
              <td className="num text-right text-ink">{run.summary ? signed(run.summary.delta, 4) : '—'}</td>
              <td className="num text-right">{run.summary ? run.summary.exposure?.toFixed(4) : '—'}</td>
              <td className="text-muted">{run.summary?.tier.level ?? '—'}</td>
              <td className="text-muted">{shortDate(run.finished_at)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Panel>
  )
}

function Wordmark() {
  return (
    <span className="flex items-center gap-2 shrink-0">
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

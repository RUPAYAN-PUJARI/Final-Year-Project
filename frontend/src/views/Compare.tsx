import { useEffect, useMemo, useState } from 'react'
import { api } from '../lib/api'
import type { Comparison, ComparisonRow, RunStatus } from '../lib/api'
import { useAsync } from '../lib/hooks'
import { DensityStrip } from '../components/DensityStrip'
import { EmptyState, ErrorState, LoadingPanel, Panel } from '../components/primitives'
import { count, fixed, shortDate, signed } from '../lib/format'

/**
 * The comparison view (SPEC_v3 §6.4).
 *
 * Comparability is enforced, not captioned. The first selected run is the
 * reference; any run measured with different evidence, or by a different
 * instrument, is marked and visually de-emphasised, and the warning says
 * exactly what differs. Nobody — including the author at 2am before
 * submission — should be able to read a spurious ranking off this screen.
 */
export function Compare({ runs, onOpen }: { runs: RunStatus[]; onOpen: (runId: string) => void }) {
  const finished = useMemo(() => runs.filter((r) => r.status === 'done' && r.summary), [runs])
  const [selected, setSelected] = useState<string[]>([])

  // Open on a pair that can actually be compared. Taking the first two runs
  // reliably picked a corpus's own-capability run beside its common-plan one —
  // the same corpus twice, measured two ways — so the view always opened on
  // "these cannot be compared" and looked broken.
  useEffect(() => {
    if (selected.length > 0 || finished.length < 2) return
    const byPlan = new Map<string, RunStatus[]>()
    for (const run of finished) {
      const plan = run.summary!.plan_id
      byPlan.set(plan, [...(byPlan.get(plan) ?? []), run])
    }
    const comparable = [...byPlan.values()].find((group) => group.length >= 2)
    const pair = comparable ?? finished
    setSelected(pair.slice(0, 2).map((r) => r.run_id))
  }, [finished, selected.length])

  const comparison = useAsync(() => api.compare(selected), [selected.join(',')], selected.length >= 2)
  const referencePlan =
    finished.find((r) => r.run_id === selected[0])?.summary?.plan_id ?? null

  if (finished.length < 2) {
    return (
      <Panel title="Compare runs">
        <EmptyState
          title="Two finished runs are needed"
          body="Analyse a second corpus, or the same corpus at a different sample size, and they can be compared here."
        />
      </Panel>
    )
  }

  const toggle = (runId: string) =>
    setSelected((current) =>
      current.includes(runId) ? current.filter((r) => r !== runId) : [...current, runId],
    )

  return (
    <div className="space-y-3.5">
      <Panel
        title="Select runs"
        hint="The first one selected is the reference every other run is judged against."
      >
        <ul className="space-y-1.5">
          {finished.map((run) => {
            const index = selected.indexOf(run.run_id)
            const plan = run.summary!.plan_id
            // Whether a run can join the comparison is decided by its evidence,
            // so the evidence is on the row rather than discovered afterwards.
            const matches = referencePlan === null || plan === referencePlan
            return (
              <li key={run.run_id}>
                <label
                  className={`flex items-baseline gap-2.5 text-xs cursor-pointer ${
                    matches ? '' : 'opacity-60'
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={index >= 0}
                    onChange={() => toggle(run.run_id)}
                    className="translate-y-px"
                  />
                  <span className="text-ink">{run.summary!.dataset}</span>
                  <span className="text-muted">{run.summary!.slice}</span>
                  <span className="num text-muted">n={count(run.summary!.n)}</span>
                  <span className="num text-muted">Δ {signed(run.summary!.delta, 4)}</span>
                  <span
                    className="text-[10px] text-muted border border-rule-soft px-1 rounded-[2px] num"
                    title={`Feature plan ${plan}. Only runs on the same plan measure the same thing.`}
                  >
                    {run.families ? 'text only' : `${run.summary!.active.length} features`}
                  </span>
                  {index === 0 ? (
                    <span className="text-[10px] text-ink border border-rule px-1 rounded-[2px]">reference</span>
                  ) : (
                    !matches && (
                      <span className="text-[10px] text-alert" title="Measured with different evidence">
                        different evidence
                      </span>
                    )
                  )}
                  <span className="text-faint">{shortDate(run.finished_at)}</span>
                </label>
              </li>
            )
          })}
        </ul>
      </Panel>

      {selected.length < 2 ? (
        <Panel>
          <EmptyState title="Select at least two runs" body="Tick two or more of the runs above." />
        </Panel>
      ) : comparison.error ? (
        <ErrorState error={comparison.error} onRetry={comparison.reload} />
      ) : !comparison.data ? (
        <Panel>
          <LoadingPanel label="Comparing" rows={4} />
        </Panel>
      ) : (
        <ComparisonTable comparison={comparison.data} onOpen={onOpen} />
      )}
    </div>
  )
}

function ComparisonTable({ comparison, onOpen }: { comparison: Comparison; onOpen: (runId: string) => void }) {
  return (
    <div className="space-y-3.5">
      <div
        className={`border rounded-panel p-4 ${
          comparison.comparable ? 'border-rule bg-surface' : 'border-alert/45 bg-alert/5'
        }`}
      >
        <h2 className={`text-[13px] ${comparison.comparable ? 'text-ink' : 'text-alert'}`}>
          {comparison.comparable ? 'These runs are comparable' : 'These runs are not comparable'}
        </h2>
        <p className="text-xs text-ink-soft mt-1.5 leading-relaxed">{comparison.headline}</p>
        {comparison.warnings.length > 0 && (
          <ul className="mt-2.5 space-y-1 text-[11px] text-alert leading-relaxed">
            {comparison.warnings.map((w) => (
              <li key={w}>— {w}</li>
            ))}
          </ul>
        )}
        {comparison.notices.length > 0 && (
          <ul className="mt-2.5 space-y-1 text-[11px] text-muted leading-relaxed">
            {comparison.notices.map((n) => (
              <li key={n}>— {n}</li>
            ))}
          </ul>
        )}
      </div>

      <Panel title="Side by side" bodyClassName="overflow-x-auto">
        <table className="w-full text-xs min-w-[40rem]">
          <thead>
            <tr className="text-left text-muted border-b border-rule">
              <th className="font-normal py-2">Measure</th>
              {comparison.runs.map((run) => (
                <th key={run.run_id} className={`font-normal py-2 ${run.comparable ? '' : 'opacity-45'}`}>
                  <button onClick={() => onOpen(run.run_id)} className="text-ink hover:underline text-left">
                    {run.dataset}
                  </button>
                  <div className="text-[10px] text-muted">{run.slice}</div>
                  {!run.comparable && (
                    <div className="text-[10px] text-alert mt-0.5">not comparable</div>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <Row label="Δ  manipulation index" runs={comparison.runs} render={(r) => signed(r.delta, 4)} emphasis />
            <Row
              label="95% interval"
              runs={comparison.runs}
              render={(r) => (r.delta_ci ? `[${signed(r.delta_ci[0], 3)}, ${signed(r.delta_ci[1], 3)}]` : '—')}
            />
            <Row label="E  exposure" runs={comparison.runs} render={(r) => fixed(r.exposure, 4)} />
            <Row label="S_naive" runs={comparison.runs} render={(r) => signed(r.naive, 4)} />
            <Row label="S_trust" runs={comparison.runs} render={(r) => signed(r.trust_weighted, 4)} />
            <Row label="n  reviews" runs={comparison.runs} render={(r) => count(r.n)} />
            <Row
              label="Sample"
              runs={comparison.runs}
              render={(r) => (r.sample_size_requested === null ? 'full slice' : count(r.sample_size_requested))}
            />
            <Row label="Confidence tier" runs={comparison.runs} render={(r) => r.tier.level} />
            <Row
              label="Active families"
              runs={comparison.runs}
              render={(r) =>
                Object.entries(r.families)
                  .map(([family, status]) => `${family[0].toUpperCase()}:${status.slice(0, 4)}`)
                  .join('  ')
              }
            />
            <Row label="Features" runs={comparison.runs} render={(r) => `${r.active.length} / ${r.features_total ?? 37}`} />
            <Row label="Instrument" runs={comparison.runs} render={(r) => r.instrument_id} />
            <Row label="Licence" runs={comparison.runs} render={(r) => r.licence} />
          </tbody>
        </table>
      </Panel>

      <OverlaidStrips runs={comparison.runs} />
    </div>
  )
}

function Row({
  label,
  runs,
  render,
  emphasis = false,
}: {
  label: string
  runs: ComparisonRow[]
  render: (run: ComparisonRow) => string
  emphasis?: boolean
}) {
  return (
    <tr className="border-b border-rule-soft/60">
      <th scope="row" className="font-normal text-left text-muted py-1.5 pr-4 whitespace-nowrap">
        {label}
      </th>
      {runs.map((run) => (
        <td
          key={run.run_id}
          className={`num py-1.5 pr-4 ${emphasis ? 'text-[15px] text-ink' : 'text-ink-soft'} ${
            run.comparable ? '' : 'opacity-45'
          }`}
        >
          {render(run)}
        </td>
      ))}
    </tr>
  )
}

/** Overlaid density strips (§6.4): the shapes, not just the summary numbers. */
function OverlaidStrips({ runs }: { runs: ComparisonRow[] }) {
  const reports = useAsync(() => Promise.all(runs.map((r) => api.report(r.run_id))), [runs.map((r) => r.run_id).join(',')])
  return (
    <Panel
      title="Credibility, side by side"
      hint="Each corpus's weights on the same axis. A second mass on the left is what contamination looks like."
    >
      {reports.error ? (
        <ErrorState error={reports.error} onRetry={reports.reload} />
      ) : !reports.data ? (
        <LoadingPanel label="Loading strips" rows={runs.length * 2} />
      ) : (
        <div className="space-y-4">
          {reports.data.map((report, i) => (
            <div key={runs[i].run_id} className={runs[i].comparable ? '' : 'opacity-45'}>
              <div className="flex items-baseline justify-between gap-3">
                <span className="text-xs text-ink">{runs[i].dataset}</span>
                <span className="num text-[11px] text-muted">
                  Δ {signed(runs[i].delta, 4)} · n {count(runs[i].n)} · tier {runs[i].tier.level}
                </span>
              </div>
              <DensityStrip weights={report.strip} compact showAxis={i === reports.data!.length - 1} />
            </div>
          ))}
        </div>
      )}
    </Panel>
  )
}

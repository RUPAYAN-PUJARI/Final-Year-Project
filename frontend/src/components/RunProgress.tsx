import { useState } from 'react'
import { api } from '../lib/api'
import type { RunStatus } from '../lib/api'
import { Button, Panel } from './primitives'

/**
 * A run in flight (SPEC_v3 §4, §6.5).
 *
 * The four stages are named and the current one says what it is doing, because
 * a long unexplained spinner reads as a hang. On a large sample embedding and
 * token-surprisal scoring each take tens of minutes, so their step reports how
 * far it has got and roughly how long is left.
 *
 * A waiting run says what it is waiting behind — one analysis runs at a time —
 * and any run in flight can be cancelled. Work it had finished (embeddings,
 * surprisal scores) is cached, so starting it again later is quicker.
 */

const STAGES = [
  { key: 'loading', label: 'Loading', hint: 'reading the corpus and sampling it' },
  { key: 'extracting', label: 'Extracting', hint: 'embeddings, token surprisal, feature families' },
  { key: 'scoring', label: 'Scoring', hint: 'credibility model' },
  { key: 'aggregating', label: 'Aggregating', hint: 'Δ, exposure, bootstrap interval' },
]

export function RunProgress({ run, onChanged }: { run: RunStatus; onChanged?: () => void }) {
  const index = STAGES.findIndex((s) => s.key === run.stage)
  const percent = Math.round((run.progress ?? 0) * 100)
  const waiting = run.status === 'queued'

  if (run.status === 'failed') {
    return (
      <Panel title="This run failed">
        <p className="text-xs text-alert leading-relaxed">{run.error ?? 'No reason was recorded.'}</p>
        <p className="text-[11px] text-muted mt-2 leading-relaxed">
          The run is kept with its error so it can be read later. Nothing partial was written as a
          result.
        </p>
      </Panel>
    )
  }

  if (run.status === 'cancelled') {
    return (
      <Panel title="This run was cancelled">
        <p className="text-xs text-ink-soft leading-relaxed">{run.message ?? 'Cancelled.'}</p>
        <p className="text-[11px] text-muted mt-2 leading-relaxed">
          No result was written. Embeddings and surprisal scores it had already computed are cached,
          so analysing this corpus again picks up from them rather than from the start.
        </p>
      </Panel>
    )
  }

  return (
    <Panel
      title={`${waiting ? 'Waiting to analyse' : 'Analysing'} ${run.dataset_id} / ${run.slice_id}`}
      hint={run.sample_size ? `${run.sample_size.toLocaleString('en-GB')}-review sample, seed ${run.seed}` : `whole slice, seed ${run.seed}`}
      actions={<CancelControl run={run} onChanged={onChanged} />}
    >
      {waiting && <QueueNote run={run} />}

      <div className="h-1 bg-rule-soft rounded-[1px] overflow-hidden" role="progressbar"
           aria-valuenow={percent} aria-valuemin={0} aria-valuemax={100}>
        <div className="h-full bg-ink transition-[width] duration-500 ease-out" style={{ width: `${percent}%` }} />
      </div>

      <ol className="mt-4 space-y-2.5">
        {STAGES.map((stage, i) => {
          const state = run.stage === 'done' || i < index ? 'done' : i === index ? 'current' : 'todo'
          return (
            <li key={stage.key} className="flex items-baseline gap-3">
              <span
                aria-hidden
                className={`w-2 h-2 shrink-0 rounded-[1px] translate-y-px ${
                  state === 'done' ? 'bg-ink' : state === 'current' ? 'bg-ink animate-pulse' : 'bg-rule'
                }`}
              />
              <span className={`text-xs ${state === 'todo' ? 'text-faint' : 'text-ink'}`}>{stage.label}</span>
              <span className="text-[11px] text-muted leading-snug">
                {state === 'current' ? (run.message ?? stage.hint) : stage.hint}
              </span>
            </li>
          )
        })}
      </ol>

      <p className="num text-[11px] text-muted mt-3.5">
        {percent}% · {run.status}
      </p>
    </Panel>
  )
}

/** Why a queued run sits at 0%, so it cannot be mistaken for a stuck one. */
function QueueNote({ run }: { run: RunStatus }) {
  const queue = run.queue
  const resumed = run.message?.startsWith('Resumed') || run.message?.startsWith('Interrupted')
  return (
    <div className="mb-3.5 border border-rule rounded-[2px] p-2.5 text-[11px] leading-relaxed">
      {queue?.running ? (
        <p className="text-ink-soft">
          One analysis runs at a time. This one starts when{' '}
          <span className="num">{queue.running}</span> finishes
          {queue.ahead > 1 ? `, after ${queue.ahead - 1} more ahead of it` : ''}.
        </p>
      ) : (
        <p className="text-ink-soft">Starting…</p>
      )}
      {resumed && <p className="text-muted mt-1">{run.message}</p>}
    </div>
  )
}

/**
 * Stop the run, in two steps. Inline rather than a browser dialog, so the
 * question sits beside what it is about.
 */
export function CancelControl({ run, onChanged }: { run: RunStatus; onChanged?: () => void }) {
  const [confirming, setConfirming] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  if (run.status !== 'queued' && run.status !== 'running') return null
  if (run.message === 'Cancelling…') {
    return <span className="text-[11px] text-muted">Cancelling…</span>
  }

  const cancel = async () => {
    setBusy(true)
    setError(null)
    try {
      await api.cancelRun(run.run_id)
      setConfirming(false)
      onChanged?.()
    } catch (err) {
      setError(err instanceof Error ? ((err as { detail?: string }).detail ?? err.message) : String(err))
    } finally {
      setBusy(false)
    }
  }

  if (!confirming) {
    return <Button onClick={() => setConfirming(true)}>Cancel</Button>
  }
  return (
    <div className="flex items-center gap-1.5 flex-wrap" role="group" aria-label="Confirm cancelling">
      <span className="text-[11px] text-muted hidden sm:inline">Stop this analysis?</span>
      <Button onClick={cancel} disabled={busy}>
        {busy ? 'Stopping…' : 'Stop it'}
      </Button>
      <Button onClick={() => setConfirming(false)} disabled={busy}>
        Keep going
      </Button>
      {error && <span className="text-[11px] text-alert">{error}</span>}
    </div>
  )
}

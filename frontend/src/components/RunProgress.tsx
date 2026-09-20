import type { RunStatus } from '../lib/api'
import { Panel } from './primitives'

/**
 * A run in flight (SPEC_v3 §4, §6.5).
 *
 * The four stages are named and the current one says what it is doing, because
 * a long unexplained spinner reads as a hang. Perplexity scoring alone can run
 * for minutes on a large sample, and the reader should be able to see that it
 * is progressing rather than stuck.
 */

const STAGES = [
  { key: 'loading', label: 'Loading', hint: 'reading the corpus and sampling it' },
  { key: 'extracting', label: 'Extracting', hint: 'embeddings, token surprisal, feature families' },
  { key: 'scoring', label: 'Scoring', hint: 'credibility model' },
  { key: 'aggregating', label: 'Aggregating', hint: 'Δ, exposure, bootstrap interval' },
]

export function RunProgress({ run }: { run: RunStatus }) {
  const index = STAGES.findIndex((s) => s.key === run.stage)
  const percent = Math.round((run.progress ?? 0) * 100)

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

  return (
    <Panel
      title={`Analysing ${run.dataset_id} / ${run.slice_id}`}
      hint={run.sample_size ? `${run.sample_size.toLocaleString('en-GB')}-review sample, seed ${run.seed}` : `whole slice, seed ${run.seed}`}
    >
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

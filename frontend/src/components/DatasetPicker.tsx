import { useState } from 'react'
import { api } from '../lib/api'
import type { Catalogue, DatasetCard } from '../lib/api'
import { useAsync } from '../lib/hooks'
import { Button, EmptyState, ErrorState, LoadingPanel, Panel, Tag } from './primitives'
import { FamilyIndicators } from './FamilyIndicators'
import { count } from '../lib/format'

/**
 * The dataset picker (SPEC_v3 §6.2).
 *
 * Each corpus is a card, not a row in a dropdown: the licence and the four
 * family indicators have to be visible *before* Analyse is pressed, because
 * they determine what the result can mean. Slice and sample size appear once a
 * corpus is chosen, and there is one primary action.
 *
 * Corpora withheld for want of a verified licence are listed at the bottom with
 * the reason. They are not selectable, but hiding them entirely would make the
 * catalogue look shorter than it is.
 */

export function DatasetPicker({ onStarted }: { onStarted: (runId: string) => void }) {
  const catalogue = useAsync(() => api.catalogue(), [])
  const [selected, setSelected] = useState<string | null>(null)

  if (catalogue.error) return <ErrorState error={catalogue.error} onRetry={catalogue.reload} />
  if (!catalogue.data) {
    return (
      <Panel title="Datasets">
        <LoadingPanel label="Loading the catalogue" rows={5} />
      </Panel>
    )
  }

  const data: Catalogue = catalogue.data
  return (
    <div className="space-y-3.5">
      {!data.instrument_built && (
        <Panel title="No instrument has been built">
          <p className="text-xs text-ink-soft leading-relaxed">
            The models that score a corpus have not been trained yet. Datasets are listed, but a run
            cannot start.
          </p>
          <pre className="num text-[11px] bg-ground border border-rule rounded-[2px] p-3 mt-3 overflow-x-auto">
            python -m src.cli instrument build
          </pre>
        </Panel>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3.5">
        {data.datasets.map((entry) => (
          <DatasetEntry
            key={entry.id}
            entry={entry}
            sampleSizes={data.sample_sizes}
            selected={selected === entry.id}
            disabled={!data.instrument_built}
            onSelect={() => setSelected(selected === entry.id ? null : entry.id)}
            onStarted={onStarted}
          />
        ))}
      </div>

      <UploadCard onUploaded={catalogue.reload} />

      {data.withheld.length > 0 && (
        <Panel
          title="Withheld from the picker"
          hint="A corpus without a verified licence cannot be analysed here, whatever it contains."
        >
          <ul className="space-y-2.5">
            {data.withheld.map((entry) => (
              <li key={entry.id} className="text-xs">
                <span className="text-ink">{entry.display_name}</span>{' '}
                <span className="num text-muted">({entry.licence})</span>
                <p className="text-muted mt-0.5 leading-relaxed">{entry.reason}</p>
              </li>
            ))}
          </ul>
        </Panel>
      )}
    </div>
  )
}

function DatasetEntry({
  entry,
  sampleSizes,
  selected,
  disabled,
  onSelect,
  onStarted,
}: {
  entry: DatasetCard
  sampleSizes: number[]
  selected: boolean
  disabled: boolean
  onSelect: () => void
  onStarted: (runId: string) => void
}) {
  const [slice, setSlice] = useState(entry.slices[0]?.id ?? 'all')
  const [sample, setSample] = useState<number | 'all'>(sampleSizes[0] ?? 'all')
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const start = async () => {
    setStarting(true)
    setError(null)
    try {
      const run = await api.startRun({ dataset_id: entry.id, slice_id: slice, sample_size: sample })
      onStarted(run.run_id)
    } catch (err) {
      setError(err instanceof Error ? ((err as { detail?: string }).detail ?? err.message) : String(err))
      setStarting(false)
    }
  }

  return (
    <Panel
      className={selected ? 'ring-1 ring-ink' : ''}
      title={
        <button onClick={onSelect} className="text-left hover:underline" aria-expanded={selected}>
          {entry.display_name}
        </button>
      }
      hint={entry.description}
      actions={<Tag>{entry.source}</Tag>}
    >
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <FamilyIndicators families={entry.families} tier={entry.tier} />
        <span className="num text-[11px] text-muted">{count(entry.approx_size)} reviews</span>
      </div>

      <dl className="mt-3 pt-3 border-t border-rule-soft grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-[11px]">
        <dt className="text-muted">Licence</dt>
        <dd className="text-ink" title={entry.licence_source}>
          {entry.licence}
        </dd>
        <dt className="text-muted">Cite</dt>
        <dd className="text-ink-soft leading-snug">{entry.citation}</dd>
        <dt className="text-muted">Data</dt>
        <dd className="text-ink-soft">{entry.availability}</dd>
      </dl>

      {entry.notes.length > 0 && (
        <ul className="mt-2.5 space-y-1 text-[11px] text-muted leading-relaxed">
          {entry.notes.map((note) => (
            <li key={note}>— {note}</li>
          ))}
        </ul>
      )}

      {selected && (
        <div className="mt-3.5 pt-3.5 border-t border-rule-soft space-y-3">
          <div className="flex flex-wrap items-end gap-4">
            {entry.slices.length > 1 && (
              <label className="text-[11px] text-muted">
                <span className="block label mb-1">Slice</span>
                <select
                  value={slice}
                  onChange={(e) => setSlice(e.target.value)}
                  className="text-xs bg-surface border border-rule rounded-[2px] px-2 py-1 text-ink"
                >
                  {entry.slices.map((s) => (
                    <option key={s.id} value={s.id}>
                      {s.label} ({count(s.approx_size)}){s.cached ? ' · cached' : ''}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <div>
              <span className="block label mb-1">Sample size</span>
              <div className="flex items-center gap-1.5">
                {[...sampleSizes, 'all' as const].map((size) => (
                  <Button key={String(size)} active={sample === size} onClick={() => setSample(size)}>
                    {size === 'all' ? 'all' : count(size)}
                  </Button>
                ))}
              </div>
            </div>
            <div className="ml-auto">
              <button
                onClick={start}
                disabled={disabled || starting}
                className="text-xs px-3 py-1.5 border border-ink bg-ink text-ground rounded-[2px] disabled:opacity-40 disabled:cursor-not-allowed hover:opacity-90 transition-opacity"
              >
                {starting ? 'Starting…' : 'Analyse'}
              </button>
            </div>
          </div>
          <p className="text-[11px] text-muted leading-relaxed">
            Δ measured on a sample is a claim about that sample. The run records its size and seed.
          </p>
          {error && <p className="text-[11px] text-alert leading-relaxed">{error}</p>}
        </div>
      )}
    </Panel>
  )
}

function UploadCard({ onUploaded }: { onUploaded: () => void }) {
  const [open, setOpen] = useState(false)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  const submit = async (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setBusy(true)
    setError(null)
    setMessage(null)
    try {
      const card = await api.upload(new FormData(event.currentTarget))
      setMessage(
        card.withheld_reason
          ? `Uploaded, but withheld: ${card.withheld_reason}`
          : `Uploaded as “${card.display_name}”. It supports ${card.families
              .filter((f) => f.status !== 'unavailable')
              .map((f) => f.family)
              .join(', ')}.`,
      )
      onUploaded()
    } catch (err) {
      setError(err instanceof Error ? ((err as { detail?: string }).detail ?? err.message) : String(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Panel
      title="Analyse your own CSV"
      hint="Columns are matched by name. What the file actually carries decides what can be measured."
      actions={<Button onClick={() => setOpen(!open)}>{open ? 'Close' : 'Upload'}</Button>}
    >
      {open ? (
        <form onSubmit={submit} className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
          <label className="sm:col-span-2">
            <span className="block label mb-1">CSV or TSV file</span>
            <input type="file" name="file" accept=".csv,.tsv" required className="text-xs" />
          </label>
          <label>
            <span className="block label mb-1">Name</span>
            <input name="display_name" required minLength={2} maxLength={80}
                   className="w-full bg-surface border border-rule rounded-[2px] px-2 py-1 text-ink" />
          </label>
          <label>
            <span className="block label mb-1">Licence</span>
            <input name="licence" required placeholder="e.g. CC0-1.0, or your own terms"
                   className="w-full bg-surface border border-rule rounded-[2px] px-2 py-1 text-ink" />
          </label>
          <label>
            <span className="block label mb-1">Where those terms come from</span>
            <input name="licence_source" required placeholder="e.g. our data-sharing agreement"
                   className="w-full bg-surface border border-rule rounded-[2px] px-2 py-1 text-ink" />
          </label>
          <label>
            <span className="block label mb-1">Citation (optional)</span>
            <input name="citation" className="w-full bg-surface border border-rule rounded-[2px] px-2 py-1 text-ink" />
          </label>
          <div className="sm:col-span-2 flex items-center gap-3">
            <Button type="submit" disabled={busy}>
              {busy ? 'Uploading…' : 'Upload'}
            </Button>
            <p className="text-[11px] text-muted">
              An upload with no licence is stored but withheld from the picker, exactly like a public
              corpus without one.
            </p>
          </div>
          {message && <p className="sm:col-span-2 text-[11px] text-ink-soft">{message}</p>}
          {error && <p className="sm:col-span-2 text-[11px] text-alert">{error}</p>}
        </form>
      ) : (
        <EmptyState
          title="Bring your own reviews"
          body="A CSV with review text and a rating is enough. A reviewer id and a date unlock the account-level and timeline evidence; without them the audit is text-only, and the result will say so."
        />
      )}
    </Panel>
  )
}

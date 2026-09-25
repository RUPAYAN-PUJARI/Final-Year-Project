import type { ReactNode } from 'react'
import { DASH } from '../lib/format'

/* ------------------------------------------------------------- surfaces -- */

export function Panel({
  title,
  hint,
  actions,
  children,
  className = '',
  bodyClassName = '',
}: {
  title?: ReactNode
  hint?: ReactNode
  actions?: ReactNode
  children: ReactNode
  className?: string
  bodyClassName?: string
}) {
  return (
    <section
      className={`bg-surface border border-rule rounded-panel ${className}`}
    >
      {(title || actions) && (
        <header className="flex items-start justify-between gap-4 px-4 pt-3 pb-2.5 border-b border-rule-soft">
          <div className="min-w-0">
            {title && <h2 className="text-[13px] leading-5 text-ink">{title}</h2>}
            {hint && <p className="text-xs text-muted mt-0.5 leading-snug">{hint}</p>}
          </div>
          {actions && <div className="shrink-0 flex items-center gap-1.5">{actions}</div>}
        </header>
      )}
      <div className={`px-4 py-3.5 ${bodyClassName}`}>{children}</div>
    </section>
  )
}

/* ---------------------------------------------------------------- stats -- */

export function StatTile({
  label,
  value,
  sub,
  emphasis = false,
  signal = false,
  alert = false,
  title,
}: {
  label: string
  value: string
  sub?: ReactNode
  emphasis?: boolean
  /** Reserved for credibility loss. Do not set this for ordinary emphasis. */
  signal?: boolean
  /** Caution — something needs the reader's attention but is not credibility
   *  loss. Kept distinct so the signal colour keeps meaning one thing. */
  alert?: boolean
  title?: string
}) {
  const tone = signal ? 'text-signal' : alert ? 'text-alert' : 'text-ink'
  return (
    <div className="min-w-0" title={title}>
      <div className="label">{label}</div>
      <div
        className={`num mt-1 tracking-tight ${emphasis ? 'text-[28px] leading-8' : 'text-[20px] leading-7'} ${tone}`}
      >
        {value}
      </div>
      {sub && <div className="text-xs text-muted mt-0.5 leading-snug">{sub}</div>}
    </div>
  )
}

/* --------------------------------------------------------------- badges -- */

const BAND_STYLE: Record<string, string> = {
  credible: 'text-ink border-rule',
  uncertain: 'text-ink-soft border-rule',
  doubtful: 'text-signal border-signal/35',
  low: 'text-signal border-signal/55 bg-signal/8',
}

export function WeightBadge({ band, weight }: { band: string; weight: number | null }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 border px-1.5 py-0.5 rounded-[2px] text-[11px] ${
        BAND_STYLE[band] ?? BAND_STYLE.uncertain
      }`}
      title={`Credibility weight ${weight === null ? DASH : weight.toFixed(3)} — ${band}`}
    >
      <span
        aria-hidden
        className="w-[3px] h-[11px] rounded-[1px]"
        style={{
          background:
            band === 'credible'
              ? 'var(--color-ink)'
              : band === 'uncertain'
                ? 'var(--color-muted)'
                : 'var(--color-signal)',
        }}
      />
      {/* A weight is never exactly zero — the calibrator is bounded — so it must
          not be *displayed* as zero either. Below 0.01 the badge says "<0.01"
          rather than rounding down to a certainty the model does not claim. */}
      <span className="num">
        {weight === null ? DASH : weight > 0 && weight < 0.01 ? '<0.01' : weight.toFixed(2)}
      </span>
    </span>
  )
}

export function Tag({ children }: { children: ReactNode }) {
  return (
    <span className="inline-block border border-rule px-1.5 py-px rounded-[2px] text-[11px] text-muted">
      {children}
    </span>
  )
}

/* --------------------------------------------------------------- states -- */

export function Skeleton({ className = '' }: { className?: string }) {
  return <div className={`skeleton rounded-[2px] ${className}`} aria-hidden />
}

export function LoadingPanel({ label, rows = 3 }: { label: string; rows?: number }) {
  return (
    <div role="status" aria-live="polite" className="space-y-2.5">
      <span className="sr-only">{label}</span>
      {Array.from({ length: rows }, (_, i) => (
        <Skeleton key={i} className="h-4" />
      ))}
    </div>
  )
}

/**
 * Empty and error states name the next action rather than shrugging.
 * A spinner that never resolves tells the reader nothing they can act on.
 */
export function EmptyState({
  title,
  body,
  action,
}: {
  title: string
  body: ReactNode
  action?: ReactNode
}) {
  return (
    <div className="text-center py-10 px-6">
      <div
        aria-hidden
        className="mx-auto mb-4 flex items-end justify-center gap-[3px] h-8 opacity-40"
      >
        {[10, 18, 8, 24, 14, 6, 20].map((h, i) => (
          <span key={i} className="w-[2px] bg-muted" style={{ height: h }} />
        ))}
      </div>
      <h3 className="text-sm text-ink">{title}</h3>
      <p className="text-xs text-muted mt-1.5 max-w-md mx-auto leading-relaxed">{body}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  )
}

export function ErrorState({ error, onRetry }: { error: Error; onRetry?: () => void }) {
  const detail = (error as { detail?: string }).detail
  return (
    <div className="border border-alert/40 bg-alert/5 rounded-panel p-4">
      <h3 className="text-sm text-alert">{error.message}</h3>
      {detail && <p className="text-xs text-ink-soft mt-1.5 leading-relaxed">{detail}</p>}
      {onRetry && (
        <button
          onClick={onRetry}
          className="mt-3 text-xs border border-rule px-2.5 py-1 rounded-[2px] hover:bg-raised transition-colors"
        >
          Try again
        </button>
      )}
    </div>
  )
}

/* -------------------------------------------------------------- controls -- */

export function Button({
  children,
  onClick,
  active = false,
  title,
  disabled = false,
  type = 'button',
}: {
  children: ReactNode
  onClick?: () => void
  active?: boolean
  title?: string
  disabled?: boolean
  type?: 'button' | 'submit'
}) {
  return (
    <button
      type={type}
      onClick={onClick}
      title={title}
      disabled={disabled}
      className={`text-xs px-2.5 py-1 border rounded-[2px] transition-colors disabled:opacity-40 disabled:cursor-not-allowed ${
        active
          ? 'border-ink bg-ink text-ground'
          : 'border-rule text-ink-soft hover:bg-raised hover:text-ink'
      }`}
    >
      {children}
    </button>
  )
}

export function Pagination({
  page,
  pages,
  total,
  onChange,
  noun = 'rows',
}: {
  page: number
  pages: number
  total: number
  onChange: (page: number) => void
  noun?: string
}) {
  if (pages <= 1) {
    return (
      <p className="text-xs text-muted num">
        {total.toLocaleString('en-GB')} {noun}
      </p>
    )
  }
  return (
    <div className="flex items-center justify-between gap-3 flex-wrap">
      <p className="text-xs text-muted num">
        {total.toLocaleString('en-GB')} {noun}
      </p>
      <div className="flex items-center gap-1.5">
        <Button onClick={() => onChange(page - 1)} disabled={page <= 1}>
          ← Prev
        </Button>
        <span className="num text-xs text-muted px-1">
          {page} / {pages}
        </span>
        <Button onClick={() => onChange(page + 1)} disabled={page >= pages}>
          Next →
        </Button>
      </div>
    </div>
  )
}

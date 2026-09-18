/**
 * Number and date formatting.
 *
 * Every numeric string this module produces has a fixed width for a given
 * format, so values line up down a column when set in the tabular monospace.
 * A missing value renders as an em dash, never as "null", "NaN" or "0".
 */

export const DASH = '—'

export function signed(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH
  const sign = value > 0 ? '+' : value < 0 ? '−' : '±'
  return `${sign}${Math.abs(value).toFixed(digits)}`
}

export function fixed(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH
  return value.toFixed(digits)
}

export function percent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH
  return `${(value * 100).toFixed(digits)}%`
}

export function count(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return DASH
  return value.toLocaleString('en-GB')
}

export function shortDate(value: string | null | undefined): string {
  if (!value) return DASH
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return DASH
  return date.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })
}

export function dayLabel(value: string | null | undefined): string {
  if (!value) return DASH
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return DASH
  return date.toLocaleDateString('en-GB', { day: '2-digit', month: 'short' })
}

/** How a Δ should be read aloud, in words rather than sign conventions. */
export function describeDelta(delta: number | null | undefined): string {
  if (delta === null || delta === undefined || !Number.isFinite(delta)) {
    return 'Δ could not be computed for this product.'
  }
  const magnitude = Math.abs(delta)
  const size =
    magnitude < 0.01 ? 'negligible' : magnitude < 0.05 ? 'slight' : magnitude < 0.15 ? 'marked' : 'severe'

  if (magnitude < 0.01) {
    return 'The visible average and the credible average agree. No meaningful distortion detected.'
  }
  if (delta > 0) {
    return `The visible average is ${size}ly more positive than the credible reviews support.`
  }
  return `The visible average is ${size}ly more negative than the credible reviews support — the signature of review bombing.`
}

export const BAND_LABEL: Record<string, string> = {
  credible: 'Credible',
  uncertain: 'Uncertain',
  doubtful: 'Doubtful',
  low: 'Low',
}

/**
 * A weight's position on the ink → signal ramp.
 *
 * Full credibility is ink; credibility loss is the signal colour. Nothing in
 * between introduces a third hue, so the strip reads as one continuous
 * measurement rather than a set of categories.
 */
export function weightColor(w: number): string {
  const clamped = Math.max(0, Math.min(1, w))
  if (clamped >= 0.75) return 'var(--color-ink)'
  if (clamped >= 0.5) return 'var(--color-muted)'
  if (clamped >= 0.25) return 'color-mix(in oklab, var(--color-signal) 55%, var(--color-muted))'
  return 'var(--color-signal)'
}

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value))
}

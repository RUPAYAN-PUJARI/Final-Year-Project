import { useEffect, useRef, useState } from 'react'
import { useMeasure, usePrefersReducedMotion, useThemeTick } from '../lib/hooks'
import { count as fmtCount } from '../lib/format'

/**
 * The credibility density strip — the signature view.
 *
 * Every review in the corpus is one hairline tick, positioned horizontally by
 * its credibility weight: 0 at the left, 1 at the right. Ticks are jittered
 * vertically and drawn semi-transparent, so where many reviews share a weight
 * the marks pile into a solid mass and the *shape* of the corpus's
 * trustworthiness becomes visible before a single aggregate number is read.
 *
 * A clean product is one dense block against the right edge. A manipulated one
 * grows a second, separate cluster on the left — and because the ink-to-signal
 * ramp is the only colour in the interface, that cluster is red without anyone
 * having decided to make it red.
 *
 * Drawn on canvas rather than as SVG nodes: a popular product carries several
 * thousand ticks and the DOM is the wrong place for them.
 */

interface Props {
  weights: number[]
  height?: number
  showAxis?: boolean
  compact?: boolean
}

type Rgb = [number, number, number]

function toRgb(value: string): Rgb {
  const hex = value.trim().replace('#', '')
  const full = hex.length === 3 ? hex.split('').map((c) => c + c).join('') : hex
  const n = parseInt(full, 16)
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255]
}

const mix = (a: Rgb, b: Rgb, t: number): Rgb =>
  [0, 1, 2].map((i) => Math.round(a[i] + (b[i] - a[i]) * t)) as Rgb

/**
 * The ink-to-signal ramp, read from the theme rather than restated here.
 *
 * The strip is the one place the signal colour earns its meaning, so it takes
 * that colour from the same `--color-*` tokens everything else uses. Hardcoding
 * it would mean a palette change silently left this view on the old red, and
 * would need a second copy for dark mode.
 */
function readRamp(): [number, Rgb][] {
  const styles = getComputedStyle(document.documentElement)
  const read = (name: string, fallback: string) =>
    toRgb(styles.getPropertyValue(name).trim() || fallback)
  const ink = read('--color-ink', '#14171c')
  const muted = read('--color-muted', '#6b7482')
  const signal = read('--color-signal', '#c8322a')
  return [
    [0.0, signal],
    [0.25, signal],
    [0.5, mix(signal, muted, 0.5)],
    [0.75, muted],
    [1.0, ink],
  ]
}

function rampColor(w: number, ramp: [number, Rgb][]): string {
  const clamped = Math.max(0, Math.min(1, w))
  let rgb = ramp[ramp.length - 1][1]
  for (let i = 0; i < ramp.length - 1; i++) {
    const [lo, loColor] = ramp[i]
    const [hi, hiColor] = ramp[i + 1]
    if (clamped >= lo && clamped <= hi) {
      rgb = clamped - lo < hi - clamped ? loColor : hiColor
      break
    }
  }
  return rgb.join(', ')
}

/** Deterministic jitter, so the texture does not reshuffle on every render. */
function jitter(index: number): number {
  const x = Math.sin(index * 12.9898) * 43758.5453
  return x - Math.floor(x)
}

export function DensityStrip({ weights, height = 108, showAxis = true, compact = false }: Props) {
  // A report without a strip is a report worth showing anyway: render nothing
  // here rather than throwing and taking the whole view down with it.
  const ticks = Array.isArray(weights) ? weights : []
  const [wrapRef, { width }] = useMeasure<HTMLDivElement>()
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const reducedMotion = usePrefersReducedMotion()
  const theme = useThemeTick()
  const [hover, setHover] = useState<{ x: number; w: number; nearby: number } | null>(null)

  const bandHeight = compact ? 42 : height

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || width === 0) return

    const ramp = readRamp()

    const dpr = window.devicePixelRatio || 1
    canvas.width = Math.floor(width * dpr)
    canvas.height = Math.floor(bandHeight * dpr)
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, width, bandHeight)

    const padding = 1
    const usable = Math.max(width - padding * 2, 1)
    const tickHeight = compact ? 12 : 20
    const span = bandHeight - tickHeight - 8

    let cancelled = false
    const drawUpTo = (limit: number) => {
      for (let i = 0; i < limit; i++) {
        const w = ticks[i]
        const x = padding + Math.max(0, Math.min(1, w)) * usable
        const y = 4 + jitter(i) * span
        ctx.strokeStyle = `rgba(${rampColor(w, ramp)}, 0.5)`
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.moveTo(Math.round(x) + 0.5, y)
        ctx.lineTo(Math.round(x) + 0.5, y + tickHeight)
        ctx.stroke()
      }
    }

    if (reducedMotion || ticks.length < 400) {
      drawUpTo(ticks.length)
      return
    }

    // Ticks arrive in a few frames rather than all at once: it reads as the
    // corpus being measured, and keeps a 6,000-tick draw off the first paint.
    let drawn = 0
    const step = Math.ceil(ticks.length / 12)
    const tick = () => {
      if (cancelled) return
      const next = Math.min(drawn + step, ticks.length)
      for (let i = drawn; i < next; i++) {
        const w = ticks[i]
        const x = padding + Math.max(0, Math.min(1, w)) * usable
        const y = 4 + jitter(i) * span
        ctx.strokeStyle = `rgba(${rampColor(w, ramp)}, 0.5)`
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.moveTo(Math.round(x) + 0.5, y)
        ctx.lineTo(Math.round(x) + 0.5, y + tickHeight)
        ctx.stroke()
      }
      drawn = next
      if (drawn < ticks.length) requestAnimationFrame(tick)
    }
    requestAnimationFrame(tick)
    return () => {
      cancelled = true
    }
  }, [weights, width, bandHeight, compact, reducedMotion, theme])

  const onMove = (event: React.MouseEvent<HTMLDivElement>) => {
    const rect = event.currentTarget.getBoundingClientRect()
    const x = event.clientX - rect.left
    const w = Math.max(0, Math.min(1, x / rect.width))
    const window_ = 0.02
    const nearby = weights.filter((v) => Math.abs(v - w) <= window_).length
    setHover({ x, w, nearby })
  }

  if (ticks.length === 0) {
    return (
      <div className="text-xs text-muted py-6 text-center border border-dashed border-rule rounded-[2px]">
        No weights to plot.
      </div>
    )
  }

  return (
    <div>
      <div
        ref={wrapRef}
        className="relative select-none"
        style={{ height: bandHeight }}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
      >
        <canvas
          ref={canvasRef}
          style={{ width: '100%', height: bandHeight }}
          role="img"
          aria-label={`Credibility density strip: ${ticks.length} reviews positioned by credibility weight from 0 on the left to 1 on the right.`}
        />
        {/* Midline: the hard-filter threshold, for reference only. */}
        <div
          aria-hidden
          className="absolute top-0 bottom-0 border-l border-dashed border-rule pointer-events-none"
          style={{ left: '50%' }}
        />
        {hover && (
          <>
            <div
              aria-hidden
              className="absolute top-0 bottom-0 w-px bg-ink/45 pointer-events-none"
              style={{ left: hover.x }}
            />
            <div
              className="absolute -top-1 num text-[11px] bg-surface border border-rule px-1.5 py-0.5 rounded-[2px] pointer-events-none whitespace-nowrap z-10"
              style={{
                left: Math.min(Math.max(hover.x - 42, 0), Math.max(width - 92, 0)),
              }}
            >
              w {hover.w.toFixed(2)} · {fmtCount(hover.nearby)}
            </div>
          </>
        )}
      </div>

      {showAxis && (
        <div className="mt-1.5 flex items-center justify-between text-[10px] text-faint">
          <span className="flex items-center gap-1.5">
            <span aria-hidden className="w-2.5 h-px bg-signal" />
            0 · distrusted
          </span>
          <span className="text-muted">0.5</span>
          <span className="flex items-center gap-1.5">
            1 · credible
            <span aria-hidden className="w-2.5 h-px bg-ink" />
          </span>
        </div>
      )}
    </div>
  )
}

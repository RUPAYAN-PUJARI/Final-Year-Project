import { useMemo, useState } from 'react'
import { useMeasure } from '../lib/hooks'
import { count as fmtCount, fixed, signed } from '../lib/format'

/**
 * Small instrument charts, drawn as inline SVG.
 *
 * SVG rather than a charting library for three reasons: the marks here are
 * hairlines and 4px-capped bars that no library default produces, `recharts`
 * would add ~400KB to the view people land on first, and `fill="var(--color-…)"`
 * follows the theme for free — a canvas has to be repainted by hand.
 *
 * Colour does one job in this file. The axis already encodes the value, so a
 * ramp on top of it would burn the only free channel restating the position.
 * Instead bars are drawn in ink, and the signal colour marks credibility loss
 * and nothing else — the same meaning it carries everywhere else in the app.
 * Because that is a colour-carried distinction it always ships with a labelled
 * threshold and a legend, so it is never the only channel.
 */

const DISTRUST = 0.5

/** Ticks a reader actually reads: the ends, the middle, the threshold. */
const WEIGHT_TICKS = [0, 0.25, 0.5, 0.75, 1]

interface Bin {
  bin_start: number
  bin_end: number
  count: number
}

function Tooltip({ x, y, lines }: { x: number; y: number; lines: string[] }) {
  return (
    <div
      className="pointer-events-none absolute z-20 bg-surface border border-rule rounded-[2px] px-2 py-1 shadow-sm"
      style={{ left: x, top: y, transform: 'translate(-50%, -115%)' }}
      role="status"
    >
      {lines.map((line, i) => (
        <div key={line} className={`text-[11px] whitespace-nowrap ${i === 0 ? 'text-ink num' : 'text-muted'}`}>
          {line}
        </div>
      ))}
    </div>
  )
}

function Legend({ items }: { items: { swatch: string; label: string }[] }) {
  return (
    <ul className="flex flex-wrap items-center gap-x-4 gap-y-1 mt-2.5">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-1.5 text-[11px] text-muted">
          <span aria-hidden className="w-2.5 h-2.5 rounded-[1px]" style={{ background: item.swatch }} />
          {item.label}
        </li>
      ))}
    </ul>
  )
}

/**
 * Where the corpus's credibility actually sits.
 *
 * The density strip shows every review as a tick; this counts them. A clean
 * corpus is a single mass hard against 1.0. Counts are wildly skewed — tens of
 * thousands of credible reviews against a handful of distrusted ones — so the
 * scale defaults to log, which is what makes the left tail legible at all. The
 * axis says which scale is in force, and the toggle is there because a log
 * axis flatters small counts and a reader should be able to check.
 */
export function WeightHistogram({ bins, height = 150 }: { bins: Bin[]; height?: number }) {
  const [wrapRef, { width }] = useMeasure<HTMLDivElement>()
  const [scale, setScale] = useState<'log' | 'linear'>('log')
  const [hover, setHover] = useState<number | null>(null)

  const pad = { left: 34, right: 8, top: 8, bottom: 20 }
  const plotWidth = Math.max(width - pad.left - pad.right, 1)
  const plotHeight = Math.max(height - pad.top - pad.bottom, 1)

  const { bars, ticks, total, distrusted } = useMemo(() => {
    const max = Math.max(...bins.map((b) => b.count), 1)
    const project = (value: number) =>
      scale === 'log' ? Math.log10(value + 1) / Math.log10(max + 1) : value / max
    const gap = bins.length > 1 ? 1 : 0 // a 2px surface gap between fills, halved per side
    const slot = plotWidth / bins.length
    return {
      total: bins.reduce((sum, b) => sum + b.count, 0),
      distrusted: bins.filter((b) => b.bin_start < DISTRUST).reduce((sum, b) => sum + b.count, 0),
      bars: bins.map((bin, i) => {
        const h = bin.count === 0 ? 0 : Math.max(project(bin.count) * plotHeight, 1.5)
        return {
          bin,
          x: pad.left + i * slot + gap / 2,
          width: Math.max(slot - gap, 0.5),
          y: pad.top + plotHeight - h,
          height: h,
          lost: bin.bin_start < DISTRUST,
        }
      }),
      ticks:
        scale === 'log'
          ? [1, 10, 100, 1000, 10000, 100000].filter((v) => v <= max)
          : [0, max / 2, max].map((v) => Math.round(v)),
    }
  }, [bins, plotWidth, plotHeight, scale, pad.left, pad.top])

  const thresholdX = pad.left + DISTRUST * plotWidth

  return (
    <div>
      <div className="flex items-baseline justify-between gap-3">
        <p className="text-[11px] text-muted">
          {fmtCount(distrusted)} of {fmtCount(total)} reviews fall below the {DISTRUST} threshold.
        </p>
        <div className="flex gap-0.5" role="group" aria-label="Count scale">
          {(['log', 'linear'] as const).map((option) => (
            <button
              key={option}
              onClick={() => setScale(option)}
              aria-pressed={scale === option}
              className={`text-[10px] px-1.5 py-0.5 rounded-[2px] border transition-colors ${
                scale === option
                  ? 'border-rule text-ink bg-raised'
                  : 'border-transparent text-muted hover:text-ink'
              }`}
            >
              {option}
            </button>
          ))}
        </div>
      </div>

      <div ref={wrapRef} className="relative mt-1.5" style={{ height }}>
        {width > 0 && (
          <svg
            width={width}
            height={height}
            role="img"
            aria-label={`Distribution of credibility weights across ${fmtCount(total)} reviews, ${scale} scale`}
          >
            {ticks.map((value) => {
              const max = Math.max(...bins.map((b) => b.count), 1)
              const fraction =
                scale === 'log' ? Math.log10(value + 1) / Math.log10(max + 1) : value / max
              const y = pad.top + plotHeight - fraction * plotHeight
              return (
                <g key={value}>
                  <line
                    x1={pad.left}
                    x2={width - pad.right}
                    y1={y}
                    y2={y}
                    stroke="var(--color-rule-soft)"
                    strokeWidth={1}
                  />
                  <text x={pad.left - 5} y={y + 3} textAnchor="end" className="num" fontSize={9} fill="var(--color-faint)">
                    {value >= 1000 ? `${value / 1000}k` : value}
                  </text>
                </g>
              )
            })}

            {/* Behind the bars and in the grid's own colour, so it cannot be
                mistaken for one of them. */}
            <line
              x1={thresholdX}
              x2={thresholdX}
              y1={pad.top}
              y2={pad.top + plotHeight}
              stroke="var(--color-rule)"
              strokeWidth={1}
            />

            {bars.map((bar, i) => (
              <rect
                key={i}
                x={bar.x}
                y={bar.y}
                width={bar.width}
                height={bar.height}
                rx={Math.min(1.5, bar.width / 2)}
                fill={bar.lost ? 'var(--color-signal)' : 'var(--color-ink)'}
                opacity={hover === null || hover === i ? 1 : 0.45}
                onMouseEnter={() => setHover(i)}
                onMouseLeave={() => setHover(null)}
              >
                <title>
                  {`w ${bar.bin.bin_start.toFixed(3)}–${bar.bin.bin_end.toFixed(3)}: ${fmtCount(bar.bin.count)} reviews`}
                </title>
              </rect>
            ))}

            {/* Secondary encoding: the threshold is named, not just coloured. */}
            <text
              x={thresholdX + 3}
              y={pad.top + 8}
              fontSize={9}
              fill="var(--color-muted)"
            >
              0.5
            </text>
            <line
              x1={pad.left}
              x2={width - pad.right}
              y1={pad.top + plotHeight}
              y2={pad.top + plotHeight}
              stroke="var(--color-rule)"
              strokeWidth={1}
            />

            {WEIGHT_TICKS.map((tick) => (
              <text
                key={tick}
                x={pad.left + tick * plotWidth}
                y={height - 6}
                textAnchor={tick === 0 ? 'start' : tick === 1 ? 'end' : 'middle'}
                className="num"
                fontSize={9}
                fill="var(--color-faint)"
              >
                {tick}
              </text>
            ))}
          </svg>
        )}

        {hover !== null && bars[hover] && (
          <Tooltip
            x={bars[hover].x + bars[hover].width / 2}
            y={bars[hover].y}
            lines={[
              `${fmtCount(bars[hover].bin.count)} reviews`,
              `w ${bars[hover].bin.bin_start.toFixed(3)} – ${bars[hover].bin.bin_end.toFixed(3)}`,
            ]}
          />
        )}
      </div>

      <Legend
        items={[
          { swatch: 'var(--color-signal)', label: `below ${DISTRUST} — distrusted` },
          { swatch: 'var(--color-ink)', label: 'credible' },
        ]}
      />
    </div>
  )
}

/**
 * The shape of the star ratings.
 *
 * Organic accumulation gives a J-curve — mostly fives, a tail of ones. Two
 * separate peaks is what a campaign leaves behind, and it is the thing
 * `tmp_bimodality` measures numerically. One series, so one colour and no
 * legend; the title names it.
 */
export function RatingMix({ ratings }: { ratings: { rating: number; count: number }[] }) {
  const total = ratings.reduce((sum, r) => sum + r.count, 0) || 1
  const max = Math.max(...ratings.map((r) => r.count), 1)
  return (
    <div>
      <div className="flex items-end gap-3 h-[92px]" role="img" aria-label="Distribution of star ratings">
        {ratings.map((r) => {
          const share = (r.count / total) * 100
          return (
            <div key={r.rating} className="flex-1 flex flex-col justify-end items-center gap-1">
              {/* Five bars is sparse enough to label every one; the tooltip is
                  an enhancement, never the only way to read the value. */}
              <span className="num text-[10px] text-ink-soft">
                {share < 1 && share > 0 ? '<1' : share.toFixed(0)}%
              </span>
              <div
                className="w-full rounded-t-[2px] bg-ink"
                style={{ height: `${Math.max((r.count / max) * 58, r.count ? 2 : 0)}px` }}
                title={`${r.rating} star: ${fmtCount(r.count)} reviews`}
              />
              <span className="num text-[10px] text-faint">{r.rating}★</span>
            </div>
          )
        })}
      </div>
      <p className="text-[11px] text-muted mt-2">
        {fmtCount(total)} reviews. A single peak at five is ordinary; two separate peaks are not.
      </p>
    </div>
  )
}

/**
 * Which products moved Δ, and in which direction.
 *
 * Contributions sum to Δ exactly, and they carry a sign, so the bars diverge
 * from a zero rule: direction is the polarity and length is the magnitude.
 * That leaves colour free, so it stays ink — none of these bars is itself a
 * credibility judgement.
 */
export function ContributionBars({
  products,
  limit = 8,
}: {
  products: { product_id: string; contribution: number | null; reviews: number; mean_w: number | null }[]
  limit?: number
}) {
  const rows = products.slice(0, limit)
  const extent = Math.max(...rows.map((p) => Math.abs(p.contribution ?? 0)), 1e-9)

  return (
    <div className="space-y-1">
      {rows.map((p) => {
        const value = p.contribution ?? 0
        const magnitude = (Math.abs(value) / extent) * 50
        return (
          <div key={p.product_id} className="grid grid-cols-[7rem_1fr_5rem] items-center gap-2 group">
            <span className="num text-[11px] text-ink-soft truncate" title={p.product_id}>
              {p.product_id}
            </span>
            <div className="relative h-4">
              <div aria-hidden className="absolute inset-y-0 left-1/2 w-px bg-rule" />
              <div
                className="absolute top-1/2 -translate-y-1/2 h-2.5 bg-ink rounded-[2px] group-hover:opacity-80"
                style={
                  value >= 0
                    ? { left: '50%', width: `${magnitude}%` }
                    : { right: '50%', width: `${magnitude}%` }
                }
                title={`${p.product_id}: ${signed(value, 5)} of Δ from ${fmtCount(p.reviews)} reviews`}
              />
            </div>
            <span className="num text-[11px] text-right text-ink-soft">{signed(value, 5)}</span>
          </div>
        )
      })}
      <div className="flex justify-between text-[10px] text-faint pt-1">
        <span>pulls Δ down</span>
        <span>pulls Δ up</span>
      </div>
    </div>
  )
}

/**
 * Naive against trust-weighted, on one axis, with the gap between them shaded.
 *
 * Δ is that gap. Drawing it as a filled span rather than printing a third
 * number is the clearest statement of what the method does, and the shading is
 * credibility loss, so it earns the signal colour.
 */
export function SentimentGap({ naive, trust }: { naive: number | null; trust: number | null }) {
  if (naive === null || trust === null) return null
  const toPercent = (v: number) => ((Math.max(-1, Math.min(1, v)) + 1) / 2) * 100
  const a = toPercent(naive)
  const b = toPercent(trust)
  const [from, to] = a <= b ? [a, b] : [b, a]

  return (
    <div>
      <div className="relative h-10">
        <div className="absolute inset-x-0 top-1/2 h-px bg-rule" />
        <div aria-hidden className="absolute top-2 bottom-2 w-px bg-rule-soft" style={{ left: '50%' }} />
        <div
          className="absolute top-1/2 -translate-y-1/2 h-2 bg-signal/25"
          style={{ left: `${from}%`, width: `${Math.max(to - from, 0.4)}%` }}
        />
        {[
          { at: a, tone: 'var(--color-muted)', label: 'naive' },
          { at: b, tone: 'var(--color-ink)', label: 'trust' },
        ].map((m) => {
          // A small Δ puts the two markers within a pixel of each other, and
          // centred labels overprint into nonsense. When they are that close,
          // anchor each label away from the other instead.
          const crowded = Math.abs(a - b) < 9
          const outward = crowded ? (m.at <= (a + b) / 2 ? 'translateX(-100%)' : 'translateX(0)') : 'translateX(-50%)'
          return (
            <div key={m.label} className="absolute top-0 bottom-0" style={{ left: `${m.at}%` }}>
              <span className="absolute top-0 bottom-4 w-px" style={{ background: m.tone }} />
              <span
                className="absolute bottom-0 text-[10px] whitespace-nowrap"
                style={{ color: m.tone, transform: outward, paddingInline: crowded ? '3px' : 0 }}
              >
                {m.label}
              </span>
            </div>
          )
        })}
      </div>
      <div className="flex justify-between text-[10px] text-faint">
        <span>−1 negative</span>
        <span>0</span>
        <span>+1 positive</span>
      </div>
      <p className="text-[11px] text-muted mt-2">
        The shaded span is Δ — {fixed(Math.abs((naive ?? 0) - (trust ?? 0)), 4)} of sentiment between
        what the corpus says and what its credible reviews say.
      </p>
    </div>
  )
}

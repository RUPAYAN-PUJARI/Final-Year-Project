import { useMemo } from 'react'
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { TimelinePayload, TimelinePoint, Unavailable } from '../lib/api'
import { EmptyState, Panel, StatTile } from '../components/primitives'
import { count, dayLabel, fixed, shortDate, signed } from '../lib/format'

/**
 * Timeline — arrival volume and both sentiment readings over time, with burst
 * windows shaded and change points marked (SPEC_v3 §6.3, item 5).
 *
 * This is the view a brand needs rather than a shopper: it answers "when did
 * this start" instead of "should I buy this". The gap between the naive and
 * trust-weighted lines is where the correction is concentrated in time.
 *
 * A corpus with no dates says so rather than drawing an empty axis.
 */
export function Timeline({ timeline }: { timeline: TimelinePayload | Unavailable }) {
  const chartData = useMemo(() => {
    if (!timeline.available) return []
    return timeline.points.map((p: TimelinePoint) => ({ ...p, label: dayLabel(p.date) }))
  }, [timeline])

  if (!timeline.available) {
    return (
      <Panel title="Timeline">
        <EmptyState title="No timeline for this corpus" body={timeline.reason} />
      </Panel>
    )
  }
  if (timeline.points.length === 0) {
    return (
      <Panel title="Timeline">
        <EmptyState title="No arrival history" body="This sample has too few dated reviews to plot a series." />
      </Panel>
    )
  }

  const burstLabels = new Set<string>()
  for (const window of timeline.burst_windows) {
    for (const point of timeline.points) {
      if (point.date >= window.start && point.date <= window.end) burstLabels.add(dayLabel(point.date))
    }
  }
  const burstReviews = timeline.burst_windows.reduce((sum, b) => sum + b.reviews, 0)
  const peak = timeline.points.reduce((best, p) => (p.review_count > best.review_count ? p : best), timeline.points[0])
  const unit = timeline.resolution

  return (
    <div className="space-y-3.5">
      <Panel
        title={`Arrival volume and sentiment, by ${unit}`}
        hint="Shaded columns are periods when an unusual share of reviews arrived during a burst on their own product. Dashed lines mark detected shifts in the trust-weighted level."
      >
        <div className="h-[300px] -ml-2">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 8, right: 44, bottom: 4, left: 0 }}>
              <CartesianGrid stroke="var(--color-rule-soft)" vertical={false} />

              {chartData.map((point, index) =>
                burstLabels.has(point.label) ? (
                  <ReferenceArea
                    key={`burst-${index}`}
                    // The axes are named, so a reference shape must name one:
                    // left to default it looks for axis "0", which does not
                    // exist, and the whole view crashed on any corpus with a
                    // burst or a change point.
                    yAxisId="volume"
                    x1={point.label}
                    x2={point.label}
                    fill="var(--color-signal)"
                    fillOpacity={0.13}
                    ifOverflow="extendDomain"
                  />
                ) : null,
              )}

              {timeline.change_points.map((cp) => (
                <ReferenceLine key={cp} yAxisId="volume" x={dayLabel(cp)} stroke="var(--color-ink)" strokeDasharray="3 3" strokeWidth={1} />
              ))}

              <XAxis
                dataKey="label"
                tick={{ fontSize: 10, fill: 'var(--color-faint)', fontFamily: 'IBM Plex Mono' }}
                stroke="var(--color-rule)"
                interval="preserveStartEnd"
                minTickGap={44}
              />
              <YAxis
                yAxisId="volume"
                tick={{ fontSize: 10, fill: 'var(--color-faint)', fontFamily: 'IBM Plex Mono' }}
                stroke="var(--color-rule)"
                width={38}
                label={{
                  value: `reviews/${unit}`,
                  angle: -90,
                  position: 'insideLeft',
                  style: { fontSize: 10, fill: 'var(--color-faint)' },
                }}
              />
              <YAxis
                yAxisId="sentiment"
                orientation="right"
                domain={[-1, 1]}
                tick={{ fontSize: 10, fill: 'var(--color-faint)', fontFamily: 'IBM Plex Mono' }}
                stroke="var(--color-rule)"
                width={38}
              />

              <Tooltip content={<TimelineTooltip />} cursor={{ fill: 'var(--color-rule-soft)' }} />

              <Bar
                yAxisId="volume"
                dataKey="review_count"
                fill="var(--color-rule)"
                stroke="var(--color-muted)"
                strokeWidth={0.5}
                isAnimationActive={false}
              />
              <Line
                yAxisId="sentiment"
                type="monotone"
                dataKey="naive"
                stroke="var(--color-muted)"
                strokeWidth={1.2}
                dot={false}
                connectNulls={false}
                isAnimationActive={false}
              />
              <Line
                yAxisId="sentiment"
                type="monotone"
                dataKey="trust"
                stroke="var(--color-ink)"
                strokeWidth={1.6}
                dot={false}
                connectNulls={false}
                isAnimationActive={false}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-[11px] text-muted mt-2 pt-2 border-t border-rule-soft">
          <Legend swatch={<span className="w-3 h-2 bg-rule border border-muted" />} label={`reviews per ${unit}`} />
          <Legend swatch={<span className="w-3.5 h-[2px] bg-muted" />} label="naive sentiment" />
          <Legend swatch={<span className="w-3.5 h-[2px] bg-ink" />} label="trust-weighted sentiment" />
          <Legend swatch={<span className="w-3 h-3 bg-signal/15" />} label="burst window" />
          <Legend swatch={<span className="w-0 h-3.5 border-l border-dashed border-ink" />} label="change point" />
        </div>
        {timeline.note && <p className="text-[11px] text-muted mt-2 leading-relaxed">{timeline.note}</p>}
      </Panel>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <Panel>
          <StatTile
            label={`${unit}s covered`}
            value={count(timeline.points.length)}
            sub={`${shortDate(timeline.points[0]?.date)} onward`}
          />
        </Panel>
        <Panel>
          <StatTile
            label="Burst windows"
            value={count(timeline.burst_windows.length)}
            sub={`${count(burstReviews)} reviews arrived in them`}
            signal={timeline.burst_windows.length > 0}
          />
        </Panel>
        <Panel>
          <StatTile
            label="Change points"
            value={count(timeline.change_points.length)}
            sub="CUSUM shifts in the weighted level"
          />
        </Panel>
        <Panel>
          <StatTile label="Busiest period" value={count(peak.review_count)} sub={shortDate(peak.date)} />
        </Panel>
      </div>

      {timeline.burst_windows.length > 0 && (
        <Panel
          title="Burst windows"
          hint="Periods where an unusual share of reviews arrived during a spike on their own product. Unusual arrival is a prompt to look, not a verdict."
        >
          <div className="overflow-x-auto">
            <table className="w-full text-xs min-w-[360px]">
              <thead>
                <tr className="label border-b border-rule-soft">
                  <th className="text-left font-semibold pb-1.5">From</th>
                  <th className="text-left font-semibold pb-1.5">To</th>
                  <th className="text-right font-semibold pb-1.5">Reviews</th>
                </tr>
              </thead>
              <tbody>
                {timeline.burst_windows.slice(0, 12).map((burst) => (
                  <tr key={burst.start} className="border-b border-rule-soft last:border-0">
                    <td className="num py-1.5">{shortDate(burst.start)}</td>
                    <td className="num py-1.5">{shortDate(burst.end)}</td>
                    <td className="num py-1.5 text-right text-signal">{count(burst.reviews)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </div>
  )
}

function Legend({ swatch, label }: { swatch: React.ReactNode; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span aria-hidden className="inline-flex items-center">
        {swatch}
      </span>
      {label}
    </span>
  )
}

function TimelineTooltip({
  active,
  payload,
}: {
  active?: boolean
  payload?: { payload: TimelinePoint & { label: string } }[]
}) {
  if (!active || !payload?.length) return null
  const point = payload[0].payload
  return (
    <div className="bg-surface border border-rule rounded-[2px] px-2.5 py-2 text-xs shadow-sm">
      <div className="num text-ink">{shortDate(point.date)}</div>
      <dl className="mt-1.5 space-y-0.5 text-[11px]">
        <TooltipRow label="Reviews" value={count(point.review_count)} />
        <TooltipRow label="Naive" value={signed(point.naive, 3)} />
        <TooltipRow label="Trust-weighted" value={signed(point.trust, 3)} />
        <TooltipRow label="Mean w" value={fixed(point.mean_w, 3)} />
        <TooltipRow label="Below 0.5" value={fixed(point.low_share, 3)} />
        {point.in_burst && <div className="text-signal pt-0.5">In a burst window</div>}
      </dl>
    </div>
  )
}

function TooltipRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-4">
      <dt className="text-muted">{label}</dt>
      <dd className="num text-ink">{value}</dd>
    </div>
  )
}

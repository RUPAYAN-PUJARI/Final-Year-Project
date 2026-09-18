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
import { api } from '../lib/api'
import type { TimelinePoint } from '../lib/api'
import { useAsync } from '../lib/hooks'
import { EmptyState, ErrorState, LoadingPanel, Panel, StatTile } from '../components/primitives'
import { count, dayLabel, fixed, shortDate, signed } from '../lib/format'

/**
 * Timeline — daily volume and sentiment, with burst windows shaded and CUSUM
 * change points marked.
 *
 * This is the view a brand needs rather than a shopper: it answers "when did
 * this start" instead of "should I buy this". A change point is where the
 * product's sentiment level shifted, which is usually where a campaign began.
 */
export function Timeline({ productId }: { productId: string }) {
  const { data, loading, error, reload } = useAsync(() => api.timeline(productId), [productId])

  const chartData = useMemo(() => {
    if (!data) return []
    return data.points.map((p: TimelinePoint) => ({
      ...p,
      label: dayLabel(p.date),
      // Recharts cannot plot a null in a continuous line without breaking it,
      // and a broken line is the honest rendering of a day with no reviews.
      sentiment: p.mean_sentiment,
      weight: p.mean_weight,
    }))
  }, [data])

  if (error) return <ErrorState error={error} onRetry={reload} />
  if (loading && !data) {
    return (
      <Panel title="Timeline">
        <LoadingPanel label="Loading timeline" rows={7} />
      </Panel>
    )
  }
  if (!data || data.points.length === 0) {
    return (
      <Panel title="Timeline">
        <EmptyState
          title="No arrival history"
          body="This product has too few reviews to plot a daily series."
        />
      </Panel>
    )
  }

  const burstDays = new Set(data.burst_windows.map((b) => dayLabel(b.start)))
  const totalBurstReviews = data.burst_windows.reduce((sum, b) => sum + b.review_count, 0)
  const peak = data.points.reduce(
    (best, p) => (p.review_count > best.review_count ? p : best),
    data.points[0],
  )

  return (
    <div className="space-y-3.5">
      <Panel
        title="Arrival volume and sentiment over time"
        hint="Shaded columns are days when volume ran more than three standard deviations above this product's own 90-day baseline. Dashed lines mark detected shifts in sentiment level."
      >
        <div className="h-[300px] -ml-2">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={chartData} margin={{ top: 8, right: 44, bottom: 4, left: 0 }}>
              <CartesianGrid stroke="var(--color-rule-soft)" vertical={false} />

              {chartData.map((point, index) =>
                burstDays.has(point.label) ? (
                  <ReferenceArea
                    key={`burst-${index}`}
                    x1={point.label}
                    x2={point.label}
                    fill="var(--color-signal)"
                    fillOpacity={0.13}
                    ifOverflow="extendDomain"
                  />
                ) : null,
              )}

              {data.change_points.map((cp) => (
                <ReferenceLine
                  key={cp}
                  x={dayLabel(cp)}
                  stroke="var(--color-ink)"
                  strokeDasharray="3 3"
                  strokeWidth={1}
                />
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
                  value: 'reviews/day',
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
                dataKey="sentiment"
                stroke="var(--color-ink)"
                strokeWidth={1.6}
                dot={false}
                connectNulls={false}
                isAnimationActive={false}
              />
              <Line
                yAxisId="sentiment"
                type="monotone"
                dataKey="weight"
                stroke="var(--color-signal)"
                strokeWidth={1.2}
                strokeDasharray="4 2"
                dot={false}
                connectNulls={false}
                isAnimationActive={false}
              />
            </ComposedChart>
          </ResponsiveContainer>
        </div>

        <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-[11px] text-muted mt-2 pt-2 border-t border-rule-soft">
          <Legend swatch={<span className="w-3 h-2 bg-rule border border-muted" />} label="reviews per day" />
          <Legend swatch={<span className="w-3.5 h-[2px] bg-ink" />} label="mean sentiment" />
          <Legend
            swatch={
              <span
                className="w-3.5 h-0 border-t-2 border-dashed"
                style={{ borderColor: 'var(--color-signal)' }}
              />
            }
            label="mean credibility"
          />
          <Legend swatch={<span className="w-3 h-3 bg-signal/15" />} label="burst window" />
          <Legend
            swatch={<span className="w-0 h-3.5 border-l border-dashed border-ink" />}
            label="change point"
          />
        </div>
      </Panel>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3.5">
        <Panel>
          <StatTile
            label="Days covered"
            value={count(data.points.length)}
            sub={`${shortDate(data.points[0]?.date)} onward`}
          />
        </Panel>
        <Panel>
          <StatTile
            label="Burst days"
            value={count(data.burst_windows.length)}
            sub={`${count(totalBurstReviews)} reviews arrived in them`}
            signal={data.burst_windows.length > 0}
          />
        </Panel>
        <Panel>
          <StatTile
            label="Change points"
            value={count(data.change_points.length)}
            sub="CUSUM shifts in sentiment level"
          />
        </Panel>
        <Panel>
          <StatTile
            label="Busiest day"
            value={count(peak.review_count)}
            sub={shortDate(peak.date)}
          />
        </Panel>
      </div>

      {data.burst_windows.length > 0 && (
        <Panel
          title="Burst windows"
          hint="Volume far above this product's own baseline. Unusual arrival is a prompt to look, not a verdict."
        >
          <div className="overflow-x-auto">
            <table className="w-full text-xs min-w-[360px]">
              <thead>
                <tr className="label border-b border-rule-soft">
                  <th className="text-left font-semibold pb-1.5">Day</th>
                  <th className="text-right font-semibold pb-1.5">Reviews</th>
                  <th className="text-right font-semibold pb-1.5">z-score</th>
                </tr>
              </thead>
              <tbody>
                {data.burst_windows.slice(0, 12).map((burst) => (
                  <tr key={burst.start} className="border-b border-rule-soft last:border-0">
                    <td className="num py-1.5">{shortDate(burst.start)}</td>
                    <td className="num py-1.5 text-right">{count(burst.review_count)}</td>
                    <td className="num py-1.5 text-right text-signal">{fixed(burst.z_score, 1)}</td>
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

function TimelineTooltip({ active, payload }: { active?: boolean; payload?: { payload: TimelinePoint & { label: string } }[] }) {
  if (!active || !payload?.length) return null
  const point = payload[0].payload
  return (
    <div className="bg-surface border border-rule rounded-[2px] px-2.5 py-2 text-xs shadow-sm">
      <div className="num text-ink">{shortDate(point.date)}</div>
      <dl className="mt-1.5 space-y-0.5 text-[11px]">
        <TooltipRow label="Reviews" value={count(point.review_count)} />
        <TooltipRow label="Sentiment" value={signed(point.mean_sentiment, 3)} />
        <TooltipRow label="Credibility" value={fixed(point.mean_weight, 3)} />
        <TooltipRow label="Rating" value={fixed(point.mean_rating, 2)} />
        {point.in_burst && (
          <div className="text-signal pt-0.5">
            Burst: z = {fixed(point.arrival_zscore, 1)}
          </div>
        )}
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

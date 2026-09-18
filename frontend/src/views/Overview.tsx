import type { ProductReport } from '../lib/api'
import { DensityStrip } from '../components/DensityStrip'
import { EmptyState, Panel, StatTile, Tag } from '../components/primitives'
import { count, describeDelta, fixed, percent, shortDate, signed } from '../lib/format'

/**
 * Overview — the density strip, the two sentiment readings side by side, Δ with
 * its interval, and exposure. Everything else on this page is deliberately
 * quiet so the strip carries the visual weight.
 */
export function Overview({ report }: { report: ProductReport }) {
  const s = report.sentiment
  const [lo, hi] = s.ci_95 ?? [0, 0]
  const intervalCrossesZero = lo <= 0 && hi >= 0

  return (
    <div className="space-y-3.5">
      <Panel
        title="Credibility of this corpus"
        hint={`Every one of the ${count(report.review_count)} reviews, placed by its credibility weight. Density on the right is a healthy corpus; a second mass on the left is not.`}
        actions={<Tag>{report.weights.length < report.review_count ? 'sampled' : 'all reviews'}</Tag>}
      >
        <DensityStrip weights={report.weights} />

        <div className="mt-4 pt-3.5 border-t border-rule-soft grid grid-cols-2 sm:grid-cols-4 gap-4">
          <StatTile
            label="Mean weight"
            value={fixed(report.weight_stats.mean, 3)}
            sub="average credibility"
          />
          <StatTile
            label="Median"
            value={fixed(report.weight_stats.median, 3)}
            sub="typical review"
          />
          <StatTile
            label="Below 0.5"
            value={percent(report.weight_stats.share_below_half, 1)}
            sub="share distrusted"
            signal={(report.weight_stats.share_below_half ?? 0) > 0.15}
          />
          <StatTile
            label="Lowest"
            value={fixed(report.weight_stats.min, 3)}
            sub="least credible review"
          />
        </div>
      </Panel>

      <div className="grid grid-cols-1 lg:grid-cols-[1.25fr_1fr] gap-3.5">
        <Panel
          title="What the reviews say, weighted and unweighted"
          hint="The gap between these two readings is the whole point of the method."
        >
          <SentimentComparison naive={s.naive} trust={s.trust_weighted} />

          <div className="mt-5 pt-4 border-t border-rule-soft">
            <div className="flex items-baseline justify-between gap-4 flex-wrap">
              <div>
                <div className="label">Δ — manipulation index</div>
                <div
                  className={`num text-[34px] leading-10 mt-0.5 ${
                    Math.abs(s.manipulation_index ?? 0) >= 0.05 ? 'text-signal' : 'text-ink'
                  }`}
                >
                  {signed(s.manipulation_index, 4)}
                </div>
              </div>
              <div className="text-right">
                <div className="label">95% interval</div>
                <div className="num text-sm mt-1 text-ink-soft">
                  [{signed(lo, 4)}, {signed(hi, 4)}]
                </div>
                <div className="text-[11px] text-muted mt-0.5">
                  {report.bootstrap ? `${count(report.bootstrap.iterations)} bootstrap resamples` : '—'}
                </div>
              </div>
            </div>

            <IntervalBar lo={lo} hi={hi} point={s.manipulation_index ?? 0} />

            <p className="text-xs text-ink-soft mt-3 leading-relaxed">{describeDelta(s.manipulation_index)}</p>
            {intervalCrossesZero && (
              <p className="text-xs text-muted mt-1.5 leading-relaxed">
                The interval includes zero, so this corpus does not provide evidence of distortion
                in either direction — whatever the point estimate happens to be.
              </p>
            )}
            {s.note && (
              <p className="text-xs text-signal mt-2 leading-relaxed border-l-2 border-signal/40 pl-2.5">
                {s.note}
              </p>
            )}
          </div>
        </Panel>

        <div className="space-y-3.5">
          <Panel title="Exposure and confidence">
            <div className="grid grid-cols-2 gap-4">
              <StatTile
                label="E — exposure"
                value={fixed(s.manipulation_exposure, 4)}
                sub="mean(1 − w)"
                signal={(s.manipulation_exposure ?? 0) > 0.2}
                emphasis
              />
              <StatTile
                label="Confidence"
                value={s.confidence}
                sub={`${count(report.review_count)} reviews`}
                emphasis
              />
            </div>
            <dl className="mt-4 pt-3 border-t border-rule-soft space-y-1.5 text-xs">
              <Row label="Reviewers" value={count(report.reviewer_count)} />
              <Row label="Mean rating" value={fixed(report.mean_rating, 2)} />
              <Row
                label="Hard-filtered score"
                value={fixed(s.hard_filtered, 4)}
                hint="Discard-then-average, for comparison"
              />
              <Row
                label="Period"
                value={`${shortDate(report.date_range.start)} → ${shortDate(report.date_range.end)}`}
              />
            </dl>
          </Panel>

          <Panel title="Rating distribution" hint="Organic accumulation gives a J-curve.">
            <RatingHistogram data={report.rating_histogram} total={report.review_count} />
          </Panel>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
        <Panel
          title="Flagged clusters"
          hint="Groups of low-credibility reviews that share text or an arrival window."
        >
          {report.flagged_clusters.length === 0 ? (
            <EmptyState
              title="No clusters stand out"
              body="No group of distrusted reviews here shares near-identical text or arrived together. That is what an unmanipulated corpus looks like."
            />
          ) : (
            <ul className="space-y-2.5">
              {report.flagged_clusters.slice(0, 6).map((cluster) => (
                <li
                  key={cluster.cluster_id}
                  className="border-l-2 border-signal/45 pl-3 py-0.5"
                >
                  <div className="flex items-baseline gap-2 flex-wrap">
                    <span className="num text-sm text-signal">{count(cluster.size)}</span>
                    <span className="text-xs text-ink-soft">reviews · {cluster.reason}</span>
                    <span className="num text-[11px] text-muted ml-auto">
                      w̄ {fixed(cluster.mean_weight, 3)}
                    </span>
                  </div>
                  {cluster.sample && (
                    <p className="text-[11px] text-muted mt-1 line-clamp-2 leading-snug">
                      “{cluster.sample}”
                    </p>
                  )}
                </li>
              ))}
            </ul>
          )}
        </Panel>

        <Panel
          title="Arrival anomalies"
          hint="Days when review volume ran far above this product's own baseline."
        >
          {report.temporal_anomalies.length === 0 ? (
            <EmptyState
              title="Arrivals look ordinary"
              body="No day exceeded three standard deviations above this product's 90-day baseline. Reviews arrived as a trickle, not in batches."
            />
          ) : (
            <table className="w-full text-xs">
              <thead>
                <tr className="label border-b border-rule-soft">
                  <th className="text-left font-semibold pb-1.5">Day</th>
                  <th className="text-right font-semibold pb-1.5">Reviews</th>
                  <th className="text-right font-semibold pb-1.5">z-score</th>
                </tr>
              </thead>
              <tbody>
                {report.temporal_anomalies.slice(0, 8).map((a) => (
                  <tr key={a.window_start} className="border-b border-rule-soft last:border-0">
                    <td className="num py-1.5">{shortDate(a.window_start)}</td>
                    <td className="num py-1.5 text-right">{count(a.review_count)}</td>
                    <td className="num py-1.5 text-right text-signal">{fixed(a.z_score, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </Panel>
      </div>
    </div>
  )
}

/* --------------------------------------------------------------- pieces -- */

function Row({ label, value, hint }: { label: string; value: string; hint?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <dt className="text-muted" title={hint}>
        {label}
      </dt>
      <dd className="num text-ink">{value}</dd>
    </div>
  )
}

/**
 * Naive versus trust-weighted, on one axis so the shift is a distance rather
 * than two numbers the reader has to subtract in their head.
 */
function SentimentComparison({ naive, trust }: { naive: number | null; trust: number | null }) {
  const toPct = (v: number | null) => ((Math.max(-1, Math.min(1, v ?? 0)) + 1) / 2) * 100
  const naiveX = toPct(naive)
  const trustX = toPct(trust)

  return (
    <div>
      <div className="grid grid-cols-2 gap-4 mb-4">
        <StatTile
          label="S naive"
          value={signed(naive, 4)}
          sub="every review counted equally"
          emphasis
        />
        <StatTile
          label="S trust-weighted"
          value={signed(trust, 4)}
          sub="weighted by credibility"
          emphasis
        />
      </div>

      <div className="relative h-16">
        <div aria-hidden className="absolute inset-x-0 top-7 h-px bg-rule" />
        <div aria-hidden className="absolute top-5 bottom-5 border-l border-dashed border-rule" style={{ left: '50%' }} />

        {/* The shift, drawn as the span between the two readings. */}
        <div
          aria-hidden
          className="absolute top-[26px] h-[3px] bg-signal/70 animate-sweep"
          style={{
            left: `${Math.min(naiveX, trustX)}%`,
            width: `${Math.abs(naiveX - trustX)}%`,
          }}
        />

        <Marker x={naiveX} label="naive" tone="muted" align="top" />
        <Marker x={trustX} label="trust" tone="ink" align="bottom" />

        <div className="absolute inset-x-0 -bottom-1 flex justify-between text-[10px] text-faint">
          <span>−1 negative</span>
          <span>0</span>
          <span>positive +1</span>
        </div>
      </div>
    </div>
  )
}

function Marker({
  x,
  label,
  tone,
  align,
}: {
  x: number
  label: string
  tone: 'ink' | 'muted'
  align: 'top' | 'bottom'
}) {
  const color = tone === 'ink' ? 'var(--color-ink)' : 'var(--color-muted)'
  return (
    <div className="absolute top-0 bottom-0 pointer-events-none" style={{ left: `${x}%` }}>
      <div
        className="absolute w-[2px] -translate-x-1/2"
        style={{ background: color, top: 18, height: 20 }}
      />
      <span
        className={`absolute -translate-x-1/2 label whitespace-nowrap ${align === 'top' ? 'top-0' : 'bottom-1'}`}
        style={{ color }}
      >
        {label}
      </span>
    </div>
  )
}

function IntervalBar({ lo, hi, point }: { lo: number; hi: number; point: number }) {
  const span = Math.max(Math.abs(lo), Math.abs(hi), Math.abs(point), 0.05) * 1.25
  const toPct = (v: number) => ((v + span) / (2 * span)) * 100

  return (
    <div className="relative h-8 mt-3">
      <div aria-hidden className="absolute inset-x-0 top-4 h-px bg-rule" />
      <div
        aria-hidden
        className="absolute top-[13px] h-[7px] bg-signal/20 border-x border-signal/50"
        style={{ left: `${toPct(lo)}%`, width: `${toPct(hi) - toPct(lo)}%` }}
      />
      <div
        aria-hidden
        className="absolute top-2 h-[17px] w-[2px] bg-signal -translate-x-1/2"
        style={{ left: `${toPct(point)}%` }}
      />
      <div
        aria-hidden
        className="absolute top-[9px] h-[15px] border-l border-dashed border-ink/50"
        style={{ left: '50%' }}
      />
      <span className="absolute bottom-0 left-1/2 -translate-x-1/2 text-[10px] text-faint">
        Δ = 0
      </span>
    </div>
  )
}

function RatingHistogram({
  data,
  total,
}: {
  data: { rating: number; count: number }[]
  total: number
}) {
  const max = Math.max(...data.map((d) => d.count), 1)
  return (
    <div className="space-y-1.5">
      {[...data].reverse().map((bin) => (
        <div key={bin.rating} className="flex items-center gap-2.5">
          <span className="num text-[11px] text-muted w-3">{bin.rating}</span>
          <div className="flex-1 h-3.5 bg-rule-soft rounded-[1px] overflow-hidden">
            <div
              className="h-full bg-ink/75"
              style={{ width: `${(bin.count / max) * 100}%` }}
            />
          </div>
          <span className="num text-[11px] text-muted w-16 text-right">
            {percent(total ? bin.count / total : 0, 1)}
          </span>
        </div>
      ))}
    </div>
  )
}

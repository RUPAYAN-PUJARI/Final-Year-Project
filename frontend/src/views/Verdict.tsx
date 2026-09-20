import type { RunReport } from '../lib/api'
import { DensityStrip } from '../components/DensityStrip'
import { FamilyDetail, FamilyIndicators } from '../components/FamilyIndicators'
import { Panel, StatTile, Tag } from '../components/primitives'
import { count, describeDelta, fixed, percent, signed } from '../lib/format'

/**
 * The verdict (SPEC_v3 §6.3, item 1) and the density strip (§6.1).
 *
 * S_naive against S_trust, Δ with its bootstrap interval, E — large, plain and
 * unambiguous — with the confidence tier and the active families *beside* them
 * rather than in a footnote, because what the number is worth depends on what
 * evidence was available to compute it.
 */
export function Verdict({ report }: { report: RunReport }) {
  const v = report.verdict
  const [lo, hi] = v.delta_ci ?? [0, 0]
  const crossesZero = v.delta_ci ? lo <= 0 && hi >= 0 : true
  const families = Object.entries(report.plan.families).map(([family, f]) => ({
    family,
    status: f.status,
    active: f.active,
    skipped: Object.fromEntries(f.skipped.map((name) => [name, report.plan.skipped[name] ?? ''])),
  }))

  return (
    <div className="space-y-3.5">
      <Panel
        title="Credibility of this corpus"
        hint={`Every one of the ${count(v.n)} reviews, placed by its credibility weight. Density on the right is a healthy corpus; a second mass on the left is not.`}
        actions={<Tag>{report.strip.length < v.n ? 'sampled for display' : 'every review'}</Tag>}
      >
        <DensityStrip weights={report.strip} />
        <div className="mt-4 pt-3.5 border-t border-rule-soft grid grid-cols-2 sm:grid-cols-4 gap-4">
          <StatTile label="Mean weight" value={fixed(v.mean_weight, 3)} sub="average credibility" />
          <StatTile label="Median" value={fixed(v.weight_stats?.median, 3)} sub="typical review" />
          <StatTile
            label="Below 0.5"
            value={percent(v.low_credibility_share, 1)}
            sub="share distrusted"
            signal={(v.low_credibility_share ?? 0) > 0.15}
          />
          <StatTile label="Lowest" value={fixed(v.weight_stats?.min, 3)} sub="least credible review" />
        </div>
      </Panel>

      <div className="grid grid-cols-1 lg:grid-cols-[1.3fr_1fr] gap-3.5">
        <Panel
          title="What the reviews say, weighted and unweighted"
          hint="The gap between these two readings is the whole point of the method."
        >
          <Comparison naive={v.naive} trust={v.trust_weighted} />

          <div className="mt-5 pt-4 border-t border-rule-soft">
            <div className="flex items-baseline justify-between gap-4 flex-wrap">
              <div>
                <div className="label">Δ — manipulation index</div>
                <div
                  className={`num text-[34px] leading-[1.1] mt-1 ${
                    Math.abs(v.manipulation_index ?? 0) >= 0.05 ? 'text-signal' : 'text-ink'
                  }`}
                >
                  {signed(v.manipulation_index, 4)}
                </div>
              </div>
              <div className="text-right">
                <div className="label">95% interval</div>
                <div className="num text-sm mt-1 text-ink-soft">
                  [{signed(lo, 4)}, {signed(hi, 4)}]
                </div>
                <div className="text-[11px] text-muted mt-0.5">
                  {v.bootstrap_iterations?.toLocaleString?.('en-GB') ?? ''} resamples
                </div>
              </div>
            </div>
            <p className="text-xs text-ink-soft mt-3 leading-relaxed">{describeDelta(v.manipulation_index)}</p>
            {crossesZero && (
              <p className="text-[11px] text-muted mt-1.5 leading-relaxed">
                The interval includes zero, so this corpus cannot be said to be distorted at this
                sample size.
              </p>
            )}
            {v.note && <p className="text-[11px] text-alert mt-1.5 leading-relaxed">{v.note}</p>}
          </div>
        </Panel>

        <div className="space-y-3.5">
          <Panel title="What could be measured" hint={report.plan.tier.reason}>
            <FamilyIndicators families={families} tier={report.plan.tier} />
            <div className="mt-3.5 pt-3 border-t border-rule-soft grid grid-cols-2 gap-4">
              <StatTile label="Exposure E" value={fixed(v.manipulation_exposure, 4)} sub="mean(1 − w)" />
              <StatTile
                label="Features"
                value={`${report.plan.active.length} / 37`}
                sub={`${Object.keys(report.plan.skipped).length} skipped`}
              />
            </div>
          </Panel>

          <Panel title="Provenance">
            <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-[11px]">
              <dt className="text-muted">Corpus</dt>
              <dd className="text-ink">
                {report.dataset.display_name} / {report.dataset.slice_label}
              </dd>
              <dt className="text-muted">Licence</dt>
              <dd className="text-ink" title={report.dataset.licence_source}>
                {report.dataset.licence}
              </dd>
              <dt className="text-muted">Sample</dt>
              <dd className="num text-ink">
                {count(report.load.sample_size)} of {count(report.load.pool_rows)} · seed{' '}
                {report.run.seed}
              </dd>
              <dt className="text-muted">Instrument</dt>
              <dd className="num text-ink">{report.instrument.id}</dd>
              <dt className="text-muted">Cite</dt>
              <dd className="text-ink-soft leading-snug">{report.dataset.citation}</dd>
            </dl>
            {report.load.excluded_for_instrument.reviews > 0 && (
              <p className="text-[11px] text-muted mt-2.5 leading-relaxed">
                {count(report.load.excluded_for_instrument.reviews)} reviews were excluded because the
                instrument trained on them.
              </p>
            )}
          </Panel>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5">
        <Panel
          title="What drove the correction"
          hint="Each review's exact share of Δ. These shares sum to Δ."
        >
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-muted border-b border-rule-soft">
                <th className="font-normal py-1.5">Product</th>
                <th className="font-normal text-right">Reviews</th>
                <th className="font-normal text-right">Mean w</th>
                <th className="font-normal text-right">Share of Δ</th>
              </tr>
            </thead>
            <tbody>
              {report.drivers.products.slice(0, 8).map((p) => (
                <tr key={p.product_id} className="border-b border-rule-soft/60">
                  <td className="num py-1.5 truncate max-w-[10rem]" title={p.product_id}>
                    {p.product_id}
                  </td>
                  <td className="num text-right">{count(p.reviews)}</td>
                  <td className="num text-right">{fixed(p.mean_w, 3)}</td>
                  <td className="num text-right text-signal">{signed(p.contribution, 5)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>

        <Panel title="Every family, in detail">
          <FamilyDetail families={families} />
        </Panel>
      </div>

      <Panel title="How to read this">
        <p className="text-[11px] text-muted leading-relaxed">{report.caption}</p>
      </Panel>
    </div>
  )
}

function Comparison({ naive, trust }: { naive: number | null; trust: number | null }) {
  const scale = (value: number | null) => ((Math.max(-1, Math.min(1, value ?? 0)) + 1) / 2) * 100
  return (
    <div>
      <div className="flex items-baseline justify-between gap-6">
        <div>
          <div className="label">S_naive</div>
          <div className="num text-[26px] leading-8 mt-1 text-muted">{signed(naive, 4)}</div>
          <div className="text-[11px] text-muted mt-0.5">every review counted equally</div>
        </div>
        <div className="text-right">
          <div className="label">S_trust</div>
          <div className="num text-[26px] leading-8 mt-1 text-ink">{signed(trust, 4)}</div>
          <div className="text-[11px] text-muted mt-0.5">weighted by credibility</div>
        </div>
      </div>
      <div className="relative h-8 mt-4">
        <div className="absolute inset-x-0 top-1/2 h-px bg-rule" />
        <div aria-hidden className="absolute top-0 bottom-0 border-l border-dashed border-rule" style={{ left: '50%' }} />
        <Marker position={scale(naive)} label="naive" tone="muted" />
        <Marker position={scale(trust)} label="trust" tone="ink" />
      </div>
      <div className="flex justify-between text-[10px] text-faint mt-1">
        <span>−1 negative</span>
        <span>0</span>
        <span>+1 positive</span>
      </div>
    </div>
  )
}

function Marker({ position, label, tone }: { position: number; label: string; tone: 'ink' | 'muted' }) {
  return (
    <div className="absolute top-0 bottom-0 flex flex-col items-center" style={{ left: `${position}%` }}>
      <span className={`w-px flex-1 ${tone === 'ink' ? 'bg-ink' : 'bg-muted'}`} />
      <span className={`text-[10px] ${tone === 'ink' ? 'text-ink' : 'text-muted'}`}>{label}</span>
    </div>
  )
}

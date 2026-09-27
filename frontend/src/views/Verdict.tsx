import type { RunReport, TemplateReuse } from '../lib/api'
import { DensityStrip } from '../components/DensityStrip'
import { FamilyDetail, FamilyIndicators } from '../components/FamilyIndicators'
import { LeastCredible } from '../components/LeastCredible'
import { ContributionBars, RatingMix, SentimentGap, WeightHistogram } from '../components/charts'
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
export function Verdict({ report, onOpenReviews }: { report: RunReport; onOpenReviews?: () => void }) {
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
      {report.template?.warning && <TemplateWarning template={report.template} />}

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

      <div className="grid grid-cols-1 lg:grid-cols-[1.3fr_1fr] gap-3.5 items-start">
        <div className="space-y-3.5">
          <Panel
            title="What the reviews say, weighted and unweighted"
            hint="The gap between these two readings is the whole point of the method."
          >
          <SentimentGap naive={v.naive} trust={v.trust_weighted} />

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

          <Panel title="Rating shape" hint="What the stars look like before any weighting.">
            <RatingMix ratings={report.histograms.rating} />
          </Panel>
        </div>

        <div className="space-y-3.5">
          <Panel title="What could be measured" hint={report.plan.tier.reason}>
            <FamilyIndicators families={families} tier={report.plan.tier} />
            <div className="mt-3.5 pt-3 border-t border-rule-soft grid grid-cols-2 gap-4">
              <StatTile label="Exposure E" value={fixed(v.manipulation_exposure, 4)} sub="mean(1 − w)" />
              <StatTile
                label="Features"
                value={`${report.plan.active.length} / ${report.plan.total ?? 37}`}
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

      <Panel
        title="The least credible reviews"
        hint="Ordered by credibility weight, lowest first. These are the sentences behind the number above."
        actions={<Tag>{report.plan.tier.level} confidence</Tag>}
      >
        {(report.domain?.warning || report.plan.tier.level === 'low') && (
          <div className="mb-3 border border-alert/45 bg-alert/5 rounded-[2px] p-2.5">
            <p className="text-[11px] text-alert leading-relaxed">
              {report.domain?.warning ??
                'This corpus supports text evidence only, so these weights rest on how the writing ' +
                  'reads rather than on who posted it or when. Short or unusual reviews can score low ' +
                  'without being manipulated.'}
            </p>
            <p className="text-[11px] text-muted leading-relaxed mt-1.5">
              A low weight is a reason to look, never a finding about the reviewer.
            </p>
          </div>
        )}
        <LeastCredible runId={report.run.run_id} onOpenReviews={onOpenReviews} />
      </Panel>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-3.5 items-start">
        <Panel
          title="Where the weights land"
          hint="The same reviews as the strip above, counted into bins."
        >
          <WeightHistogram bins={report.histograms.weight} />
        </Panel>

        <Panel
          title="What drove the correction"
          hint="Each product's exact share of Δ. These shares sum to Δ."
        >
          <ContributionBars products={report.drivers.products} />
        </Panel>
      </div>

      <Panel title="Every family, in detail">
        <FamilyDetail families={families} />
      </Panel>

      <Panel title="How to read this">
        <p className="text-[11px] text-muted leading-relaxed">{report.caption}</p>
      </Panel>
    </div>
  )
}

/**
 * A corpus assembled from a small set of sentences, named before any number.
 *
 * It sits above the verdict because it changes how every figure below it
 * reads: the weights rank reviews against each other, and when none of them
 * was independently written, the highest-weighted ones are templated too. The
 * reused sentences are shown so the claim can be checked at a glance rather
 * than taken on trust.
 */
function TemplateWarning({ template }: { template: TemplateReuse }) {
  return (
    <section
      className="border border-alert/45 bg-alert/5 rounded-[2px] p-3.5"
      aria-label="This corpus looks assembled from templates"
    >
      <div className="flex items-baseline justify-between gap-3 flex-wrap">
        <h2 className="text-sm text-alert font-medium">This corpus looks assembled from templates</h2>
        <span className="num text-[11px] text-alert">
          {count(template.distinct_sentences)} distinct sentences · {count(template.sentences)} in all
        </span>
      </div>
      <p className="text-xs text-ink-soft leading-relaxed mt-1.5">{template.warning}</p>
      {template.top.length > 0 && (
        <div className="mt-3 pt-2.5 border-t border-alert/25">
          <div className="label mb-1.5">Most reused sentences</div>
          <ul className="space-y-1">
            {template.top.map((row) => (
              <li key={row.sentence} className="flex items-baseline gap-3 text-[11px]">
                <span className="num text-alert w-20 shrink-0 text-right">
                  {count(row.reviews)} reviews
                </span>
                <span className="text-ink-soft">“{row.sentence}”</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  )
}

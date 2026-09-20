import type { FamilyIndicator, FamilyStatus, Tier } from '../lib/api'

/**
 * The four signal families, as four small indicators (SPEC_v3 §6.2).
 *
 * A reader has to be able to tell, before pressing Analyse, that a corpus
 * without reviewer ids will produce a weaker result and why. The mark is filled
 * when every feature in the family runs, half-filled when some do, hollow when
 * none can, and struck through when the family is switched off in config.
 *
 * Hovering names the features that were skipped and the reason for each. The
 * reasons are the API's own words; nothing is paraphrased here.
 */

const LETTER: Record<string, string> = {
  linguistic: 'L',
  behavioural: 'B',
  temporal: 'T',
  relational: 'R',
}

const STATUS_LABEL: Record<FamilyStatus, string> = {
  active: 'fully available',
  partial: 'partly available',
  unavailable: 'not available',
  disabled: 'switched off in config/features.yaml',
}

function Mark({ status }: { status: FamilyStatus }) {
  if (status === 'active') return <span aria-hidden className="block w-full h-full bg-ink" />
  if (status === 'partial')
    return (
      <span aria-hidden className="block w-full h-full relative overflow-hidden">
        <span className="absolute inset-y-0 left-0 w-1/2 bg-ink" />
      </span>
    )
  if (status === 'disabled')
    return (
      <span aria-hidden className="block w-full h-full relative">
        <span className="absolute left-0 right-0 top-1/2 h-px bg-muted" />
      </span>
    )
  return <span aria-hidden className="block w-full h-full" />
}

export function FamilyIndicators({
  families,
  tier,
  size = 'normal',
}: {
  families: FamilyIndicator[]
  tier?: Tier
  size?: 'normal' | 'small'
}) {
  const box = size === 'small' ? 'w-3.5 h-3.5' : 'w-4 h-4'
  return (
    <div className="flex items-center gap-2.5 flex-wrap">
      <ul className="flex items-center gap-1.5" aria-label="Signal families available for this corpus">
        {families.map((family) => {
          const skipped = Object.entries(family.skipped)
          const title = [
            `${family.family}: ${STATUS_LABEL[family.status]}`,
            `${family.active.length} feature${family.active.length === 1 ? '' : 's'} active`,
            ...skipped.map(([feature, why]) => `· ${feature} — ${why}`),
          ].join('\n')
          return (
            <li key={family.family} className="flex items-center gap-1" title={title}>
              <span
                className={`${box} border ${
                  family.status === 'unavailable' ? 'border-rule' : 'border-ink'
                } rounded-[1px] p-px`}
              >
                <Mark status={family.status} />
              </span>
              <span className="text-[10px] text-muted num" aria-hidden>
                {LETTER[family.family] ?? family.family[0].toUpperCase()}
              </span>
              <span className="sr-only">
                {family.family}: {STATUS_LABEL[family.status]}
              </span>
            </li>
          )
        })}
      </ul>
      {tier && (
        <span
          className={`text-[11px] px-1.5 py-px border rounded-[2px] ${
            tier.level === 'high'
              ? 'border-rule text-ink'
              : tier.level === 'moderate'
                ? 'border-rule text-ink-soft'
                : 'border-alert/45 text-alert'
          }`}
          title={tier.reason}
        >
          {tier.level} confidence
        </span>
      )}
    </div>
  )
}

/** The same information in prose, for the results view where there is room. */
export function FamilyDetail({ families }: { families: FamilyIndicator[] }) {
  return (
    <dl className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-2.5">
      {families.map((family) => {
        const skipped = Object.entries(family.skipped)
        return (
          <div key={family.family} className="min-w-0">
            <dt className="flex items-baseline gap-2">
              <span className="text-[13px] text-ink capitalize">{family.family}</span>
              <span
                className={`text-[11px] ${
                  family.status === 'unavailable' || family.status === 'disabled'
                    ? 'text-alert'
                    : 'text-muted'
                }`}
              >
                {family.active.length} of {family.active.length + skipped.length}
              </span>
            </dt>
            <dd className="text-xs text-muted mt-0.5 leading-relaxed">
              {skipped.length === 0 ? (
                'Every feature in this family ran.'
              ) : (
                <ul className="space-y-0.5">
                  {skipped.map(([feature, why]) => (
                    <li key={feature}>
                      <code className="num text-[11px] text-ink-soft">{feature}</code> — {why}
                    </li>
                  ))}
                </ul>
              )}
            </dd>
          </div>
        )
      })}
    </dl>
  )
}

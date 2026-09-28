import { useState } from 'react'
import { api } from '../lib/api'
import type { ReviewItem } from '../lib/api'
import { useAsync } from '../lib/hooks'
import {
  Button,
  EmptyState,
  ErrorState,
  LoadingPanel,
  Pagination,
  Panel,
  Skeleton,
  WeightBadge,
} from '../components/primitives'
import { fixed, percent, shortDate, signed } from '../lib/format'

type SortKey = 'timestamp' | 'w' | 'rating' | 's' | 'contribution' | 'sentence_reuse'

const COLUMNS: { key: SortKey; label: string; align: 'left' | 'right'; width?: string }[] = [
  { key: 'timestamp', label: 'Date', align: 'left', width: 'w-24' },
  { key: 'rating', label: 'Rating', align: 'right', width: 'w-16' },
  { key: 's', label: 'Sentiment', align: 'right', width: 'w-20' },
  { key: 'contribution', label: 'Share of Δ', align: 'right', width: 'w-24' },
  { key: 'sentence_reuse', label: 'Reused', align: 'right', width: 'w-20' },
  { key: 'w', label: 'Credibility', align: 'right', width: 'w-24' },
]

/**
 * Reviews — a sortable table with the credibility weight per row and an
 * expandable explanation. Every down-weighting arrives with its reason
 * attached; a score with no account of itself is an oracle, not an audit.
 */
export function Reviews({
  runId,
  templateWarning = null,
}: {
  runId: string
  /** Set when the corpus is template-assembled; repeated here because a deep
   *  link can land on this tab without passing the verdict. */
  templateWarning?: string | null
}) {
  const [page, setPage] = useState(1)
  const [sort, setSort] = useState<SortKey>('w')
  const [descending, setDescending] = useState(false)
  const [onlyDoubtful, setOnlyDoubtful] = useState(false)
  const [expanded, setExpanded] = useState<string | null>(null)

  const { data, loading, error, reload } = useAsync(
    () =>
      api.reviews(runId, {
        page,
        size: 25,
        sort,
        order: descending ? 'desc' : 'asc',
        maxWeight: onlyDoubtful ? 0.5 : null,
      }),
    [runId, page, sort, descending, onlyDoubtful],
  )

  const toggleSort = (key: SortKey) => {
    if (key === sort) {
      setDescending((d) => !d)
    } else {
      setSort(key)
      setDescending(key !== 'w')
    }
    setPage(1)
  }

  if (error) return <ErrorState error={error} onRetry={reload} />

  return (
    <Panel
      title="Reviews"
      hint="Sorted by credibility by default, so the reviews the model trusts least come first."
      actions={
        <Button active={onlyDoubtful} onClick={() => { setOnlyDoubtful((v) => !v); setPage(1) }}>
          {onlyDoubtful ? 'Showing w ≤ 0.5' : 'Only w ≤ 0.5'}
        </Button>
      }
      bodyClassName="!px-0 !pb-0"
    >
      {templateWarning && (
        <p className="mx-4 mb-3 border border-alert/45 bg-alert/5 rounded-[2px] p-2.5 text-[11px] text-alert leading-relaxed">
          This corpus looks assembled from templates — the Reused column shows how much of each review
          appears word for word in others. A high credibility weight here does not mark a review as
          genuine; see the verdict for the full finding.
        </p>
      )}
      {loading && !data ? (
        <div className="px-4 pb-4">
          <LoadingPanel label="Loading reviews" rows={8} />
        </div>
      ) : !data || data.items.length === 0 ? (
        <EmptyState
          title={onlyDoubtful ? 'Nothing below the threshold' : 'No reviews'}
          body={
            onlyDoubtful
              ? 'Every review in this sample scored above 0.5. Clear the filter to see the full set.'
              : 'This run scored no reviews.'
          }
          action={
            onlyDoubtful ? (
              <Button onClick={() => setOnlyDoubtful(false)}>Show all reviews</Button>
            ) : undefined
          }
        />
      ) : (
        <>
          <div className="overflow-x-auto">
            <table className="w-full text-xs min-w-[640px]">
              <thead>
                <tr className="border-b border-rule">
                  <th className="label text-left font-semibold px-4 py-2">Review</th>
                  {COLUMNS.map((col) => (
                    <th
                      key={col.key}
                      className={`label font-semibold px-3 py-2 ${col.width ?? ''} ${
                        col.align === 'right' ? 'text-right' : 'text-left'
                      }`}
                    >
                      <button
                        onClick={() => toggleSort(col.key)}
                        className="inline-flex items-center gap-1 hover:text-ink transition-colors"
                        aria-label={`Sort by ${col.label}`}
                      >
                        {col.label}
                        <span aria-hidden className={sort === col.key ? 'text-ink' : 'opacity-0'}>
                          {descending ? '↓' : '↑'}
                        </span>
                      </button>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className={loading ? 'opacity-55 transition-opacity' : 'transition-opacity'}>
                {data.items.map((review) => (
                  <ReviewRow
                    key={review.review_id}
                    review={review}
                    runId={runId}
                    expanded={expanded === review.review_id}
                    onToggle={() =>
                      setExpanded((current) =>
                        current === review.review_id ? null : review.review_id,
                      )
                    }
                  />
                ))}
              </tbody>
            </table>
          </div>

          <div className="px-4 py-3 border-t border-rule">
            <Pagination
              page={data.page}
              pages={data.pages}
              total={data.total}
              onChange={setPage}
              noun="reviews"
            />
          </div>
        </>
      )}
    </Panel>
  )
}

function ReviewRow({
  review,
  runId,
  expanded,
  onToggle,
}: {
  review: ReviewItem
  runId: string
  expanded: boolean
  onToggle: () => void
}) {
  return (
    <>
      <tr
        className="border-b border-rule-soft hover:bg-raised transition-colors cursor-pointer"
        onClick={onToggle}
      >
        <td className="px-4 py-2.5 align-top">
          <button
            onClick={(e) => {
              e.stopPropagation()
              onToggle()
            }}
            className="text-left w-full group"
            aria-expanded={expanded}
          >
            <div className="flex items-baseline gap-2">
              <span aria-hidden className="text-muted text-[10px] mt-0.5">
                {expanded ? '▾' : '▸'}
              </span>
              <span className="text-ink font-medium group-hover:underline underline-offset-2">
                {review.title || 'Untitled review'}
              </span>
              {review.verified_purchase === false && (
                <span className="text-[10px] text-muted border border-rule px-1 rounded-[2px]">
                  unverified
                </span>
              )}
            </div>
            <p className="text-muted mt-0.5 line-clamp-2 leading-snug pl-4 max-w-2xl">
              {review.body}
            </p>
            <div className="num text-[10px] text-faint mt-1 pl-4">{review.reviewer_ref}</div>
          </button>
        </td>
        <td className="num px-3 py-2.5 align-top text-muted">{shortDate(review.timestamp)}</td>
        <td className="num px-3 py-2.5 align-top text-right">{fixed(review.rating, 1)}</td>
        <td className="num px-3 py-2.5 align-top text-right">{signed(review.s, 2)}</td>
        <td className="num px-3 py-2.5 align-top text-right text-muted" title="This review's exact share of Δ">
          {signed(review.contribution, 5)}
        </td>
        <td
          className={`num px-3 py-2.5 align-top text-right ${
            (review.sentence_reuse ?? 0) >= 1 ? 'text-alert' : 'text-muted'
          }`}
          title={
            review.sentence_reuse === null
              ? 'No sentence long enough to compare'
              : 'Share of this review’s sentences that also appear in another review'
          }
        >
          {review.sentence_reuse === null ? '—' : percent(review.sentence_reuse, 0)}
        </td>
        <td className="px-3 py-2.5 align-top text-right">
          <WeightBadge band={review.band} weight={review.w} />
        </td>
      </tr>
      {expanded && (
        <tr className="border-b border-rule-soft bg-raised">
          <td colSpan={7} className="px-4 py-3">
            <ExplanationPanel runId={runId} reviewId={review.review_id} review={review} />
          </td>
        </tr>
      )}
    </>
  )
}

function ExplanationPanel({ runId, reviewId, review }: { runId: string; reviewId: string; review: ReviewItem }) {
  const { data, loading, error, reload } = useAsync(() => api.explanation(runId, reviewId), [runId, reviewId])

  if (loading) {
    return (
      <div className="space-y-2 animate-fade-up">
        <Skeleton className="h-3 w-2/3" />
        <Skeleton className="h-3 w-1/2" />
        <Skeleton className="h-3 w-3/4" />
      </div>
    )
  }
  if (error) return <ErrorState error={error} onRetry={reload} />
  if (!data) return null

  // The reasons that explain the verdict read as the main text; the ones that
  // pointed the other way stay visible but secondary. A trusted review is
  // explained by what supports it, not by the weak signals it outweighed.
  const trusted = data.weight >= 0.75
  const explainsVerdict = (direction: string) => (direction === 'reduces credibility') !== trusted

  return (
    <div className="animate-fade-up grid grid-cols-1 lg:grid-cols-[1.1fr_1fr] gap-5">
      <div>
        <p className="text-xs text-ink leading-relaxed">{data.summary}</p>

        <ul className="mt-3 space-y-1.5">
          {data.reason_detail.map((reason) => (
            <li key={reason.feature} className="flex items-start gap-2 text-xs">
              <span
                aria-hidden
                className="mt-[7px] w-1.5 h-1.5 rounded-full shrink-0"
                style={{
                  background:
                    reason.direction === 'reduces credibility'
                      ? 'var(--color-signal)'
                      : 'var(--color-muted)',
                }}
              />
              <span className={explainsVerdict(reason.direction) ? 'text-ink' : 'text-muted'}>
                {reason.text}
              </span>
            </li>
          ))}
          {data.reason_detail.length === 0 && (
            <li className="text-xs text-muted">
              No individual signal stood out enough to describe. The weight comes from the
              combination rather than any one observation.
            </li>
          )}
        </ul>

        <p className="text-[11px] text-faint mt-3 leading-relaxed border-l-2 border-rule pl-2.5">
          {data.disclaimer}
        </p>
      </div>

      <div>
        <div className="label mb-1">SHAP contributions toward manipulation</div>
        <p className="text-[10px] text-faint mb-2 flex items-center gap-3">
          <span className="flex items-center gap-1">
            <span aria-hidden className="inline-block w-2.5 h-[7px]" style={{ background: 'var(--color-signal)' }} />
            pushes toward manipulation
          </span>
          <span className="flex items-center gap-1">
            <span aria-hidden className="inline-block w-2.5 h-[7px]" style={{ background: 'var(--color-muted)' }} />
            pushes toward credible
          </span>
        </p>
        <ShapBars contributions={data.contributions.slice(0, 8)} />

        <dl className="mt-3 pt-2.5 border-t border-rule-soft grid grid-cols-3 gap-2 text-[11px]">
          <Metric label="Tabular" value={fixed(data.p_tabular, 3)} />
          <Metric label="Text" value={fixed(data.p_text, 3)} />
          <Metric label="Fused" value={fixed(data.p_manipulated, 3)} />
        </dl>
        <p className="text-[10px] text-faint mt-2">
          Branch probabilities of manipulation. Weight w = 1 − fused ={' '}
          <span className="num">{fixed(review.w, 3)}</span>. Attribution: {data.backend}.
        </p>
      </div>
    </div>
  )
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-muted">{label}</dt>
      <dd className="num text-ink">{value}</dd>
    </div>
  )
}

/** One review's SHAP contributions. Distinct from charts.tsx's
 * `ContributionBars`, which ranks whole products against Δ. */
function ShapBars({
  contributions,
}: {
  contributions: { feature: string; value: number; shap_value: number }[]
}) {
  const max = Math.max(...contributions.map((c) => Math.abs(c.shap_value)), 1e-6)

  return (
    <ul className="space-y-1">
      {contributions.map((c) => {
        const share = (Math.abs(c.shap_value) / max) * 50
        const pushesAgainst = c.shap_value > 0
        return (
          <li key={c.feature} className="flex items-center gap-2 text-[11px]">
            <span className="num text-muted truncate w-[168px]" title={c.feature}>
              {c.feature}
            </span>
            <span className="relative flex-1 h-3">
              <span aria-hidden className="absolute inset-y-0 left-1/2 w-px bg-rule" />
              <span
                className="absolute top-[3px] h-[7px]"
                style={{
                  left: pushesAgainst ? '50%' : `${50 - share}%`,
                  width: `${share}%`,
                  background: pushesAgainst ? 'var(--color-signal)' : 'var(--color-muted)',
                }}
              />
            </span>
            <span className="num text-faint w-14 text-right">{signed(c.shap_value, 3)}</span>
          </li>
        )
      })}
    </ul>
  )
}

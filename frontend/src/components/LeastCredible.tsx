import { useState } from 'react'
import { api } from '../lib/api'
import type { ReviewItem } from '../lib/api'
import { useAsync } from '../lib/hooks'
import { EmptyState, ErrorState, LoadingPanel, WeightBadge } from './primitives'
import { fixed, signed } from '../lib/format'

/**
 * The reviews the model trusts least, with their text.
 *
 * Every other panel reports an aggregate. This one answers the question those
 * aggregates raise — *which reviews?* — because a Δ nobody can trace back to
 * sentences is an assertion rather than an audit. The rows are ordered by
 * weight ascending, so the worst offender is first.
 *
 * The wording stays descriptive. A low weight means the system observed
 * patterns that often accompany inauthentic reviews; it is not a finding that
 * anyone acted dishonestly, and the copy here must never imply that it is.
 */
export function LeastCredible({ runId, onOpenReviews }: { runId: string; onOpenReviews?: () => void }) {
  const [expanded, setExpanded] = useState<string | null>(null)
  const page = useAsync(
    () => api.reviews(runId, { page: 1, size: 6, sort: 'w', order: 'asc', maxWeight: null }),
    [runId],
  )

  if (page.error) return <ErrorState error={page.error} onRetry={page.reload} />
  if (!page.data) return <LoadingPanel label="Finding the least credible reviews" rows={4} />
  if (page.data.items.length === 0) {
    return <EmptyState title="No reviews to show" body="This run scored no reviews." />
  }

  return (
    <div>
      <ul className="divide-y divide-rule-soft">
        {page.data.items.map((review) => (
          <Row
            key={review.review_id}
            review={review}
            open={expanded === review.review_id}
            onToggle={() =>
              setExpanded(expanded === review.review_id ? null : review.review_id)
            }
          />
        ))}
      </ul>
      {onOpenReviews && (
        <button
          onClick={onOpenReviews}
          className="mt-3 text-[11px] text-muted hover:text-ink underline underline-offset-2"
        >
          Every review, sortable and filterable, with its full explanation →
        </button>
      )}
    </div>
  )
}

function Row({ review, open, onToggle }: { review: ReviewItem; open: boolean; onToggle: () => void }) {
  const text = [review.title, review.body].filter(Boolean).join(' — ')
  return (
    <li className="py-2.5 first:pt-0">
      <div className="flex items-start gap-3">
        <div className="shrink-0 pt-0.5">
          <WeightBadge band={review.band} weight={review.w} />
        </div>
        <div className="min-w-0 flex-1">
          <p
            className={`text-xs text-ink-soft leading-relaxed ${open ? '' : 'line-clamp-2'}`}
            title={open ? undefined : text}
          >
            {text}
          </p>
          <div className="flex items-center gap-3 mt-1 text-[10px] text-muted num flex-wrap">
            <span>{review.rating === null ? 'no rating' : `${fixed(review.rating, 0)}★`}</span>
            <span className="truncate max-w-[9rem]" title={review.product_id}>
              {review.product_id}
            </span>
            {review.verified_purchase === false && <span>unverified purchase</span>}
            {review.contribution !== null && Math.abs(review.contribution) > 1e-9 && (
              <span title="This review's exact share of Δ">Δ share {signed(review.contribution, 5)}</span>
            )}
            <button
              onClick={onToggle}
              className="text-muted hover:text-ink underline underline-offset-2"
              aria-expanded={open}
            >
              {open ? 'less' : 'more'}
            </button>
          </div>
        </div>
      </div>
    </li>
  )
}

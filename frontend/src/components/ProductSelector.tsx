import { useEffect, useState } from 'react'
import { api } from '../lib/api'
import type { ProductListItem } from '../lib/api'
import { useAsync, useDebounced } from '../lib/hooks'
import { Button, ErrorState, Skeleton } from './primitives'
import { count, percent, signed } from '../lib/format'

const SORTS: { key: string; label: string; descending: boolean }[] = [
  { key: 'manipulation_index', label: 'Δ', descending: true },
  { key: 'manipulation_exposure', label: 'Exposure', descending: true },
  { key: 'review_count', label: 'Volume', descending: true },
]

/**
 * Product selector.
 *
 * Sorted by Δ by default rather than alphabetically: the reason to open this
 * tool is to find the distorted listings, so they should be at the top before
 * anyone types anything.
 */
export function ProductSelector({
  selected,
  onSelect,
  onNavigateAway,
}: {
  selected: string | null
  onSelect: (productId: string) => void
  onNavigateAway?: () => void
}) {
  const [search, setSearch] = useState('')
  const [sort, setSort] = useState(SORTS[0])
  const [page, setPage] = useState(1)
  const debouncedSearch = useDebounced(search, 250)

  useEffect(() => setPage(1), [debouncedSearch, sort])

  const { data, loading, error, reload } = useAsync(
    () =>
      api.products({
        page,
        page_size: 40,
        search: debouncedSearch || undefined,
        sort: sort.key,
        descending: sort.descending,
      }),
    [page, debouncedSearch, sort],
  )

  // Land on something rather than an empty pane.
  useEffect(() => {
    if (!selected && data?.items.length) onSelect(data.items[0].product_id)
  }, [data, selected, onSelect])

  return (
    <div className="flex flex-col h-full min-h-0">
      <div className="px-3 pt-3 pb-2.5 border-b border-rule space-y-2">
        <label className="block">
          <span className="sr-only">Search products</span>
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search product id…"
            className="w-full bg-ground border border-rule rounded-[2px] px-2.5 py-1.5 text-xs num placeholder:font-sans placeholder:text-faint focus:border-ink transition-colors"
          />
        </label>
        <div className="flex items-center gap-1">
          <span className="label mr-0.5">Sort</span>
          {SORTS.map((option) => (
            <Button
              key={option.key}
              active={sort.key === option.key}
              onClick={() => setSort(option)}
            >
              {option.label}
            </Button>
          ))}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto min-h-0">
        {error ? (
          <div className="p-3">
            <ErrorState error={error} onRetry={reload} />
          </div>
        ) : loading && !data ? (
          <div className="p-3 space-y-2">
            {Array.from({ length: 9 }, (_, i) => (
              <Skeleton key={i} className="h-11" />
            ))}
          </div>
        ) : !data || data.items.length === 0 ? (
          <p className="p-4 text-xs text-muted leading-relaxed">
            No product matches “{search}”. Clear the search to see the full catalogue.
          </p>
        ) : (
          <ul className={loading ? 'opacity-60 transition-opacity' : 'transition-opacity'}>
            {data.items.map((product) => (
              <ProductRow
                key={product.product_id}
                product={product}
                active={product.product_id === selected}
                onSelect={() => {
                  onSelect(product.product_id)
                  onNavigateAway?.()
                }}
              />
            ))}
          </ul>
        )}
      </div>

      {data && data.pages > 1 && (
        <div className="px-3 py-2 border-t border-rule flex items-center justify-between gap-2">
          <Button onClick={() => setPage((p) => p - 1)} disabled={page <= 1}>
            ←
          </Button>
          <span className="num text-[11px] text-muted">
            {page} / {data.pages} · {count(data.total)}
          </span>
          <Button onClick={() => setPage((p) => p + 1)} disabled={page >= data.pages}>
            →
          </Button>
        </div>
      )}
    </div>
  )
}

function ProductRow({
  product,
  active,
  onSelect,
}: {
  product: ProductListItem
  active: boolean
  onSelect: () => void
}) {
  const delta = product.manipulation_index ?? 0
  const exposure = product.manipulation_exposure ?? 0
  const notable = Math.abs(delta) >= 0.05

  return (
    <li>
      <button
        onClick={onSelect}
        aria-current={active ? 'true' : undefined}
        className={`w-full text-left px-3 py-2 border-b border-rule-soft transition-colors ${
          active ? 'bg-raised border-l-2 border-l-ink pl-[10px]' : 'hover:bg-raised border-l-2 border-l-transparent'
        }`}
      >
        <div className="flex items-baseline justify-between gap-2">
          <span className="num text-xs text-ink truncate">{product.product_id}</span>
          <span
            className={`num text-xs shrink-0 ${notable ? 'text-signal' : 'text-muted'}`}
            title="Manipulation index Δ"
          >
            {signed(delta, 3)}
          </span>
        </div>
        <div className="flex items-center justify-between gap-2 mt-1">
          <span className="text-[10px] text-faint truncate">
            {product.category ?? 'uncategorised'} · {count(product.review_count)} reviews
          </span>
          <span className="num text-[10px] text-faint shrink-0" title="Manipulation exposure E">
            E {percent(exposure, 0)}
          </span>
        </div>
        {/* A two-tone bar: the share of this corpus the model does not trust. */}
        <div aria-hidden className="mt-1.5 h-[3px] bg-rule-soft rounded-[1px] overflow-hidden flex">
          <span className="h-full bg-ink" style={{ width: `${(1 - exposure) * 100}%` }} />
          <span className="h-full bg-signal" style={{ width: `${exposure * 100}%` }} />
        </div>
      </button>
    </li>
  )
}

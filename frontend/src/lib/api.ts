/**
 * Typed client for the TrustLens API.
 *
 * Types mirror `src/api/schemas.py` and the report written by
 * `src/runs/executor.py`. In development requests go through Vite's proxy to
 * `/api/v1`; set `VITE_API_BASE` to point at a deployed API instead.
 */

const BASE = import.meta.env.VITE_API_BASE ?? '/api/v1'

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly detail?: string,
  ) {
    super(message)
    this.name = 'ApiError'
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${BASE}${path}`, { headers: { Accept: 'application/json' }, ...init })
  } catch {
    throw new ApiError(
      'Could not reach the TrustLens API.',
      0,
      'Start it with `python -m src.cli serve`, then reload this page.',
    )
  }
  if (!response.ok) {
    let detail: string | undefined
    try {
      const body = await response.json()
      detail = typeof body?.detail === 'string' ? body.detail : JSON.stringify(body?.detail)
    } catch {
      detail = undefined
    }
    throw new ApiError(
      response.status === 404 ? 'Not found.' : 'The API returned an error.',
      response.status,
      detail,
    )
  }
  // 204 No Content (a delete) has no body to parse; reading one would throw.
  if (response.status === 204) return undefined as T
  return (await response.json()) as T
}

function post<T>(path: string, body: unknown): Promise<T> {
  return request<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(body),
  })
}

/* ---------------------------------------------------------------- types -- */

export type FamilyStatus = 'active' | 'partial' | 'unavailable' | 'disabled'

export interface FamilyIndicator {
  family: string
  status: FamilyStatus
  active: string[]
  skipped: Record<string, string>
}

export interface Tier {
  level: 'high' | 'moderate' | 'low'
  reason: string
}

export interface SliceInfo {
  id: string
  label: string
  approx_size: number
  cached: boolean
}

export interface Capabilities {
  has_reviewer_id: boolean
  has_timestamp: boolean
  has_verified_flag: boolean
  has_weak_labels: boolean
  has_product_id: boolean
  has_helpful_votes: boolean
  has_category: boolean
  timestamp_resolution: string | null
  rating_scale: string
  approx_size: number
  language: string
}

export interface DatasetCard {
  id: string
  display_name: string
  source: string
  licence: string
  licence_source: string
  citation: string
  homepage: string
  description: string
  notes: string[]
  approx_size: number
  capabilities: Capabilities
  families: FamilyIndicator[]
  tier: Tier
  slices: SliceInfo[]
  availability: string
  withheld_reason: string | null
  /** Uploads and scrapes can be removed; the shipped catalogue cannot. */
  removable: boolean
}

export interface Catalogue {
  datasets: DatasetCard[]
  withheld: { id: string; display_name: string; licence: string; reason: string }[]
  sample_sizes: number[]
  instrument_built: boolean
}

export interface RunSummary {
  dataset: string
  slice: string
  licence: string
  n: number
  sample_size_requested: number | null
  pool_rows: number
  naive: number | null
  trust_weighted: number | null
  delta: number | null
  delta_ci: [number, number] | null
  exposure: number | null
  low_credibility_share: number | null
  tier: Tier
  plan_id: string
  active: string[]
  /** Features that existed when the run was taken; absent on older runs (37). */
  features_total?: number
  families: Record<string, FamilyStatus>
  instrument_id: string
}

export interface ScrapeTarget {
  name: string
  url: string
  licence: string
  licence_source: string
  is_placeholder: boolean
}

export interface ScrapeTargets {
  max_pages: number
  delay: number
  targets: ScrapeTarget[]
}

export interface ScrapeReport {
  start_url: string
  pages_fetched: number
  reviews_found: number
  pages_blocked: number
  pages_failed: number
  stop_reason: string
  notes: string[]
}

export interface Storefront {
  id: string
  name: string
  url: string
  dialect: string
  licence: string
  licence_source: string
}

export interface Storefronts {
  storefronts: Storefront[]
  max_reviews_per_product: number
}

export interface ProductHit {
  site_id: string
  site_name: string
  product_id: string
  name: string
  review_count: number | null
  brand: string
  category: string
  key: string
  score: number
}

export interface SiteOutcome {
  site_id: string
  site_name: string
  products_seen: number
  matches: number
  error: string | null
}

export interface SearchReport {
  query: string
  hits: ProductHit[]
  sites: SiteOutcome[]
}

export interface ProductScrapeReport extends ScrapeReport {
  query: string
  products: {
    site_id: string
    site_name: string
    product_id: string
    name: string
    reviews: number
    error: string | null
  }[]
}

export interface ScrapeJob {
  job_id: string
  url: string
  display_name: string
  kind: 'url' | 'search' | 'product'
  status: 'queued' | 'running' | 'done' | 'failed'
  message: string
  dataset_id: string | null
  report: ScrapeReport | SearchReport | ProductScrapeReport | null
  error: string | null
  started_at: string
  finished_at: string | null
}

export interface RunStatus {
  run_id: string
  dataset_id: string
  slice_id: string
  sample_size: number | null
  families: string[] | null
  seed: number
  status: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  stage: string
  progress: number
  message: string | null
  error: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  summary: RunSummary | null
  /** While waiting: runs ahead of this one, and the one running now. */
  queue?: { ahead: number; running: string | null } | null
}

export interface Verdict {
  naive: number | null
  trust_weighted: number | null
  manipulation_index: number | null
  manipulation_exposure: number | null
  hard_filtered: number | null
  sample_confidence: string
  note: string | null
  weight_stats: Record<string, number>
  delta_ci: [number, number] | null
  naive_ci: [number, number] | null
  trust_ci: [number, number] | null
  bootstrap_iterations: number
  n: number
  mean_weight: number | null
  low_credibility_share: number | null
}

export interface PlanPayload {
  id: string
  fields: string[]
  active: string[]
  skipped: Record<string, string>
  families: Record<string, { status: FamilyStatus; active: string[]; skipped: string[] }>
  tier: Tier
  /** Features that existed when the plan was made; absent on older runs (37). */
  total?: number
}

export interface TimelinePoint {
  date: string
  review_count: number
  naive: number | null
  trust: number | null
  mean_w: number | null
  low_share: number | null
  in_burst: boolean
}

export interface NetworkNode {
  id: string
  kind: 'reviewer' | 'product'
  label: string
  reviews: number
  degree: number
  mean_weight: number | null
  cluster: number
}

export interface NetworkPayload {
  available: true
  nodes: NetworkNode[]
  edges: { source: string; target: string; weight: number | null; rating: number | null }[]
  clusters: { cluster_id: number; size: number }[]
  truncated: boolean
  shown_reviewers: number
  repeat_reviewers: number
}

export interface TimelinePayload {
  available: true
  resolution: string
  points: TimelinePoint[]
  burst_windows: { start: string; end: string; reviews: number }[]
  change_points: string[]
  note: string | null
}

export interface Unavailable {
  available: false
  reason: string
}

export interface RunReport {
  run: {
    run_id: string
    dataset_id: string
    slice_id: string
    seed: number
    sample_size_requested: number | null
    families_requested: string[] | null
    created_at: string
    finished_at: string
  }
  dataset: {
    display_name: string
    slice_label: string
    source: string
    licence: string
    licence_source: string
    citation: string
    homepage: string
    notes: string[]
    capabilities: Capabilities
  }
  load: {
    rows_read: number
    rows_kept: number
    pool_complete: boolean
    drop_reasons: Record<string, number>
    notes: string[]
    excluded_for_instrument: { reviews: number; products: number }
    pool_rows: number
    sample_size_requested: number | null
    sample_size: number
  }
  plan: PlanPayload
  instrument: {
    id: string
    trained_at: string
    reference: Record<string, string | number>
    plan_metrics: Record<string, number>
  }
  verdict: Verdict
  strip: number[]
  histograms: {
    weight: { bin_start: number; bin_end: number; count: number }[]
    rating: { rating: number; count: number }[]
  }
  domain: {
    rating_gap: number | null
    reference_gap: number | null
    ratio: number | null
    warning: string | null
  }
  template?: TemplateReuse
  drivers: {
    delta: number
    reviews: { review_id: string; product_id: string; contribution: number; w: number; s: number; rating: number }[]
    products: { product_id: string; contribution: number; reviews: number; mean_w: number; naive: number }[]
  }
  timeline: TimelinePayload | Unavailable
  network: NetworkPayload | Unavailable
  features: { imputed: { feature: string; fill_value: number; rows_imputed: number }[]; timings: unknown[] }
  caption: string
}

export interface TemplateReuse {
  reviews_measured: number
  sentences: number
  distinct_sentences: number
  distinct_share: number | null
  fully_reused_share: number | null
  mean_reuse: number | null
  top: { sentence: string; reviews: number }[]
  warning: string | null
}

export interface ReviewItem {
  review_id: string
  product_id: string
  reviewer_ref: string | null
  rating: number | null
  title: string | null
  body: string
  timestamp: string | null
  verified_purchase: boolean | null
  helpful_votes: number | null
  s: number | null
  w: number | null
  p_manipulated: number | null
  contribution: number | null
  /** Share of this review's sentences that also appear in another review. */
  sentence_reuse: number | null
  band: string
}

export interface ReviewPage {
  total: number
  page: number
  page_size: number
  pages: number
  sort: string
  items: ReviewItem[]
}

export interface Explanation {
  review_id: string
  rating: number
  s: number
  weight: number
  p_manipulated: number
  p_tabular: number
  p_text: number
  summary: string
  reasons: string[]
  reason_detail: { feature: string; text: string; direction: string; value: number; shap_value: number }[]
  contributions: { feature: string; value: number; shap_value: number }[]
  backend: string
  disclaimer: string
}

export interface ComparisonRow extends RunSummary {
  run_id: string
  comparable: boolean
  issues: string[]
}

export interface Comparison {
  reference_run: string
  comparable: boolean
  warnings: string[]
  notices: string[]
  headline: string
  runs: ComparisonRow[]
}

export interface Health {
  status: 'ok' | 'degraded'
  version: string
  instrument: { built: boolean; id: string | null; trained_at: string | null; message: string | null }
  runs: Record<string, number>
}

export interface InstrumentCard {
  id: string
  trained_at: string
  reference: Record<string, never> & {
    display_name: string
    dataset_id: string
    licence: string
    citation: string
    sample_size: number
    injected: number
    injection_rate: number
    campaigns: Record<string, number>
  }
  text_corpus: { name: string; licence: string; citation: string; metrics: Record<string, number> }
  sentiment: Record<string, number | string>
  sentiment_verdict: string
  embedding_backend: string
  perplexity_model: string | null
  plan: PlanPayload
  metrics: Record<string, number | string | Record<string, number>>
}

/* --------------------------------------------------------------- client -- */

export const api = {
  health: () => request<Health>('/health'),
  instrument: () => request<InstrumentCard>('/instrument'),
  catalogue: () => request<Catalogue>('/datasets'),
  scrapeTargets: () => request<ScrapeTargets>('/scrape/targets'),
  scrapeStart: (body: {
    url: string
    display_name: string
    licence: string
    licence_source: string
    max_pages?: number
    delay?: number
  }) =>
    post<ScrapeJob>('/scrape', body),
  storefronts: () => request<Storefronts>('/scrape/storefronts'),
  productSearch: (query: string, refresh = false) =>
    post<ScrapeJob>('/scrape/search', { query, refresh }),
  productScrape: (body: {
    selections: { site_id: string; product_id: string }[]
    query?: string
    display_name?: string
    max_reviews?: number
  }) => post<ScrapeJob>('/scrape/product', body),
  scrapeJob: (jobId: string) => request<ScrapeJob>(`/scrape/${jobId}`),
  scrapeHistory: () => request<ScrapeJob[]>('/scrape'),

  cancelRun: (runId: string) => post<RunStatus>(`/runs/${encodeURIComponent(runId)}/cancel`, {}),
  removeDataset: (datasetId: string) =>
    request<void>(`/datasets/${encodeURIComponent(datasetId)}`, { method: 'DELETE' }),
  upload: (form: FormData) =>
    request<DatasetCard>('/datasets/upload', { method: 'POST', body: form }),

  startRun: (body: {
    dataset_id: string
    slice_id: string
    sample_size: number | 'all'
    families?: string[] | null
  }) => post<RunStatus>('/runs', body),
  runs: () => request<RunStatus[]>('/runs'),
  run: (runId: string) => request<RunStatus>(`/runs/${runId}`),
  report: (runId: string) => request<RunReport>(`/runs/${runId}/report`),
  reviews: (
    runId: string,
    options: { page: number; size: number; sort: string; order: 'asc' | 'desc'; maxWeight: number | null },
  ) => {
    const query = new URLSearchParams({
      page: String(options.page),
      size: String(options.size),
      sort: options.sort,
      order: options.order,
    })
    if (options.maxWeight !== null) query.set('max_weight', String(options.maxWeight))
    return request<ReviewPage>(`/runs/${runId}/reviews?${query}`)
  },
  explanation: (runId: string, reviewId: string) =>
    request<Explanation>(`/runs/${runId}/reviews/${encodeURIComponent(reviewId)}/explanation`),
  compare: (runIds: string[]) => post<Comparison>('/compare', { run_ids: runIds }),

  exportUrl: (runId: string, format: 'csv' | 'pdf') => `${BASE}/runs/${runId}/export.${format}`,
}

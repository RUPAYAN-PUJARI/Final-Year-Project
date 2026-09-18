/**
 * Typed client for the TrustLens API.
 *
 * Types mirror `src/api/schemas.py`. In development requests go through Vite's
 * proxy to `/api/v1`; set `VITE_API_BASE` to point at a deployed API instead.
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
    response = await fetch(`${BASE}${path}`, {
      headers: { Accept: 'application/json' },
      ...init,
    })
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
  return (await response.json()) as T
}

/* ---------------------------------------------------------------- types -- */

export interface Health {
  status: 'ok' | 'degraded'
  version: string
  corpus_loaded: boolean
  reviews: number
  products: number
  configuration: string | null
  message: string | null
}

export interface CorpusOverview {
  reviews: number
  products: number
  reviewers: number
  mean_weight: number | null
  low_credibility_share: number | null
  mean_naive: number | null
  date_range: { start: string | null; end: string | null }
  loaded_at: string | null
  configuration: string
}

export interface ProductListItem {
  product_id: string
  category: string | null
  review_count: number
  reviewer_count: number
  mean_rating: number | null
  naive: number | null
  trust_weighted: number | null
  manipulation_index: number | null
  manipulation_exposure: number | null
  low_credibility_share: number | null
  first_review: string | null
  last_review: string | null
}

export interface Page<T> {
  total: number
  page: number
  page_size: number
  pages: number
  items: T[]
}

export interface SentimentBlock {
  naive: number | null
  trust_weighted: number | null
  manipulation_index: number | null
  manipulation_exposure: number | null
  hard_filtered: number | null
  ci_95: number[]
  confidence: 'high' | 'medium' | 'low' | 'none'
  note: string | null
}

export interface FlaggedCluster {
  cluster_id: number
  size: number
  mean_weight: number | null
  reason: string
  sample: string | null
  review_ids: string[]
}

export interface TemporalAnomaly {
  window_start: string | null
  z_score: number | null
  review_count: number
  mean_rating: number | null
}

export interface ProductReport {
  product_id: string
  category: string | null
  review_count: number
  reviewer_count: number
  mean_rating: number | null
  rating_histogram: { rating: number; count: number }[]
  sentiment: SentimentBlock
  weights: number[]
  weight_histogram: { bin_start: number; bin_end: number; count: number }[]
  weight_stats: Record<string, number | null>
  flagged_clusters: FlaggedCluster[]
  temporal_anomalies: TemporalAnomaly[]
  bootstrap: {
    delta_ci: number[]
    naive_ci: number[]
    trust_ci: number[]
    delta_std: number
    iterations: number
  } | null
  date_range: { start: string | null; end: string | null }
  computed_at: string
}

export type Band = 'credible' | 'uncertain' | 'doubtful' | 'low'

export interface ReviewItem {
  review_id: string
  reviewer_ref: string
  rating: number | null
  title: string | null
  body: string
  timestamp: string | null
  verified_purchase: boolean | null
  helpful_votes: number
  s: number | null
  w: number | null
  p_manipulated: number | null
  band: Band
}

export interface Explanation {
  review_id: string
  product_id: string | null
  rating: number | null
  sentiment: number | null
  weight: number
  p_manipulated: number
  p_tabular: number
  p_text: number
  summary: string
  reasons: string[]
  reason_detail: {
    feature: string
    value: number
    shap_value: number
    text: string
    direction: string
  }[]
  contributions: { feature: string; value: number; shap_value: number }[]
  backend: string
  disclaimer: string
}

export interface NetworkNode {
  id: string
  kind: 'product' | 'reviewer'
  label: string
  focus: boolean
  reviews: number
  degree: number
  mean_weight: number | null
  cluster: number
}

export interface NetworkEdge {
  source: string
  target: string
  weight: number | null
  rating: number | null
}

export interface Network {
  product_id: string
  nodes: NetworkNode[]
  edges: NetworkEdge[]
  truncated: boolean
  clusters: { cluster_id: number; size: number }[]
}

export interface TimelinePoint {
  date: string | null
  review_count: number
  mean_rating: number | null
  mean_sentiment: number | null
  mean_weight: number | null
  arrival_zscore: number | null
  in_burst: boolean
}

export interface Timeline {
  product_id: string
  points: TimelinePoint[]
  burst_windows: { start: string | null; z_score: number | null; review_count: number }[]
  change_points: (string | null)[]
}

export interface IngestJob {
  job_id: string
  status: 'pending' | 'running' | 'completed' | 'failed'
  filename: string | null
  rows_in: number
  rows_accepted: number
  message: string | null
}

/* -------------------------------------------------------------- methods -- */

const qs = (params: Record<string, string | number | boolean | null | undefined>) => {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== null && value !== undefined && value !== '') search.set(key, String(value))
  }
  const out = search.toString()
  return out ? `?${out}` : ''
}

export const api = {
  health: () => request<Health>('/health'),

  overview: () => request<CorpusOverview>('/overview'),

  categories: () => request<string[]>('/categories'),

  products: (params: {
    page?: number
    page_size?: number
    search?: string
    category?: string | null
    sort?: string
    descending?: boolean
  } = {}) => request<Page<ProductListItem>>(`/products${qs(params)}`),

  report: (productId: string, refresh = false) =>
    request<ProductReport>(`/products/${encodeURIComponent(productId)}/report${qs({ refresh })}`),

  reviews: (
    productId: string,
    params: {
      page?: number
      page_size?: number
      sort?: string
      descending?: boolean
      max_weight?: number | null
    } = {},
  ) =>
    request<Page<ReviewItem>>(
      `/products/${encodeURIComponent(productId)}/reviews${qs(params)}`,
    ),

  network: (productId: string, maxNodes?: number) =>
    request<Network>(
      `/products/${encodeURIComponent(productId)}/network${qs({ max_nodes: maxNodes })}`,
    ),

  timeline: (productId: string) =>
    request<Timeline>(`/products/${encodeURIComponent(productId)}/timeline`),

  explanation: (reviewId: string) =>
    request<Explanation>(`/reviews/${encodeURIComponent(reviewId)}/explanation`),

  upload: async (file: File): Promise<IngestJob> => {
    const form = new FormData()
    form.append('file', file)
    return request<IngestJob>('/ingest', { method: 'POST', body: form })
  },

  ingestStatus: (jobId: string) => request<IngestJob>(`/ingest/${encodeURIComponent(jobId)}`),
}

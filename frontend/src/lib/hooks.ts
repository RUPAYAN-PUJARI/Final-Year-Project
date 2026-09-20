import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError } from './api'

export interface AsyncState<T> {
  data: T | null
  loading: boolean
  error: ApiError | Error | null
  reload: () => void
}

/**
 * Run an async function when its dependencies change.
 *
 * Keeps the previous value visible while refetching, so switching products
 * does not blank the page and then repaint it — the numbers update in place.
 * Stale responses are discarded rather than allowed to overwrite newer ones.
 */
export function useAsync<T>(fn: () => Promise<T>, deps: unknown[], enabled = true): AsyncState<T> {
  const [data, setData] = useState<T | null>(null)
  const [loading, setLoading] = useState(enabled)
  const [error, setError] = useState<ApiError | Error | null>(null)
  const [nonce, setNonce] = useState(0)
  const generation = useRef(0)

  useEffect(() => {
    if (!enabled) {
      setLoading(false)
      return
    }
    const current = ++generation.current
    setLoading(true)
    setError(null)

    fn()
      .then((result) => {
        if (generation.current === current) {
          setData(result)
          setLoading(false)
        }
      })
      .catch((err: Error) => {
        if (generation.current === current) {
          setError(err)
          setLoading(false)
        }
      })

    return () => {
      generation.current++
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, enabled, nonce])

  const reload = useCallback(() => setNonce((n) => n + 1), [])
  return { data, loading, error, reload }
}

export type Theme = 'light' | 'dark'

/** Theme preference, persisted, defaulting to the operating system's. */
export function useTheme(): [Theme, (next: Theme) => void] {
  const [theme, setTheme] = useState<Theme>(() => {
    try {
      const stored = localStorage.getItem('trustlens-theme')
      if (stored === 'light' || stored === 'dark') return stored
    } catch {
      /* private browsing, or site data blocked */
    }
    return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
  })

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try {
      localStorage.setItem('trustlens-theme', theme)
    } catch {
      /* nothing to do; the theme still applies for this session */
    }
  }, [theme])

  return [theme, setTheme]
}

/** Element width, tracked with a ResizeObserver — for responsive SVG charts. */
export function useMeasure<T extends HTMLElement>(): [React.RefObject<T>, { width: number; height: number }] {
  const ref = useRef<T>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })

  useEffect(() => {
    const element = ref.current
    if (!element) return
    const observer = new ResizeObserver((entries) => {
      const box = entries[0]?.contentRect
      if (box) setSize({ width: box.width, height: box.height })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  return [ref as React.RefObject<T>, size]
}

/** True when the visitor has asked for reduced motion. */
/**
 * The active theme, for views that paint to a canvas.
 *
 * CSS handles the theme for everything drawn as DOM, but a canvas has to be
 * repainted by hand. Anything reading `--color-*` inside an effect needs this
 * in its dependencies, or it keeps the previous theme's colours until some
 * unrelated change happens to trigger a redraw.
 */
export function useThemeTick(): string {
  const [theme, setTheme] = useState(
    () => document.documentElement.dataset.theme ?? 'system',
  )
  useEffect(() => {
    const read = () => setTheme(document.documentElement.dataset.theme ?? 'system')
    const observer = new MutationObserver(read)
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    // With no explicit choice the operating system decides, and can change.
    const query = window.matchMedia('(prefers-color-scheme: dark)')
    const onQuery = () => setTheme(document.documentElement.dataset.theme ?? `system-${query.matches}`)
    query.addEventListener('change', onQuery)
    read()
    return () => {
      observer.disconnect()
      query.removeEventListener('change', onQuery)
    }
  }, [])
  return theme
}

export function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(
    () => window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false,
  )
  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)')
    const handler = () => setReduced(query.matches)
    query.addEventListener('change', handler)
    return () => query.removeEventListener('change', handler)
  }, [])
  return reduced
}

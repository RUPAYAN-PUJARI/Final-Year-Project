import { Component } from 'react'
import type { ErrorInfo, ReactNode } from 'react'

/**
 * Keeps one broken view from taking the whole page down.
 *
 * React unmounts the entire tree when a render throws, and with nothing to
 * catch it the result is a blank page — which on the dark theme is simply a
 * black screen with no indication that anything happened, let alone what. A
 * boundary turns that into a message naming the failure, so the rest of the
 * interface keeps working and the fault can be reported rather than guessed at.
 */
interface Props {
  children: ReactNode
  /** Named in the message, so the report says which view failed. */
  label?: string
  onReset?: () => void
}

interface State {
  error: Error | null
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo): void {
    // Keep it in the console too: the boundary hides the stack the browser
    // would otherwise have shown.
    console.error(`[${this.props.label ?? 'view'}] render failed`, error, info.componentStack)
  }

  render() {
    const { error } = this.state
    if (!error) return this.props.children
    return (
      <div className="border border-alert/40 bg-alert/5 rounded-panel p-4">
        <h3 className="text-sm text-alert">
          {this.props.label ? `${this.props.label} could not be displayed` : 'This view could not be displayed'}
        </h3>
        <p className="text-xs text-ink-soft mt-1.5 leading-relaxed">
          The rest of the dashboard is unaffected. The analysis itself is stored and intact — this
          is a fault in rendering it.
        </p>
        <pre className="text-[11px] text-muted mt-2.5 whitespace-pre-wrap break-words num">
          {error.message || String(error)}
        </pre>
        <button
          onClick={() => {
            this.setState({ error: null })
            this.props.onReset?.()
          }}
          className="mt-3 text-xs border border-rule px-2 py-1 rounded-[2px] hover:bg-raised transition-colors"
        >
          Try again
        </button>
      </div>
    )
  }
}

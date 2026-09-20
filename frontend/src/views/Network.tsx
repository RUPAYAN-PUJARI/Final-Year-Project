import { useEffect, useMemo, useRef, useState } from 'react'
import {
  forceCenter,
  forceCollide,
  forceLink,
  forceManyBody,
  forceSimulation,
  forceX,
  forceY,
  type Simulation,
  type SimulationLinkDatum,
  type SimulationNodeDatum,
} from 'd3-force'
import { drag as d3drag } from 'd3-drag'
import { select } from 'd3-selection'
import type { NetworkNode, NetworkPayload, Unavailable } from '../lib/api'
import { useMeasure, usePrefersReducedMotion, useThemeTick } from '../lib/hooks'
import { EmptyState, Panel } from '../components/primitives'
import { count, fixed } from '../lib/format'

interface SimNode extends SimulationNodeDatum, NetworkNode {}
interface SimLink extends SimulationLinkDatum<SimNode> {
  weight: number | null
}

/**
 * Network — the reviewer ↔ product graph for this run (SPEC_v3 §6.3, item 4).
 *
 * Coordinated manipulation is a *shape*: several accounts converging on the
 * same few products. That shape is legible here in a way it is not in any
 * table, which is why this view exists.
 *
 * A corpus with no reviewer id cannot produce it, and says so instead of
 * rendering an empty box. That absence is a finding about the corpus, not a
 * gap in the interface.
 *
 * Drawn to canvas rather than SVG nodes: at a few hundred nodes SVG is
 * survivable, at a couple of thousand it is not, and the graph should degrade
 * by getting denser rather than by dropping frames.
 */
export function Network({ network }: { network: NetworkPayload | Unavailable }) {
  if (!network.available) {
    return (
      <Panel title="Reviewer ↔ product graph">
        <EmptyState title="No graph for this corpus" body={network.reason} />
      </Panel>
    )
  }
  if (network.nodes.length === 0) {
    return (
      <Panel title="Reviewer ↔ product graph">
        <EmptyState
          title="Nothing to draw"
          body="No account in this sample reviewed more than one product, so there are no connections. That is a property of the sample, not a missing feature."
        />
      </Panel>
    )
  }

  return (
    <div className="space-y-3.5">
      <Panel
        title="Reviewer ↔ product graph"
        hint="Circles are accounts, squares are products. Accounts that co-review the same products are ringed and pull together."
        bodyClassName="!p-0"
      >
        <ForceGraph data={network} />
      </Panel>

      {network.clusters.length > 0 && (
        <Panel
          title="Detected account groups"
          hint="Accounts connected by reviewing several of the same products, using the same rule the relational features use."
        >
          <div className="flex flex-wrap gap-2">
            {network.clusters.map((cluster) => (
              <div key={cluster.cluster_id} className="border border-signal/40 bg-signal/5 px-2.5 py-1.5 rounded-[2px]">
                <div className="num text-sm text-signal">{count(cluster.size)}</div>
                <div className="text-[10px] text-muted">accounts · group {cluster.cluster_id}</div>
              </div>
            ))}
          </div>
          <p className="text-xs text-muted mt-3 leading-relaxed">
            Shared product history is evidence of coordination, not proof of it. Family members,
            colleagues and enthusiasts of a niche category also overlap.
          </p>
        </Panel>
      )}
    </div>
  )
}

function ForceGraph({ data }: { data: NetworkPayload }) {
  const [wrapRef, { width }] = useMeasure<HTMLDivElement>()
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [hovered, setHovered] = useState<SimNode | null>(null)
  const reducedMotion = usePrefersReducedMotion()
  const theme = useThemeTick()
  const height = 460

  const { nodes, links } = useMemo(() => {
    const nodeMap = new Map<string, SimNode>()
    const simNodes: SimNode[] = data.nodes.map((n) => {
      const node: SimNode = { ...n }
      nodeMap.set(n.id, node)
      return node
    })
    const simLinks: SimLink[] = data.edges
      .filter((e) => nodeMap.has(e.source) && nodeMap.has(e.target))
      .map((e) => ({ source: nodeMap.get(e.source)!, target: nodeMap.get(e.target)!, weight: e.weight }))
    return { nodes: simNodes, links: simLinks }
  }, [data])

  const hoveredRef = useRef<SimNode | null>(null)
  hoveredRef.current = hovered

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || width === 0) return

    const dpr = window.devicePixelRatio || 1
    canvas.width = Math.floor(width * dpr)
    canvas.height = Math.floor(height * dpr)
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const styles = getComputedStyle(document.documentElement)
    const ink = styles.getPropertyValue('--color-ink').trim() || '#14171c'
    const muted = styles.getPropertyValue('--color-muted').trim() || '#6b7482'
    const rule = styles.getPropertyValue('--color-rule').trim() || '#dde2e8'
    const signal = styles.getPropertyValue('--color-signal').trim() || '#c8322a'
    const surface = styles.getPropertyValue('--color-surface').trim() || '#ffffff'

    const radius = (node: SimNode) =>
      node.kind === 'product'
        ? Math.min(6 + Math.sqrt(node.degree) * 1.1, 16)
        : Math.min(3 + Math.sqrt(node.reviews) * 0.9, 10)

    const simulation: Simulation<SimNode, SimLink> = forceSimulation(nodes)
      .force('link', forceLink<SimNode, SimLink>(links).id((d) => d.id).distance(38).strength(0.35))
      .force('charge', forceManyBody().strength(-95).distanceMax(340))
      .force('center', forceCenter(width / 2, height / 2))
      .force('collide', forceCollide<SimNode>().radius((d) => radius(d) + 2.5))
      // Products drift toward the middle band and accounts to the outside,
      // which keeps the bipartite structure readable instead of tangled.
      .force('x', forceX<SimNode>(width / 2).strength((d) => (d.kind === 'product' ? 0.06 : 0.015)))
      .force('y', forceY<SimNode>(height / 2).strength((d) => (d.kind === 'product' ? 0.06 : 0.015)))
      .alphaDecay(reducedMotion ? 0.15 : 0.028)

    const draw = () => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, width, height)
      const active = hoveredRef.current

      ctx.lineWidth = 1
      for (const link of links) {
        const source = link.source as SimNode
        const target = link.target as SimNode
        if (source.x == null || target.x == null) continue
        const touchesActive = active && (source.id === active.id || target.id === active.id)
        const lowWeight = (link.weight ?? 1) < 0.5
        ctx.strokeStyle = touchesActive ? ink : lowWeight ? `${signal}44` : `${rule}`
        ctx.globalAlpha = active ? (touchesActive ? 0.9 : 0.16) : 0.55
        ctx.beginPath()
        ctx.moveTo(source.x!, source.y!)
        ctx.lineTo(target.x!, target.y!)
        ctx.stroke()
      }
      ctx.globalAlpha = 1

      for (const node of nodes) {
        if (node.x == null || node.y == null) continue
        const r = radius(node)
        const dimmed = active && active.id !== node.id
        const w = node.mean_weight ?? 1
        const fill = node.kind === 'product' ? ink : w < 0.5 ? signal : w < 0.75 ? muted : ink
        ctx.globalAlpha = dimmed ? 0.3 : 1

        if (node.kind === 'product') {
          ctx.fillStyle = fill
          ctx.fillRect(node.x - r, node.y - r, r * 2, r * 2)
        } else {
          ctx.fillStyle = fill
          ctx.beginPath()
          ctx.arc(node.x, node.y, r, 0, Math.PI * 2)
          ctx.fill()
          if (node.cluster >= 0) {
            ctx.strokeStyle = signal
            ctx.lineWidth = 1.5
            ctx.beginPath()
            ctx.arc(node.x, node.y, r + 3, 0, Math.PI * 2)
            ctx.stroke()
          }
        }
        ctx.globalAlpha = 1
      }

      if (active && active.x != null && active.y != null) {
        const label = `${active.label} · ${active.reviews} rev · w ${fixed(active.mean_weight, 2)}`
        ctx.font = '11px "IBM Plex Mono", monospace'
        const boxWidth = ctx.measureText(label).width + 12
        const bx = Math.min(Math.max(active.x - boxWidth / 2, 4), width - boxWidth - 4)
        const by = Math.max(active.y - radius(active) - 26, 4)
        ctx.fillStyle = surface
        ctx.strokeStyle = rule
        ctx.lineWidth = 1
        ctx.fillRect(bx, by, boxWidth, 20)
        ctx.strokeRect(bx, by, boxWidth, 20)
        ctx.fillStyle = ink
        ctx.fillText(label, bx + 6, by + 14)
      }
    }

    simulation.on('tick', draw)

    const findNode = (px: number, py: number): SimNode | null => {
      let best: SimNode | null = null
      let bestDistance = Infinity
      for (const node of nodes) {
        if (node.x == null || node.y == null) continue
        const distance = Math.hypot(node.x - px, node.y - py)
        if (distance < bestDistance) {
          bestDistance = distance
          best = node
        }
      }
      return best && bestDistance <= radius(best) + 6 ? best : null
    }

    const onMove = (event: MouseEvent) => {
      const rect = canvas.getBoundingClientRect()
      const next = findNode(event.clientX - rect.left, event.clientY - rect.top)
      if (next?.id !== hoveredRef.current?.id) {
        setHovered(next)
        hoveredRef.current = next
        draw()
      }
      canvas.style.cursor = next ? 'pointer' : 'default'
    }
    const onLeave = () => {
      setHovered(null)
      hoveredRef.current = null
      draw()
    }
    canvas.addEventListener('mousemove', onMove)
    canvas.addEventListener('mouseleave', onLeave)

    select(canvas).call(
      d3drag<HTMLCanvasElement, unknown>()
        .subject((event) => findNode(event.x, event.y) ?? undefined)
        .on('start', (event) => {
          if (!event.active) simulation.alphaTarget(0.25).restart()
          const subject = event.subject as SimNode
          subject.fx = subject.x
          subject.fy = subject.y
        })
        .on('drag', (event) => {
          const subject = event.subject as SimNode
          subject.fx = event.x
          subject.fy = event.y
        })
        .on('end', (event) => {
          if (!event.active) simulation.alphaTarget(0)
          const subject = event.subject as SimNode
          subject.fx = null
          subject.fy = null
        }),
    )

    return () => {
      simulation.stop()
      canvas.removeEventListener('mousemove', onMove)
      canvas.removeEventListener('mouseleave', onLeave)
    }
  }, [nodes, links, width, reducedMotion, theme])

  const clustered = nodes.filter((n) => n.cluster >= 0).length

  return (
    <div>
      <div ref={wrapRef} className="relative border-b border-rule">
        <canvas
          ref={canvasRef}
          style={{ width: '100%', height }}
          role="img"
          aria-label={`Force-directed graph of ${nodes.length} nodes and ${links.length} edges from this run.`}
        />
        {data.truncated && (
          <p className="absolute top-2 right-3 text-[10px] text-muted bg-surface/85 px-2 py-1 rounded-[2px] border border-rule">
            Showing {count(data.shown_reviewers)} of {count(data.repeat_reviewers)} repeat accounts
          </p>
        )}
      </div>

      <div className="px-4 py-2.5 flex flex-wrap items-center gap-x-5 gap-y-1.5 text-[11px] text-muted">
        <LegendItem shape="square" color="var(--color-ink)" label="product" />
        <LegendItem shape="circle" color="var(--color-ink)" label="credible account" />
        <LegendItem shape="circle" color="var(--color-signal)" label="low-credibility account" />
        <LegendItem shape="ring" color="var(--color-signal)" label="in a co-review group" />
        <span className="num ml-auto">
          {count(nodes.length)} nodes · {count(links.length)} edges · {count(clustered)} grouped
        </span>
      </div>
    </div>
  )
}

function LegendItem({ shape, color, label }: { shape: 'square' | 'circle' | 'ring'; color: string; label: string }) {
  const style: React.CSSProperties =
    shape === 'square'
      ? { background: color }
      : shape === 'circle'
        ? { background: color, borderRadius: '50%' }
        : { border: `1.5px solid ${color}`, borderRadius: '50%' }
  return (
    <span className="inline-flex items-center gap-1.5">
      <span aria-hidden className="inline-block w-2.5 h-2.5" style={style} />
      {label}
    </span>
  )
}

import { useEffect, useRef, useState } from 'react'
import type { Layout } from 'plotly.js'
import { mountPlot } from './plotRuntime'

const BASE_LAYOUT: Partial<Layout> = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: '#0d1523',
  font: { color: '#8b9bb4', size: 11.5, family: "'Segoe UI', system-ui, sans-serif" },
  margin: { l: 58, r: 18, t: 14, b: 40 },
  showlegend: true,
  legend: {
    orientation: 'h',
    x: 0,
    y: 1.14,
    bgcolor: 'rgba(0,0,0,0)',
    font: { size: 11 },
  },
  hovermode: 'x unified',
  hoverlabel: { bgcolor: '#121c2c', bordercolor: '#1e2a3d', font: { color: '#dce6f2' } },
  xaxis: {
    title: { text: 't (s)', font: { size: 11 } },
    gridcolor: '#1c2941',
    zerolinecolor: '#26374f',
    tickfont: { color: '#8b9bb4' },
    showline: false,
  },
  yaxis: {
    gridcolor: '#1c2941',
    zerolinecolor: '#26374f',
    tickfont: { color: '#8b9bb4' },
  },
  modebar: {
    bgcolor: 'rgba(0,0,0,0)',
    color: '#5a6f8c',
    activecolor: '#49b6d9',
  },
}

const CONFIG = {
  displaylogo: false,
  responsive: true,
  scrollZoom: true,
  modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d'],
}

export interface PlotTrace {
  x?: number[]
  y: (number | null)[]
  type?: string
  mode?: string
  name?: string
  line?: { color?: string; width?: number; dash?: 'solid' | 'dot' | 'dash' | 'longdash' | 'dashdot' | 'longdashdot' }
  marker?: { color?: string; size?: number }
  hovertemplate?: string
}

interface Props {
  data: PlotTrace[]
  layout: Partial<Layout>
  height: number
}

export default function SeriesPlot({ data, layout, height }: Props) {
  const elRef = useRef<HTMLDivElement>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const el = elRef.current
    if (!el) return
    const merged: Partial<Layout> = {
      ...BASE_LAYOUT,
      ...layout,
      height,
      xaxis: { ...BASE_LAYOUT.xaxis, ...layout.xaxis },
      yaxis: { ...BASE_LAYOUT.yaxis, ...layout.yaxis },
    }
    return mountPlot(el, data, merged, CONFIG, setError)
  }, [data, layout, height])

  return <>{error && <p role="alert">{error}</p>}<div className="plot" ref={elRef} /></>
}

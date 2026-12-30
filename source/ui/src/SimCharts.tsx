import { memo, useMemo, useState } from 'react'
import type { Layout } from 'plotly.js'
import SeriesPlot from './SeriesPlot'
import type { PlotTrace } from './SeriesPlot'
import { PLOT_COLORS } from './shared'
import type { SimResult } from './types'

const DEG = 180 / Math.PI

type TabKey = 'pos' | 'att' | 'vel' | 'energy'

const TABS: { key: TabKey; label: string }[] = [
  { key: 'pos', label: 'Konum' },
  { key: 'att', label: 'Attitude' },
  { key: 'vel', label: 'Hız' },
  { key: 'energy', label: 'Enerji' },
]

function trace(name: string, y: number[], colorIdx: number): PlotTrace {
  return {
    y,
    type: 'scatter',
    mode: 'lines',
    name,
    line: { color: PLOT_COLORS[colorIdx % PLOT_COLORS.length], width: 2 },
    hovertemplate: '%{y:.4g}<extra></extra>',
  }
}

function col(rows: number[][], i: number): number[] {
  return rows.map((r) => r[i])
}

function axisUnit(title: string): Partial<Layout>['yaxis'] {
  return { title: { text: title, font: { size: 11 } } }
}

function SimChartsBase({ result }: { result: SimResult }) {
  const [tab, setTab] = useState<TabKey>('pos')
  const { t, eta, nu, energy } = result

  const { data, yaxis } = useMemo(() => {
    let d: PlotTrace[]
    let ya: Partial<Layout>['yaxis']
    switch (tab) {
      case 'pos':
        d = [
          { ...trace('x ileri (m)', col(eta, 0), 0), x: t },
          { ...trace('y sancak (m)', col(eta, 1), 1), x: t },
          { ...trace('z aşağı (m)', col(eta, 2), 2), x: t },
        ]
        ya = axisUnit('m')
        break
      case 'att':
        d = [
          { ...trace('yalınama φ (°)', col(eta, 3).map((v) => v * DEG), 3), x: t },
          { ...trace('yunuslama θ (°)', col(eta, 4).map((v) => v * DEG), 4), x: t },
          { ...trace('sapma ψ (°)', col(eta, 5).map((v) => v * DEG), 5), x: t },
        ]
        ya = axisUnit('°')
        break
      case 'vel':
        d = [
          { ...trace('u (m/s)', col(nu, 0), 0), x: t },
          { ...trace('v (m/s)', col(nu, 1), 1), x: t },
          { ...trace('w (m/s)', col(nu, 2), 2), x: t },
        ]
        ya = axisUnit('m/s')
        break
      case 'energy':
        d = [{ ...trace('mekanik enerji (J)', energy, 4), x: t }]
        ya = axisUnit('J')
        break
    }
    return { data: d, yaxis: ya }
  }, [tab, t, eta, nu, energy])

  const layout = useMemo<Partial<Layout>>(() => ({ yaxis: yaxis }), [yaxis])

  return (
    <div className="charts">
      <div className="tabs">
        {TABS.map((tb) => (
          <button
            key={tb.key}
            className={`tab${tab === tb.key ? ' on' : ''}`}
            onClick={() => setTab(tb.key)}
          >
            {tb.label}
          </button>
        ))}
      </div>
      <div className="plot-wrap">
        <SeriesPlot data={data} layout={layout} height={236} />
      </div>
    </div>
  )
}

const SimCharts = memo(SimChartsBase)
export default SimCharts

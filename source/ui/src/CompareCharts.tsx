import { memo, useEffect, useMemo, useRef, useState } from 'react'
import type { Layout } from 'plotly.js'
import SeriesPlot from './SeriesPlot'
import type { PlotTrace } from './SeriesPlot'
import type { CompareChannel, CompareResult, UpdateResult } from './types'

const DEG = 180 / Math.PI

const CHANNELS: { key: CompareChannel; label: string; unit: string }[] = [
  { key: 'x_m', label: 'İleri x', unit: 'm' },
  { key: 'z_m', label: 'Derinlik z', unit: 'm' },
  { key: 'theta_rad', label: 'Yunuslama θ', unit: '°' },
  { key: 'u_mps', label: 'Hız u', unit: 'm/s' },
]

function CompareChartsBase({
  result, update,
}: { result: CompareResult | null; update: UpdateResult | null }) {
  const [tab, setTab] = useState<CompareChannel>('x_m')
  const wrapRef = useRef<HTMLDivElement>(null)
  const [plotH, setPlotH] = useState(480)

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const sync = () => setPlotH(Math.max(240, el.clientHeight - 8))
    sync()
    const ro = new ResizeObserver(sync)
    ro.observe(el)
    return () => ro.disconnect()
  }, [result, update])

  const avail = useMemo(
    () => CHANNELS.filter((c) => result?.channels.includes(c.key) ?? false),
    [result],
  )
  const active = avail.find((c) => c.key === tab) ?? avail[0]

  const { data, yaxis } = useMemo(() => {
    if (!result || !active) return { data: [] as PlotTrace[], yaxis: undefined }
    const scale = active.key === 'theta_rad' ? DEG : 1
    const expY = result.exp[active.key] ?? []
    const d: PlotTrace[] = [
      {
        x: result.exp.t,
        y: expY.map((v) => v * scale),
        type: 'scatter',
        mode: 'markers',
        name: 'Deney',
        marker: { color: '#ff7a59', size: 5 },
        hovertemplate: '%{y:.4g}<extra></extra>',
      },
    ]
    if (update) {
      d.push(
        {
          x: update.sim_before.t,
          y: (update.sim_before[active.key] ?? []).map((v) => v * scale),
          type: 'scatter',
          mode: 'lines',
          name: 'Sim (önce)',
          line: { color: '#8b9bb4', width: 2, dash: 'dash' },
          hovertemplate: '%{y:.4g}<extra></extra>',
        },
        {
          x: update.sim_after.t,
          y: (update.sim_after[active.key] ?? []).map((v) => v * scale),
          type: 'scatter',
          mode: 'lines',
          name: 'Sim (sonra)',
          line: { color: '#3fb950', width: 2 },
          hovertemplate: '%{y:.4g}<extra></extra>',
        },
      )
    } else {
      d.push({
        x: result.sim.t,
        y: (result.sim[active.key] ?? []).map((v) => v * scale),
        type: 'scatter',
        mode: 'lines',
        name: 'Simülasyon',
        line: { color: '#49b6d9', width: 2 },
        hovertemplate: '%{y:.4g}<extra></extra>',
      })
    }
    const ya: Partial<Layout>['yaxis'] = {
      title: { text: active.unit, font: { size: 11 } },
    }
    return { data: d, yaxis: ya }
  }, [result, active, update])

  const layout = useMemo<Partial<Layout>>(() => ({ yaxis: yaxis }), [yaxis])

  if (!result || !active) {
    return (
      <div className="charts-empty">
        Deney CSV yükleyip “Karşılaştır”a basın — simülasyonla üst üste çizilecek
      </div>
    )
  }

  return (
    <div className="charts">
      <div className="tabs">
        {avail.map((c) => (
          <button
            key={c.key}
            className={`tab${c.key === active.key ? ' on' : ''}`}
            onClick={() => setTab(c.key)}
          >
            {c.label}
          </button>
        ))}
      </div>
      <div className="plot-wrap" ref={wrapRef}>
        <SeriesPlot data={data} layout={layout} height={plotH} />
      </div>
    </div>
  )
}

const CompareCharts = memo(CompareChartsBase)
export default CompareCharts

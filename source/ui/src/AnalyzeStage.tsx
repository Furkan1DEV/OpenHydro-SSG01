import { memo, useEffect, useMemo, useRef, useState } from 'react'
import type { Layout } from 'plotly.js'
import SeriesPlot from './SeriesPlot'
import type { PlotTrace } from './SeriesPlot'
import {
  GOOD_DIRECTION_LABEL, METRIC_INFO, PLOT_COLORS, cellFmt, displayUnit,
  sweepParamDef,
} from './shared'
import type { MetricInfo } from './shared'
import type { SweepColumn, SweepResult } from './types'
import { TermHelp } from './TermHelp'

interface Props {
  result: SweepResult | null
  input:object|null
}

interface ResolvedColumn {
  key: string
  label: string
  unit: string
  metric: MetricInfo | null
}

/** Backend kolonunu metricInfo sözlüğüyle eşle; bilinmeyen kolonda
 *  backend'in kendi label/unit'i kullanılır (ileriye dönük uyumlu). */
function resolveColumn(
  col: SweepColumn,
  columnMeta?: SweepResult['column_meta'],
): ResolvedColumn {
  const m = METRIC_INFO[col.key] ?? null
  const bm = columnMeta?.[col.key]
  return {
    key: col.key,
    label: m?.label ?? bm?.label ?? col.label,
    unit: m?.unit ?? bm?.unit ?? col.unit,
    metric: m,
  }
}

function withUnit(label: string, unit: string): string {
  return unit ? `${label} (${unit})` : label
}

function AnalyzeStageBase({ result,input }: Props) {
  const [metric, setMetric] = useState('')
  const wrapRef = useRef<HTMLDivElement>(null)
  const [plotH, setPlotH] = useState(420)

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const update = () => setPlotH(Math.max(240, el.clientHeight - 8))
    update()
    const ro = new ResizeObserver(update)
    ro.observe(el)
    return () => ro.disconnect()
  }, [result])

  const resolved = useMemo(
    () => (result?.columns ?? []).map((c) => resolveColumn(c, result?.column_meta)),
    [result],
  )

  const active = resolved.some((c) => c.key === metric)
    ? metric
    : resolved[0]?.key ?? ''
  const col = resolved.find((c) => c.key === active)
  const paramDef = result ? sweepParamDef(result.param) : null
  const paramUnit = paramDef?.unit ?? ''

  const trace = useMemo<PlotTrace[]>(() => {
    if (!result || !col) return []
    return [{
      x: result.rows.map((r) => r.value),
      y: result.rows.map((r) => r[col.key]),
      type: 'scatter',
      mode: 'lines+markers',
      name: withUnit(col.label, col.unit),
      line: { color: PLOT_COLORS[0], width: 2 },
      marker: { color: PLOT_COLORS[2], size: 7 },
      hovertemplate: paramUnit
        ? `%{x:.4g} ${paramUnit} → %{y:.4g} ${col.unit}<extra></extra>`
        : `%{x:.4g} → %{y:.4g} ${col.unit}<extra></extra>`,
    }]
  }, [result, col, paramUnit])

  const layout = useMemo<Partial<Layout>>(() => ({
    xaxis: {
      title: {
        text: paramDef ? withUnit(paramDef.label, paramDef.unit ?? '') : '',
        font: { size: 11 },
      },
    },
    yaxis: {
      title: {
        text: col ? withUnit(col.label, col.unit) : '',
        font: { size: 11 },
      },
    },
    showlegend: false,
    hovermode: 'closest',
  }), [paramDef, col])

  if (!result) {
    return (
      <div className="charts-empty">
        Sonuç yok — sol panelden parametre taramasını başlat
      </div>
    )
  }

  return (
    <div className="analyze">
      <div className="charts">
        {input && <button type="button" onClick={()=>{
          const blob=new Blob([JSON.stringify({format:'openhydro-sweep/1',endpoint:'/api/sweep',input,result},null,2)],{type:'application/json'})
          const url=URL.createObjectURL(blob); const a=document.createElement('a'); a.href=url;a.download='openhydro-tarama.json';a.click();window.setTimeout(()=>URL.revokeObjectURL(url),1000)
        }}>Tarama girdileri ve sonuçları indir</button>}
        <details className="jury-help">
          <summary>Bu analizi jüriye nasıl anlatırım?</summary>
          <p>
            Taramada her seferinde <b>yalnızca bir parametre</b> adım adım
            değiştirilir; diğer tasarım değerleri sabit kalır. Grafikteki eğri,
            o parametrenin seçili metriği nasıl etkilediğini (duyarlılığını)
            gösterir. Örneğin denge payını küçültmek istiyorsan sıfıra en yakın
            örneği seç. Denenmeyen ara değerlerde daha iyi bir sonuç olabilir.
          </p>
        </details>

        <div className="tabs">
          {resolved.map((c) => (
            <button
              key={c.key}
              className={`tab${c.key === active ? ' on' : ''}`}
              onClick={() => setMetric(c.key)}
              title={c.metric?.meaning ?? c.label}
            >
              {withUnit(c.label, c.unit)}
            </button>
          ))}
        </div>

        {col && (
          <div className="metric-info">
            <div className="mi-head">
              <span className="mi-name">{col.label} <TermHelp term={col.label}/></span>
              <span className="mi-unit">Birim: {displayUnit(col.unit)}</span>
              {col.metric && (
                <span className={`mi-dir ${col.metric.goodDirection}`}>
                  {GOOD_DIRECTION_LABEL[col.metric.goodDirection]}
                </span>
              )}
            </div>
            {col.metric ? (
              <>
                <div className="mi-line"><b>Formül:</b> {col.metric.formula}</div>
                <div className="mi-line"><b>Anlamı:</b> {col.metric.meaning}</div>
                <details className="mi-jury">
                  <summary>Jüri sorarsa ne söyleyeyim?</summary>
                  <p>{col.metric.jury}</p>
                </details>
              </>
            ) : (
              <div className="mi-line">
                <b>Anlamı:</b> Bu metrik backend tarafından sağlanıyor; birim
                ve tanım kolon başlığından okunur.
              </div>
            )}
          </div>
        )}

        <div className="plot-wrap" ref={wrapRef}>
          <SeriesPlot data={trace} layout={layout} height={plotH} />
        </div>
      </div>
      <div className="sweep-table-wrap">
        <table className="sweep-table">
          <thead>
            <tr>
              <th className="unit-h">
                {paramDef?.label ?? result.param}
              </th>
              {resolved.map((c) => (
                <th
                  key={c.key}
                  className="unit-h"
                  title={c.metric?.meaning ?? undefined}
                >
                  {withUnit(c.label, c.unit)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {result.rows.map((r, i) => (
              <tr key={i}>
                <td>{cellFmt(r.value)}</td>
                {resolved.map((c) => (
                  <td key={c.key} className={c.key === active ? 'hl' : ''}>
                    {cellFmt(r[c.key])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

const AnalyzeStage = memo(AnalyzeStageBase)
export default AnalyzeStage

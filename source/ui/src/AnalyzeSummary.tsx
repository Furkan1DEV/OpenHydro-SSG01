import { memo } from 'react'
import { METRIC_INFO, cellFmt, sweepParamDef } from './shared'
import type { SweepColumn, SweepResult } from './types'

interface Props {
  result: SweepResult | null
}

/** Kolon etiketi + birim: "Kütle (kg)". Bilinmeyen kolonda backend etiketi. */
function metricLabel(c: SweepColumn, result: SweepResult): string {
  const m = METRIC_INFO[c.key]
  const label = m?.label ?? result.column_meta?.[c.key]?.label ?? c.label
  const unit = m?.unit ?? result.column_meta?.[c.key]?.unit ?? c.unit
  return unit ? `${label} (${unit})` : label
}

function downloadCsv(result: SweepResult) {
  const def = sweepParamDef(result.param)
  const head = [
    def.unit ? `${result.param} (${def.unit})` : result.param,
    ...result.columns.map((c) => metricLabel(c, result)),
  ].join(',')
  const body = result.rows.map(
    (r) => [r.value, ...result.columns.map((c) => r[c.key])].join(','),
  )
  const blob = new Blob([[head, ...body].join('\n')], {
    type: 'text/csv;charset=utf-8',
  })
  const href = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = href
  a.download = `openhydro_sweep_${def.key}.csv`
  a.click()
  URL.revokeObjectURL(href)
}

function AnalyzeSummaryBase({ result }: Props) {
  if (!result) {
    return (
      <section>
        <h2>Tarama özeti</h2>
        <p className="hint">
          Parametre taraması çalıştırıldığında özet, en küçük/en büyük değerler
          ve CSV indirme burada görünür.
        </p>
      </section>
    )
  }

  const def = sweepParamDef(result.param)
  const mins: Record<string, number> = {}
  const maxs: Record<string, number> = {}
  for (const c of result.columns) {
    const vals = result.rows.map((r) => r[c.key])
    mins[c.key] = Math.min(...vals)
    maxs[c.key] = Math.max(...vals)
  }

  return (
    <>
      <section>
        <h2>Tarama özeti</h2>
        <div className="row"><span>Parametre</span><b>{def.label}</b></div>
        <div className="row">
          <span>Aralık</span>
          <b>
            {cellFmt(result.meta.start)} … {cellFmt(result.meta.stop)}
            {def.unit ? ` ${def.unit}` : ''}
          </b>
        </div>
        <div className="row"><span>Nokta</span><b>{result.meta.count}</b></div>
        <div className="row">
          <span>Mod</span>
          <b>{result.mode === 'simulate' ? 'Simülasyon' : 'Özellikler'}</b>
        </div>
        <div className="row">
          <span>Hesap süresi</span>
          <b>{result.meta.wall_time_s.toFixed(2)} s</b>
        </div>
        {result.mode === 'simulate' && (
          <>
            <div className="row"><span>Süre</span><b>{result.meta.duration} s</b></div>
            <div className="row"><span>İtiş</span><b>{result.meta.thrust_n} N</b></div>
          </>
        )}
      </section>

      <section>
        <h2>Taranan noktalarda uç değerler</h2>
        <div className="cmp-table head">
          <span>Metrik (birim)</span><span>min</span><span>max</span>
        </div>
        {result.columns.map((c) => (
          <div
            className="cmp-table"
            key={c.key}
            title={METRIC_INFO[c.key]?.meaning ?? undefined}
          >
            <span>{metricLabel(c, result)}</span>
            <b>{cellFmt(mins[c.key])}</b>
            <b>{cellFmt(maxs[c.key])}</b>
          </div>
        ))}
        <p className="hint">
          Aralık yalnız hesaplanan noktaları kapsar. Noktalar arasındaki değerler ve ölçüm belirsizliği bu tablodan çıkarılamaz.
        </p>
      </section>

      <section>
        <button className="ghost wide" onClick={() => downloadCsv(result)}>
          CSV indir
        </button>
        <p className="hint">
          PNG için grafikteki kamera simgesini kullanın; tablo satırları CSV
          ile aynıdır (SI birimler, ondalık nokta). CSV başlıkları
          <code> kütle (kg)</code> gibi birimi parantez içinde taşır.
        </p>
      </section>
    </>
  )
}

const AnalyzeSummary = memo(AnalyzeSummaryBase)
export default AnalyzeSummary

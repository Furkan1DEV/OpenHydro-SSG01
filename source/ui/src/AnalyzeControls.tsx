import { memo } from 'react'
import { PARAM_INFO, SWEEP_PARAMS, sweepParamDef } from './shared'
import { NumField } from './widgets'
import type { DesignSpec } from './types'
import type { SweepForm, SweepStatus } from './useSweep'

interface Props {
  spec: DesignSpec
  form: SweepForm
  onPatch: (p: Partial<SweepForm>) => void
  status: SweepStatus
  error: string | null
  onRun: () => void
}

const MODES: { key: SweepForm['mode']; label: string }[] = [
  { key: 'properties', label: 'Özellikler' },
  { key: 'simulate', label: 'Simülasyon' },
]

function roundTo(v: number, step: number): number {
  return Math.round(v / step) * step
}

function AnalyzeControlsBase({ spec, form, onPatch, status, error, onRun }: Props) {
  const busy = status === 'busy'
  const def = sweepParamDef(form.param)
  const paramInfo = PARAM_INFO[form.param]

  const selectParam = (key: string) => {
    const d = sweepParamDef(key)
    const cur = Number((spec as unknown as Record<string, number>)[key])
    const span = 0.15 * (d.max - d.min)
    let start = roundTo(Math.max(d.min, cur - span), d.step)
    let stop = roundTo(Math.min(d.max, cur + span), d.step)
    if (!(start < stop)) {
      start = d.min
      stop = d.max
    }
    onPatch({ param: key, start, stop })
  }

  return (
    <>
      <section>
        <h2>Tarama alanı</h2>
        <label className="field">
          <span>Parametre</span>
          <select value={form.param} onChange={(e) => selectParam(e.target.value)}>
            {SWEEP_PARAMS.map((p) => (
              <option key={p.key} value={p.key}>{p.label}</option>
            ))}
          </select>
        </label>
        {paramInfo && (
          <p className="param-info">
            <b>{paramInfo.label}</b>
            <span className="pi-unit">
              {' '}({paramInfo.unit === 'boyutsuz' ? 'boyutsuz' : paramInfo.unit})
            </span>
            {' — '}
            {paramInfo.meaning}
          </p>
        )}
        <div className="field-grid">
          <label>
            <span>Başlangıç{def.unit ? ` (${def.unit})` : ''}</span>
            <NumField
              value={form.start}
              step={def.step}
              onCommit={(v) => {
                if (v !== null) onPatch({ start: v })
              }}
            />
          </label>
          <label>
            <span>Bitiş{def.unit ? ` (${def.unit})` : ''}</span>
            <NumField
              value={form.stop}
              step={def.step}
              onCommit={(v) => {
                if (v !== null) onPatch({ stop: v })
              }}
            />
          </label>
          <label>
            <span>Nokta sayısı</span>
            <NumField
              value={form.count}
              min={2}
              max={form.mode === 'simulate' ? 15 : 60}
              step={1}
              onCommit={(v) => {
                if (v !== null) onPatch({ count: v })
              }}
            />
          </label>
          <label>
            <span>Mod</span>
            <div className="seg mode-seg">
              {MODES.map((m) => (
                <button
                  key={m.key}
                  className={form.mode === m.key ? 'on' : ''}
                  onClick={() => onPatch({ mode: m.key })}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </label>
        </div>
        {form.mode === 'simulate' && (
          <div className="field-grid">
            <label>
              <span>Süre (s)</span>
              <NumField
                value={form.duration}
                min={2}
                max={120}
                step={1}
                onCommit={(v) => {
                  if (v !== null) onPatch({ duration: v })
                }}
              />
            </label>
            <label>
              <span>İtiş (N)</span>
              <NumField
                value={form.thrust_n}
                min={0}
                max={8}
                step={0.1}
                onCommit={(v) => {
                  if (v !== null) onPatch({ thrust_n: v })
                }}
              />
            </label>
          </div>
        )}
        <p className="why-sweep">
          <b>Neden tarama?</b> Bir parametreyi adım adım değiştirip hangi
          metriklerin nasıl etkilendiğini görürsün — optimizasyonun temeli.
        </p>
        <p className="hint">
          Her noktada tasarım slider sınırları uygulanır;{' '}
          {form.mode === 'properties'
            ? 'mod = özellikler: kütle, L/D, B−W, denge payı, GM, islak alan, Munk.'
            : 'mod = simülasyon: özelliklere ek olarak son hız, derinlik değişimi ve en büyük yunuslama.'}
        </p>
      </section>

      <section>
        <h2>Çalıştır</h2>
        <button className="primary wide" disabled={busy} onClick={onRun}>
          {busy ? 'Taranıyor…' : status === 'done' ? 'Yeniden tara' : 'Taramayı başlat'}
        </button>
        <div className="sim-status">
          {error && <span className="sim-err">{error}</span>}
          {!error && busy && <span className="sim-run">Hesaplanıyor…</span>}
          {!error && !busy && status === 'done' && <span className="sim-ok">Tamamlandı ✓</span>}
          {!error && !busy && status === 'idle' && <span>Hazır</span>}
        </div>
      </section>
    </>
  )
}

const AnalyzeControls = memo(AnalyzeControlsBase)
export default AnalyzeControls

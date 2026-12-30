import { memo, useRef } from 'react'
import { TermHelp } from './TermHelp'
import { ESTIMABLE_PARAMS, UPDATE_METHODS } from './useUpdate'
import type { HoldoutFile, UpdateStatus } from './useUpdate'

interface Props {
  params: string[]
  onToggle: (key: string) => void
  method: string
  onMethodChange: (key: string) => void
  holdout: HoldoutFile | null
  onLoadHoldout: (file: File) => void
  onClearHoldout: () => void
  status: UpdateStatus
  error: string | null
  disabled: boolean
  onRun: () => void
}

function UpdateControlsBase({
  params, onToggle, method, onMethodChange, holdout, onLoadHoldout,
  onClearHoldout, status, error, disabled, onRun,
}: Props) {
  const busy = status === 'busy'
  const fileRef = useRef<HTMLInputElement>(null)
  return (
    <section>
      <h2>Model güncelleme (önce/sonra) <TermHelp term="Held-out"/></h2>
      <label className="field-label" htmlFor="upd-method">Yöntem</label>
      <select
        id="upd-method"
        value={method}
        disabled={busy}
        onChange={(e) => onMethodChange(e.target.value)}
      >
        {UPDATE_METHODS.map((m) => (
          <option key={m.key} value={m.key}>{m.label}</option>
        ))}
      </select>
      {ESTIMABLE_PARAMS.map((p) => (
        <label className="toggle" key={p.key}>
          <input
            type="checkbox"
            checked={params.includes(p.key)}
            onChange={() => onToggle(p.key)}
          />
          <span>{p.label}</span>
        </label>
      ))}
      <div className="btn-row">
        <button
          className="ghost"
          disabled={busy}
          onClick={() => fileRef.current?.click()}
        >
          {holdout ? 'Held-out değiştir' : 'Held-out veri (opsiyonel)'}
        </button>
        {holdout && (
          <button className="ghost" disabled={busy} onClick={onClearHoldout}>
            Kaldır
          </button>
        )}
      </div>
      <input
        ref={fileRef}
        type="file"
        accept=".csv,text/csv"
        hidden
        onChange={(e) => {
          const f = e.target.files?.[0]
          if (f) onLoadHoldout(f)
          e.target.value = ''
        }}
      />
      {holdout && (
        <div className="csv-info">
          <div className="row"><span>Held-out</span><b>{holdout.name}</b></div>
        </div>
      )}
      <button
        className="primary wide"
        disabled={disabled || busy || params.length === 0}
        onClick={onRun}
      >
        {busy ? 'Aranıyor…' : 'Parametreleri güncelle'}
      </button>
      <div className="sim-status">
        {error && <span className="sim-err">{error}</span>}
        {!error && busy && (
          <span className="sim-run">Arama sürüyor — birkaç on saniye…</span>
        )}
        {!error && !busy && status === 'done' && (
          <span className="sim-ok">Tamamlandı ✓</span>
        )}
        {!error && !busy && status === 'idle' && disabled && (
          <span>Önce karşılaştırın</span>
        )}
        {!error && !busy && status === 'idle' && !disabled && <span>Hazır</span>}
      </div>
      <p className="hint">
        Seçili parametreler referans hareket CSV'sine en iyi uyan değere aranır; önce/sonra
        model hatası ve seriler sağ panelde/grafikte görünür. Arama ~20–40
        simülasyon koşar. Held-out veri yüklenirse arama <b>eğitim</b> verisinde
        yapılır, önce/sonra hatası ayrılmış referans kümesi üzerinde raporlanır
        (dürüst dışa test).
      </p>
    </section>
  )
}

const UpdateControls = memo(UpdateControlsBase)
export default UpdateControls

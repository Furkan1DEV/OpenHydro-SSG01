import { memo, useRef } from 'react'
import type { CompareStatus, CsvInfo } from './useCompare'

interface Props {
  info: CsvInfo | null
  status: CompareStatus
  error: string | null
  busy: boolean
  onLoadFile: (file: File) => void
  onSample: () => void
  onClear: () => void
  onRun: () => void
}

const CHANNEL_LABELS: Record<string, string> = {
  x_m: 'x ileri',
  z_m: 'z aşağı',
  theta_rad: 'θ yunuslama',
  theta_deg: 'θ yunuslama (°)',
  u_mps: 'u ileri hız',
}

function CompareControlsBase({
  info, status, error, busy, onLoadFile, onSample, onClear, onRun,
}: Props) {
  const inputRef = useRef<HTMLInputElement>(null)

  return (
    <>
      <section>
        <h2>Referans hareket verisi (CSV)</h2>
        <div className="btn-row">
          <button className="ghost" onClick={() => inputRef.current?.click()}>
            CSV yükle
          </button>
          <button className="ghost" onClick={onSample}>Örnek veri</button>
          {info && <button className="ghost" onClick={onClear}>Kaldır</button>}
        </div>
        <input
          ref={inputRef}
          type="file"
          accept=".csv,text/csv"
          hidden
          onChange={(e) => {
            const f = e.target.files?.[0]
            if (f) onLoadFile(f)
            e.target.value = ''
          }}
        />
        {info && (
          <div className="csv-info">
            <div className="row"><span>Dosya</span><b>{info.name}</b></div>
            <div className="row"><span>Veri satırı</span><b>{info.rows}</b></div>
            <div className="row">
              <span>Kanallar</span>
              <b>{info.channels.map((c) => CHANNEL_LABELS[c] ?? c).join(', ')}</b>
            </div>
          </div>
        )}
        <p className="hint">
          Biçim: <code>docs/simulation_reference_format.md</code> — <code>t_s</code>{' '}
          zorunlu; <code>x_m, z_m, theta_rad, u_mps</code> isteğe bağlı
          (SI, ondalık nokta). Simülasyon ayarları Simülasyon sekmesindekilerdir;
          örnek veri yöntem gösterimi için üretilmiştir (birebir karşılaştırma için
          Tasarım'ı sıfırlayın).
        </p>
      </section>

      <section>
        <h2>Karşılaştırma</h2>
        <button
          className="primary wide"
          disabled={!info || busy}
          onClick={onRun}
        >
          {busy ? 'Karşılaştırılıyor…' : 'Karşılaştır'}
        </button>
        <div className="sim-status">
          {error && <span className="sim-err">{error}</span>}
          {!error && busy && <span className="sim-run">Hesaplanıyor…</span>}
          {!error && !busy && status === 'done' && <span className="sim-ok">Tamamlandı ✓</span>}
          {!error && !busy && status === 'idle' && !info && (
            <span>CSV yükleyin ya da örnek veriyi açın</span>
          )}
        </div>
      </section>
    </>
  )
}

const CompareControls = memo(CompareControlsBase)
export default CompareControls

import { memo } from 'react'
import { fmt } from './shared'
import { Row } from './widgets'
import { TermHelp } from './TermHelp'
import type { CompareChannel, CompareResult, UpdateResult } from './types'

const CHANNEL_LABELS: Record<CompareChannel, string> = {
  x_m: 'İleri x (m)',
  z_m: 'Derinlik z (m)',
  theta_rad: 'Yunuslama θ (°)',
  u_mps: 'Hız u (m/s)',
}

const PARAM_LABELS: Record<string, string> = {
  cd_x: 'Cd eksenel',
  cd_n: 'Cd çapraz',
  shell_density_kg_m3: 'Kabuk yoğunluğu',
  wall_thickness_m: 'Et kalınlığı',
}

function CompareMetricsBase({
  result, update,
}: { result: CompareResult | null; update: UpdateResult | null }) {
  if (!result) {
    return <div className="loading">Karşılaştırma bekleniyor…</div>
  }
  const pct = result.model_error_pct
  const pctText = (v: number | null) => v == null ? '—' : `%${fmt(100 * v, 2)}`
  const m = result.meta

  return (
    <>
      <section>
        <h2>Ortalama bağıl hata</h2>
        <div className="model-error">
          {pct == null ? 'Tanımsız' : `%${fmt(pct, 2)}`}
        </div>
        <p className="hint">
          Kanal NRMSE'lerinin ortalaması; NRMSE = RMSE / referans aralığı.
          Sabit referans kanalları ortalamaya girmez; bu kanallarda birimli RMSE okunur.
        </p>
      </section>

      {update && (
        <section>
          <h2>
            Güncelleme (önce/sonra)
            {update.holdout && <span className="chip">held-out</span>}
          </h2>
          {update.holdout && (
            <p className="hint">
              Arama eğitim verisinde yapıldı; tablodaki önce/sonra hatası
              held-out referans kümesi üzerindedir (model seçimi test verisine bakmadan
              yapılır).
            </p>
          )}
          <div className="cmp-table head">
            <span>Metrik</span><span>önce</span><span>sonra</span>
          </div>
          <div className="cmp-table row">
            <span>Model hatası</span>
            <b>%{update.error_before_pct.toFixed(2)}</b>
            <b className={update.error_after_pct <= 10 ? 'good' : 'badtxt'}>
              %{update.error_after_pct.toFixed(2)}
            </b>
          </div>
          {update.holdout &&
            update.error_before_train_pct != null &&
            update.error_after_train_pct != null && (
              <div className="cmp-table row">
                <span>Eğitim hatası</span>
                <b>%{update.error_before_train_pct.toFixed(2)}</b>
                <b>%{update.error_after_train_pct.toFixed(2)}</b>
              </div>
            )}
          {result.channels.map((key) => {
            const b = update.metrics_before[key]
            const a = update.metrics_after[key]
            if (!b || !a) return null
            return (
              <div className="cmp-table row" key={key}>
                <span>{CHANNEL_LABELS[key]}</span>
                <b>{pctText(b.nrmse)}</b>
                <b>{pctText(a.nrmse)}</b>
              </div>
            )
          })}
          {update.params.map((p) => (
            <div className="cmp-table row" key={p}>
              <span>{PARAM_LABELS[p] ?? p}</span>
              <b>{fmt(update.before[p], 4)}</b>
              <b>{fmt(update.after[p], 4)}</b>
            </div>
          ))}
          <Row label="Arama denemesi" value={`${update.n_evals} koşu`} />
        </section>
      )}

      <section>
        <h2>Kanal metrikleri</h2>
        <div className="cmp-table head">
          <span>Kanal / RMSE <TermHelp term="RMSE"/></span>
          <span>NRMSE <TermHelp term="NRMSE"/></span>
          <span>R² <TermHelp term="R²"/></span>
        </div>
        {result.channels.map((key) => {
          const cm = result.metrics[key]
          if (!cm) return null
          return (
            <div className="cmp-table row" key={key}>
              <span>{CHANNEL_LABELS[key]}<br />{fmt(key === 'theta_rad' ? cm.rmse * 180 / Math.PI : cm.rmse, 4)} {key === 'theta_rad' ? '°' : key === 'u_mps' ? 'm/s' : 'm'}</span>
              <b>{pctText(cm.nrmse)}</b>
              <b>{cm.r2 == null ? '—' : fmt(cm.r2, 4)}</b>
            </div>
          )
        })}
      </section>

      <section>
        <h2>Kapsam</h2>
        <Row
          label="Eşleşen aralık"
          value={`${fmt(result.overlap.t0, 2)} – ${fmt(result.overlap.t1, 2)} s`}
        />
        <Row label="Ortak nokta" value={`${result.overlap.n_points}`} />
        <Row
          label="Simülasyon"
          value={`${fmt(m.duration, 1)} s / dt ${(m.dt * 1000).toFixed(0)} ms`}
        />
        <Row label="Hesap süresi" value={`${fmt(m.wall_time_s, 2)} s`} />
      </section>
    </>
  )
}

const CompareMetrics = memo(CompareMetricsBase)
export default CompareMetrics

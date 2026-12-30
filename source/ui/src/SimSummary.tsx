import { memo, useState } from 'react'
import { Row } from './widgets'
import { fmt } from './shared'
import type { SimResult } from './types'

const DEG = 180 / Math.PI

const EVENT_TR: Record<string, string> = {
  surface: 'yüzeye çıkma',
  tumble: 'takla',
}

function eventText(m: SimResult['meta']): string {
  const evs = (m.events ?? []).map((e) => `${EVENT_TR[e.name] ?? e.name} @${e.t.toFixed(1)}s`)
  const base = evs.length ? evs.join(', ') : 'yok'
  return m.stop_reason ? `${base} — durdu` : base
}

function download(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime })
  const href = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = href
  a.download = filename
  a.click()
  URL.revokeObjectURL(href)
}

function toCsv(r: SimResult): string {
  const head = 't_s,x_m,y_m,z_m,roll_rad,pitch_rad,yaw_rad,u_mps,v_mps,w_mps,p_rad_s,q_rad_s,r_rad_s,energy_J'
  const lines = r.t.map((ti, i) =>
    [ti, ...r.eta[i], ...r.nu[i], r.energy[i]].map((v) => String(v)).join(','),
  )
  return [head, ...lines].join('\n')
}

interface Props {
  result: SimResult | null
}

function SimSummaryBase({ result }: Props) {
  const [exporting, setExporting] = useState<'csv' | 'json' | null>(null)

  if (!result) {
    return <div className="loading">Simülasyon sonucu bekleniyor…</div>
  }

  const m = result.meta
  const last = result.t.length - 1
  const etaL = result.eta[last]
  const nuL = result.nu[last]
  const recorded = result.t[last] - result.t[0]
  const dE = result.energy[last] - result.energy[0]
  const maxRoll = Math.max(...result.eta.map((e) => Math.abs(e[3]))) * DEG
  const maxPitch = Math.max(...result.eta.map((e) => Math.abs(e[4]))) * DEG

  const save = (kind: 'csv' | 'json') => {
    setExporting(kind)
    try {
      if (kind === 'csv') download(toCsv(result), 'openhydro_sim.csv', 'text/csv')
      else download(JSON.stringify(result, null, 1), 'openhydro_sim.json', 'application/json')
    } finally {
      setExporting(null)
    }
  }

  return (
    <>
      <section>
        <h2>Koşu</h2>
        <Row label="İstenen süre" value={`${fmt(m.duration, 2)} s`} />
        <Row label="Kaydedilen süre / dt" value={`${fmt(recorded, 2)} s / ${fmt(m.dt * 1000, 2)} ms`} />
        <Row label="Adım / örnek" value={`${m.n_steps} / ${m.n_points}`} />
        <Row label="İndirgeme" value={`stride ${m.stride}`} />
        <Row
          label="Hesap süresi"
          value={`${fmt(m.wall_time_s, 3)} s`}
        />
        <Row label="İtki kaynağı" value={m.controller_active ? 'Görev denetleyicisi' : m.thrust_profile_used ? 'Girilen itki eğrisi' : `${fmt(m.thrust_n, 1)} N sabit`} />
        <Row label="Sürükleme modeli" value={m.drag_on ? 'açık' : 'kapalı'} />
        {(m.thrust_profile_used || (m.events ?? []).length > 0 || m.stop_reason) && (
          <Row
            label="Olaylar"
            value={eventText(m)}
            badge={m.stop_reason ? 'warn' : undefined}
          />
        )}
      </section>

      <section>
        <h2>Son kare (t = {fmt(result.t[last], 2)} s)</h2>
        <Row label="İleri mesafe x" value={`${fmt(etaL[0], 3)} m`} />
        <Row label="Derinlik z" value={`${fmt(etaL[2], 3)} m`} />
        <Row label="Hız u" value={`${fmt(nuL[0], 4)} m/s`} />
        <Row label="Sapma ψ" value={`${fmt(etaL[5] * DEG, 1)}°`} />
        <Row label="Mekanik enerji" value={`${fmt(result.energy[last], 4)} J`} />
      </section>

      <section>
        <h2>Değerlendirme</h2>
        <Row label="Mekanik ΔE (ilk → son)" value={`${fmt(dE, 4)} J`} />
        <Row label="Maks |φ| / |θ|" value={`${fmt(maxRoll, 2)}° / ${fmt(maxPitch, 2)}°`} />
        <Row
          label="Kaydedilen örneklerde 45° eşiği"
          value={maxPitch < 45 && maxRoll < 45 ? 'Altında' : 'Ulaşıldı'}
        />
      </section>

      <section>
        <h2>Dışa aktarım</h2>
        <button className="wide" disabled={exporting !== null} onClick={() => save('csv')}>
          {exporting === 'csv' ? 'Hazırlanıyor…' : 'CSV indir'}
        </button>
        <button className="wide" disabled={exporting !== null} onClick={() => save('json')}>
          {exporting === 'json' ? 'Hazırlanıyor…' : 'Sonucu JSON indir'}
        </button>
        <button className="wide" onClick={() => download(['# Kaynak: OpenHydro 6-DOF simülasyonu', 't_s,x_m,z_m,theta_rad,u_mps', ...result.t.map((t, i) => [t, result.eta[i][0], result.eta[i][2], result.eta[i][4], result.nu[i][0]].join(','))].join('\n'), 'openhydro_sim_referans.csv', 'text/csv')}>
          Karşılaştırma için referans CSV indir
        </button>
      </section>
    </>
  )
}

const SimSummary = memo(SimSummaryBase)
export default SimSummary

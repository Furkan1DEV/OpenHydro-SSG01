import { memo } from 'react'
import { NumField, Row, Slider } from './widgets'
import { useDispersion } from './useDispersion'
import { SCENARIOS } from './scenarios'
import type { DesignSpec, SimCfg, Vec6 } from './types'
import type { SimStatus } from './useSimulation'

function DispersionPanel({ spec, cfg }: { spec: DesignSpec; cfg: SimCfg }) {
  const { nRuns, setNRuns, busy, error, summary, run } = useDispersion(spec, cfg)

  return (
    <section>
      <h2>Dağılım (Monte-Carlo) <TermHelp term="Monte-Carlo"/></h2>
      <p className="hint">İmalat payları altında {nRuns} koşu: mesafe ±, takla olasılığı.</p>
      <Slider label="Koşu sayısı" value={nRuns} min={10} max={200} step={10} decimals={0}
        onChange={(v) => setNRuns(v)} />
      <button className="ghost wide" disabled={busy} onClick={() => void run()}>
        {busy ? 'Koşuluyor…' : 'Dağılımı koş'}
      </button>
      {error && <div className="sim-err">{error}</div>}
      {summary && (
        <>
          <Row label="Mesafe" value={`${summary.distance_mean_m.toFixed(2)} ± ${summary.distance_std_m.toFixed(2)} m`} />
          <Row label="Takla olasılığı" value={`%${(summary.tumble_prob * 100).toFixed(1)}`}
            badge={summary.tumble_prob === 0 ? 'ok' : summary.tumble_prob < 0.1 ? 'warn' : 'bad'} />
          <Row label="θmaks (p95)" value={`${summary.theta_max_p95_deg.toFixed(1)}°`} />
          <Row label="dz" value={`${summary.dz_mean_m.toFixed(3)} ± ${summary.dz_std_m.toFixed(3)} m`} />
        </>
      )}
    </section>
  )
}

const RAD = Math.PI / 180

interface Props {
  spec: DesignSpec
  cfg: SimCfg
  onPatch: (patch: Partial<SimCfg>) => void
  status: SimStatus
  phase: string | null
  error: string | null
  onRun: () => void
  onCancel: () => void
}

const DT_OPTIONS = [0.002, 0.005, 0.01]

const PHASE_TEXT: Record<string, string> = {
  compute: 'Hesaplanıyor…',
  stream: 'Sonuç akıyor…',
}

function SimControls({ spec, cfg, onPatch, status, phase, error, onRun, onCancel }: Props) {
  const busy = status === 'connecting' || status === 'running'
  const eulerDeg = cfg.euler0.map((v) => v / RAD)
  const useProfile = cfg.thrust_profile != null

  const setEuler = (i: 0 | 1 | 2, deg: number) => {
    const next: [number, number, number] = [...cfg.euler0] as [number, number, number]
    next[i] = deg * RAD
    onPatch({ euler0: next })
  }

  const setNu = (i: number, v: number) => {
    const next = [...cfg.nu0] as Vec6
    next[i] = v
    onPatch({ nu0: next })
  }

  const setProfilePoint = (i: number, k: 0 | 1, v: number) => {
    const pts = (cfg.thrust_profile ?? []).map((p) => [...p] as [number, number])
    pts[i][k] = v
    pts.sort((a, b) => a[0] - b[0])
    onPatch({ thrust_profile: pts })
  }

  const addProfilePoint = () => {
    const pts = (cfg.thrust_profile ?? []).map((p) => [...p] as [number, number])
    const t = pts.length ? pts[pts.length - 1][0] + 2 : 0
    pts.push([Math.min(t, cfg.duration), cfg.thrust_n])
    pts.sort((a, b) => a[0] - b[0])
    onPatch({ thrust_profile: pts })
  }

  const removeProfilePoint = (i: number) => {
    const pts = (cfg.thrust_profile ?? []).filter((_, j) => j !== i)
    onPatch({ thrust_profile: pts.length >= 2 ? pts : null })
  }

  const nuLabels = ['u', 'v', 'w', 'p', 'q', 'r']
  const nuUnits = ['m/s', 'm/s', 'm/s', 'rad/s', 'rad/s', 'rad/s']

  return (
    <>
      <section>
        <h2>Görev senaryosu</h2>
        <p className="hint" style={{ marginTop: 0 }}>
          Jüri sunumu için hazır görev: seçince tüm koşu ayarları ve varsa
          kontrolör otomatik uygulanır.
        </p>
        <div className="scenario-list">
          <button
            className={`scenario-card${!cfg.scenario ? ' on' : ''}`}
            onClick={() => onPatch({ scenario: null, scenario_duration_s: null })}
          >
            <b>Serbest ayar</b>
            <small>Kontrolcü yok; burada girilen itki doğrudan ideal eksenel kuvvettir</small>
            <span className="scenario-badge open">Açık döngü</span>
          </button>
          {SCENARIOS.map((s) => (
            <button
              key={s.key}
              className={`scenario-card${cfg.scenario === s.key ? ' on' : ''}`}
              onClick={() => onPatch({ scenario: s.key, ...s.overrides, scenario_duration_s: null })}
            >
              <b>{s.label}</b>
              <small>{s.description}</small>
              <span className={`scenario-badge ${s.kind}`}>{s.badge}</span>
            </button>
          ))}
        </div>
        {cfg.scenario && (
          <p className="hint">
            Süre değiştirilebilir; adım ve diğer koşullar senaryodan gelir.
            Diğer koşulları düzenlemek için “Serbest ayar”ı seçin.
          </p>
        )}
      </section>

      <section>
        <h2>Koşu</h2>
        <Slider
          label="Süre" value={cfg.duration} min={2} max={120} step={1} decimals={0} unit="s"
          onChange={(v) => onPatch({ duration: v, scenario_duration_s: cfg.scenario ? v : null })}
        />
        <div className="dt-seg">
          <span>Adım dt</span>
          <div className="seg">
            {DT_OPTIONS.map((d) => (
              <button
                key={d}
                disabled={Boolean(cfg.scenario)}
                className={cfg.dt === d ? 'on' : ''}
                onClick={() => onPatch({ dt: d })}
              >
                {(d * 1000).toFixed(0)} ms
              </button>
            ))}
          </div>
        </div>
        {!busy && (
          <button className="primary wide" onClick={onRun}>
            {status === 'done' ? 'Yeniden çalıştır' : 'Simülasyonu başlat'}
          </button>
        )}
        {busy && (
          <button className="wide" onClick={onCancel}>İptal</button>
        )}
        <div className="sim-status">
          {error && <span className="sim-err">{error}</span>}
          {!error && busy && <span className="sim-run">{PHASE_TEXT[phase ?? ''] ?? 'Bağlanıyor…'}</span>}
          {!error && !busy && status === 'done' && <span className="sim-ok">Tamamlandı ✓</span>}
          {!error && !busy && status === 'idle' && <span>Hazır</span>}
        </div>
      </section>

      {!cfg.scenario && <>
      <section>
        <h2>Başlangıç koşulları</h2>
        <Slider
          label="Merkez derinliği (z₀)" value={cfg.p0[2]} min={0} max={2} step={0.05} decimals={2} unit="m"
          onChange={(v) => onPatch({ p0: [0, 0, v] })}
        />
        <div className="comp-table">
          <div className="comp-row nu-grid">
            {nuLabels.map((lb, i) => (
              <label className="mini" key={lb}>
                <span>{lb}₀ {nuUnits[i]}</span>
                <NumField
                  value={cfg.nu0[i]}
                  step={i < 3 ? 0.05 : 0.01}
                  onCommit={(v) => {
                    if (v !== null) setNu(i, v)
                  }}
                />
              </label>
            ))}
          </div>
        </div>
        <Slider
          label="Yalınama φ₀" value={eulerDeg[0]} min={-30} max={30} step={1} decimals={0} unit="°"
          onChange={(v) => setEuler(0, v)}
        />
        <Slider
          label="Yunuslama θ₀" value={eulerDeg[1]} min={-30} max={30} step={1} decimals={0} unit="°"
          onChange={(v) => setEuler(1, v)}
        />
        <Slider
          label="Sapma ψ₀" value={eulerDeg[2]} min={-180} max={180} step={5} decimals={0} unit="°"
          onChange={(v) => setEuler(2, v)}
        />
      </section>

      <section>
        <h2>Kuvvet ve ortam</h2>
        {!cfg.scenario && (
          <p className="hint">
            Serbest ayarda itki, motordan ve pervane çalışma haritasından hesaplanmaz;
            gövdeye doğrudan uygulanan ideal kuvvettir. Motor–pervane modeli ve fin
            kontrolü için görev senaryolarını kullanın.
          </p>
        )}
        <label className="toggle">
          <input
            type="checkbox"
            checked={useProfile}
            onChange={(e) => onPatch({
              thrust_profile: e.target.checked
                ? [[0, cfg.thrust_n], [cfg.duration, cfg.thrust_n]]
                : null,
            })}
          />
          <span>İtiş eğrisi (sabit yerine)</span>
        </label>
        {!useProfile && (
          <Slider
            label="İdeal eksenel itki" value={cfg.thrust_n} min={0} max={50} step={0.1} decimals={1} unit="N"
            onChange={(v) => onPatch({ thrust_n: v })}
          />
        )}
        {useProfile && (
          <>
            <div className="comp-table">
              {(cfg.thrust_profile ?? []).map((pt, i) => (
                <div className="comp-row tp-row" key={i}>
                  <label className="mini">
                    <span>t s</span>
                    <NumField
                      value={pt[0]}
                      min={0}
                      step={0.5}
                      onCommit={(v) => {
                        if (v !== null) setProfilePoint(i, 0, v)
                      }}
                    />
                  </label>
                  <label className="mini">
                    <span>T N</span>
                    <NumField
                      value={pt[1]}
                      min={0}
                      step={0.1}
                      onCommit={(v) => {
                        if (v !== null) setProfilePoint(i, 1, v)
                      }}
                    />
                  </label>
                  <button className="icon" title="Sil" onClick={() => removeProfilePoint(i)}>
                    ×
                  </button>
                </div>
              ))}
            </div>
            <button className="ghost wide" onClick={addProfilePoint}>+ Nokta ekle</button>
          </>
        )}
        <Slider
          label="Su akımı (x)" value={cfg.current[0]} min={-0.3} max={0.3} step={0.01} decimals={2} unit="m/s"
          onChange={(v) => onPatch({ current: [v, cfg.current[1], cfg.current[2]] })}
        />
        <Slider
          label="Su akımı (y)" value={cfg.current[1]} min={-0.3} max={0.3} step={0.01} decimals={2} unit="m/s"
          onChange={(v) => onPatch({ current: [cfg.current[0], v, cfg.current[2]] })}
        />
        <Slider
          label="Su akımı (z)" value={cfg.current[2]} min={-0.3} max={0.3} step={0.01} decimals={2} unit="m/s"
          onChange={(v) => onPatch({ current: [cfg.current[0], cfg.current[1], v] })}
        />
        <label className="toggle">
          <input
            type="checkbox"
            checked={cfg.drag_on}
            onChange={(e) => onPatch({ drag_on: e.target.checked })}
          />
          <span>Sürükleme modeli</span>
        </label>
        <label className="toggle">
          <input
            type="checkbox"
            checked={!!cfg.stop_on_event}
            onChange={(e) => onPatch({ stop_on_event: e.target.checked })}
          />
          <span>Olayda dur (yüzey/takla)</span>
        </label>
      </section>
      <DispersionPanel key={JSON.stringify([spec, cfg])} spec={spec} cfg={cfg} />
      </>}
    </>
  )
}

export default memo(SimControls)
import { TermHelp } from './TermHelp'

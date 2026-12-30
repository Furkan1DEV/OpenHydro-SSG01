import { lazy, memo, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type * as THREE from 'three'
import ssg01Reference from '../../design/ssg01_reference.json'
const BodyViewer = lazy(() => import('./BodyViewer'))
import { exportProject, exportStl, fetchBalance, fetchOptimize, fetchPreset, fetchPresets, fetchProfile, fetchProperties, importStl } from './api'
import type { OptimizeFreeVar, OptimizeMetrics, OptimizeObjective, OptimizeResult, PresetInfo } from './api'
import AnalyzeControls from './AnalyzeControls'
const AnalyzeStage = lazy(() => import('./AnalyzeStage'))
const CfdTab = lazy(() => import('./CfdTab'))
import AnalyzeSummary from './AnalyzeSummary'
const MlPilotStage = lazy(() => import('./MlPilotStage'))
const CompareCharts = lazy(() => import('./CompareCharts'))
import CompareControls from './CompareControls'
import CompareMetrics from './CompareMetrics'
const SimCharts = lazy(() => import('./SimCharts'))
import SimControls from './SimControls'
import SimSummary from './SimSummary'
import UpdateControls from './UpdateControls'
import { useCompare } from './useCompare'
import { useSimulation } from './useSimulation'
import { useSweep } from './useSweep'
import { TermHelp } from './TermHelp'
import { useUpdate } from './useUpdate'
import { NumField, Row, Slider } from './widgets'
import { fmt } from './shared'
import type {
  ComponentItem, DesignSpec, Pose, Profile, Properties, SimCfg, SimResult,
  StlGeometry, StlImportResult,
} from './types'

const DEFAULT_SPEC: DesignSpec = structuredClone(ssg01Reference) as DesignSpec

const DEFAULT_SIM: SimCfg = {
  duration: 20,
  dt: 0.005,
  p0: [0, 0, 0.3],
  euler0: [0, 0, 0],
  nu0: [0, 0, 0, 0, 0, 0],
  current: [0, 0, 0],
  thrust_n: 0.2,
  thrust_profile: null,
  stop_on_event: false,
  drag_on: true,
  max_points: 600,
}

interface FinBase {
  chord_m: number
  span_m: number
  x_m: number
  h_m: number
  thickness_m: number
  taper: number
  sweep_deg: number
  cl_alpha?: number | null
}

const DEFAULT_FIN: FinBase = {
  chord_m: 0.115, span_m: 0.075, x_m: -0.255, h_m: 0.035,
  thickness_m: 0.002, taper: 0.65, sweep_deg: 12,
}

const MATERIALS = [
  'generic', 'PLA', 'PETG', 'ABS', 'nylon', 'epoxy', 'pvc-foam',
  'aluminum-6061', 'aluminum-6082', 'steel-316', 'titanium-ti64', 'hdpe', 'pvc', 'gfrp', 'cfrp',
  'brass', 'lead', 'lipo', 'electronics',
]

interface SliderDef {
  key: 'L' | 'D_max' | 'nose_ratio' | 'tail_ratio' | 'nose_shape' |
       'tail_shape' | 'base_radius' | 'wall_thickness_m' |
       'shell_density_kg_m3' | 'roughness_m' | 'cd_x' | 'cd_n' | 'rho'
  label: string
  min: number
  max: number
  step: number
  decimals: number
  unit?: string
}

const BODY_SLIDERS: SliderDef[] = [
  { key: 'L', label: 'Boy (L)', min: 0.3, max: 2.0, step: 0.01, decimals: 2, unit: 'm' },
  { key: 'D_max', label: 'Çap (D)', min: 0.04, max: 0.4, step: 0.005, decimals: 3, unit: 'm' },
  { key: 'nose_ratio', label: 'Burun oranı', min: 0, max: 0.6, step: 0.01, decimals: 2, unit: 'boyutsuz' },
  { key: 'tail_ratio', label: 'Kuyruk oranı', min: 0, max: 0.5, step: 0.01, decimals: 2, unit: 'boyutsuz' },
  { key: 'nose_shape', label: 'Burun formu (n)', min: 1, max: 5, step: 0.1, decimals: 1, unit: 'boyutsuz' },
  { key: 'tail_shape', label: 'Kuyruk formu (m)', min: 1, max: 5, step: 0.1, decimals: 1, unit: 'boyutsuz' },
  { key: 'base_radius', label: 'Kuyruk yarıçapı', min: 0, max: 0.06, step: 0.001, decimals: 3, unit: 'm' },
]

const SHELL_SLIDERS: SliderDef[] = [
  { key: 'wall_thickness_m', label: 'Et kalınlığı', min: 0.001, max: 0.012, step: 0.0005, decimals: 4, unit: 'm' },
  { key: 'shell_density_kg_m3', label: 'Kabuk yoğunluğu', min: 600, max: 2400, step: 10, decimals: 0, unit: 'kg/m³' },
  { key: 'roughness_m', label: 'Yüzey pürüzlülüğü (CFD’ye)', min: 0, max: 0.0005, step: 0.000005, decimals: 6, unit: 'm' },
]

const HYDRO_SLIDERS: SliderDef[] = [
  { key: 'cd_x', label: 'Cd eksenel (boyutsuz)', min: 0.05, max: 1.5, step: 0.01, decimals: 2, unit: 'boyutsuz' },
  { key: 'cd_n', label: 'Cd çapraz akış (boyutsuz)', min: 0.3, max: 2.5, step: 0.05, decimals: 2, unit: 'boyutsuz' },
  { key: 'rho', label: 'Su yoğunluğu', min: 997, max: 1030, step: 1, decimals: 0, unit: 'kg/m³' },
]

// ---- Itki sistemi (propulziyon) -----------------------------------------
const MOTOR_TYPES: { key: string; label: string; hint: string }[] = [
  { key: 'pervane', label: 'Tek pervane', hint: 'arka şaft + üç kanatlı itki' },
  { key: 'suzulme', label: 'Süzülme pervanesi', hint: 'sessiz, düşük itki / yüksek verim' },
  { key: 'torpido', label: 'Torpido itici', hint: 'yüksek itki, kısa süreli' },
  { key: 'cift_pervane', label: 'Çift pervane', hint: 'dengeli itki + manevra' },
]

function motorHasPropeller(motorType?: string): boolean {
  return motorType === 'pervane' || motorType === 'suzulme' || motorType === 'torpido' || motorType === 'cift_pervane'
}

// Optimizasyon degiskenleri: DesignSpec alan adlari + varsayilan araliklar.
const OPT_VARS: { name: string; label: string; unit: string; min: number; max: number; step: number }[] = [
  { name: 'L', label: 'Boy (L)', unit: 'm', min: 0.4, max: 2.0, step: 0.01 },
  { name: 'D_max', label: 'Çap (D)', unit: 'm', min: 0.04, max: 0.4, step: 0.005 },
  { name: 'nose_ratio', label: 'Burun oranı', unit: 'boyutsuz', min: 0.05, max: 0.6, step: 0.01 },
  { name: 'tail_ratio', label: 'Kuyruk oranı', unit: 'boyutsuz', min: 0.0, max: 0.5, step: 0.01 },
  { name: 'base_radius', label: 'Kuyruk yarıçapı', unit: 'm', min: 0.0, max: 0.06, step: 0.001 },
  { name: 'nose_shape', label: 'Burun formu (n)', unit: 'boyutsuz', min: 1, max: 5, step: 0.1 },
  { name: 'tail_shape', label: 'Kuyruk formu (m)', unit: 'boyutsuz', min: 1, max: 5, step: 0.1 },
  { name: 'wall_thickness_m', label: 'Et kalınlığı', unit: 'm', min: 0.001, max: 0.012, step: 0.0005 },
  { name: 'shell_density_kg_m3', label: 'Kabuk yoğunluğu', unit: 'kg/m³', min: 600, max: 2400, step: 10 },
]

const OBJECTIVES: { key: OptimizeObjective; label: string }[] = [
  { key: 'min_drag', label: 'En düşük sürükleme (hedef hızda)' },
  { key: 'max_ld', label: 'En yüksek L / D' },
  { key: 'min_mass', label: 'En düşük kütle' },
  { key: 'max_gm', label: 'En yüksek GM (kararlılık)' },
  { key: 'min_munk', label: 'En düşük Munk momenti' },
]

// Optimize sonuc tablosu: metrik -> etiket + birim + ondalik.
const OPT_METRICS: { key: keyof OptimizeMetrics; label: string; unit: string; d: number; better: 'min' | 'max' }[] = [
  { key: 'mass_kg', label: 'Kütle', unit: 'kg', d: 3, better: 'min' },
  { key: 'ld_ratio', label: 'L / D', unit: '', d: 2, better: 'max' },
  { key: 'net_force_n', label: 'Net B − W', unit: 'N', d: 2, better: 'min' },
  { key: 'equilibrium_margin', label: 'Denge payı', unit: '', d: 4, better: 'min' },
  { key: 'gm_submerged_m', label: 'GM (tam batık)', unit: 'm', d: 4, better: 'max' },
  { key: 'wetted_area_m2', label: 'Islak alan', unit: 'm²', d: 4, better: 'min' },
  { key: 'munk_kg', label: 'Munk momenti', unit: 'kg', d: 2, better: 'min' },
]

function caliberText(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return '—'
  return `${v.toFixed(2)} kalibre`
}

function caliberBadge(v: number | null | undefined): 'ok' | 'warn' | 'bad' {
  if (v == null || !Number.isFinite(v)) return 'warn'
  if (v > 1) return 'ok'
  if (v > 0) return 'warn'
  return 'bad'
}

const Playhead = memo(function Playhead({
  result, idx,
}: { result: SimResult | null; idx: number }) {
  if (!result || idx >= result.t.length) return null
  const e = result.eta[idx]
  const nu = result.nu[idx]
  return (
    <div className="playhead">
      <span>t {result.t[idx].toFixed(2)} s</span>
      <span>x {e[0].toFixed(2)} m</span>
      <span>z {e[2].toFixed(2)} m</span>
      <span>u {nu[0].toFixed(2)} m/s</span>
    </div>
  )
})

// ---------------------------------------------------------------------------
//  Tasarim yardimci bilesenleri (OpenRocket tarzi)
// ---------------------------------------------------------------------------

/** SliderDef -> Slider koprusu: birim yoksa "boyutsuz" yazar. */
function SliderSatır({
  def, value, min, max, onChange,
}: {
  def: SliderDef
  value: number
  min?: number
  max?: number
  onChange: (v: number) => void
}) {
  return (
    <Slider
      label={def.label}
      value={value}
      min={min ?? def.min}
      max={max ?? def.max}
      step={def.step}
      decimals={def.decimals}
      unit={def.unit ?? 'boyutsuz'}
      onChange={onChange}
    />
  )
}

/** Preset galeri karti icin 48 noktali SVG siluet (x_norm, r_m). */
function PresetThumb({ thumb }: { thumb?: [number, number][] }) {
  if (!thumb || thumb.length < 2) {
    return <div className="preset-thumb empty" aria-hidden="true" />
  }
  const rMax = Math.max(...thumb.map((p) => p[1]), 1e-9)
  const W = 100
  const H = 30
  const pad = 3
  const y = (r: number) => H / 2 - (r / rMax) * (H / 2 - pad)
  const top = thumb.map(([x, r]) => `${(x * W).toFixed(2)},${y(r).toFixed(2)}`)
  const bot = [...thumb].reverse().map(
    ([x, r]) => `${(x * W).toFixed(2)},${(H - y(r)).toFixed(2)}`,
  )
  return (
    <svg className="preset-thumb" viewBox={`0 0 ${W} ${H}`} aria-hidden="true">
      <polygon points={[...top, ...bot].join(' ')} />
    </svg>
  )
}

interface OptVarRow {
  name: string
  label: string
  unit: string
  enabled: boolean
  min: number
  max: number
  step: number
}

/** Varsayilan degisken seti: yalnizca ana boyutlar acik (L, D, oranlar). */
function defaultOptVars(): OptVarRow[] {
  const auto = new Set(['L', 'D_max', 'nose_ratio', 'tail_ratio'])
  return OPT_VARS.map((v) => ({
    name: v.name, label: v.label, unit: v.unit,
    enabled: auto.has(v.name), min: v.min, max: v.max, step: v.step,
  }))
}

/** "⚙ Optimize Et" modal diyalogu: amac + serbest degiskenler -> /api/design/optimize. */
function OptimizeDialog({
  open, spec, onClose, onApply,
}: {
  open: boolean
  spec: DesignSpec
  onClose: () => void
  onApply: (best: Partial<DesignSpec>) => void
}) {
  const [objective, setObjective] = useState<OptimizeObjective>('min_drag')
  const [targetSpeed, setTargetSpeed] = useState(0.6)
  const [massFixed, setMassFixed] = useState(true)
  const [vars, setVars] = useState<OptVarRow[]>(defaultOptVars)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const [res, setRes] = useState<OptimizeResult | null>(null)

  // Parent mounts a fresh dialog per opening; state initializers perform reset.
  if (!open) return null

  const patchVar = (name: string, patch: Partial<OptVarRow>) =>
    setVars((vs) => vs.map((v) => (v.name === name ? { ...v, ...patch } : v)))

  const run = async () => {
    const free = vars.filter((v) => v.enabled)
    if (free.length === 0) {
      setErr('En az bir değişken seçin (işaretleyin).')
      return
    }
    const bad = free.find((v) => !(v.min < v.max))
    if (bad) {
      setErr(`${bad.label}: min, max'tan küçük olmalı.`)
      return
    }
    setBusy(true)
    setErr(null)
    setRes(null)
    try {
      const freeVars: OptimizeFreeVar[] = free.map((v) => ({
        name: v.name, min: v.min, max: v.max,
      }))
      const r = await fetchOptimize(spec, {
        objective,
        target_speed_m_s: targetSpeed,
        free_vars: freeVars,
        mass_tolerance: massFixed ? 0.01 : undefined,
        max_iter: 60,
      })
      setRes(r)
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }

  const changedNames = res
    ? vars.filter((v) => v.enabled).filter((v) => {
        const b = res.best[v.name as keyof DesignSpec]
        const s = spec[v.name as keyof DesignSpec]
        return typeof b === 'number' && typeof s === 'number'
          && Math.abs(b - s) > 1e-6
      }).map((v) => v.name)
    : []

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true">
      <div className="modal opt-modal">
        <div className="modal-head">
          <h2>⚙ Tasarım Optimizasyonu</h2>
          <button className="icon" onClick={onClose} title="Kapat">×</button>
        </div>

        <div className="modal-body">
          <div className="field">
            <span>Amaç</span>
            <select
              value={objective}
              onChange={(e) => setObjective(e.target.value as OptimizeObjective)}
            >
              {OBJECTIVES.map((o) => (
                <option key={o.key} value={o.key}>{o.label}</option>
              ))}
            </select>
          </div>

          <div className="field-grid">
            <label>
              <span>Hedef hız (m/s)</span>
              <NumField
                value={targetSpeed}
                step={0.1}
                min={0.05}
                max={1.2}
                onCommit={(v) => { if (v !== null) setTargetSpeed(v) }}
              />
            </label>
            <label className="toggle" style={{ alignSelf: 'end' }}>
              <input
                type="checkbox"
                checked={massFixed}
                onChange={(e) => setMassFixed(e.target.checked)}
              />
              <span>Kütle değişmesin (±%1)</span>
            </label>
          </div>
          <p className="hint">
            Hedef hız <b>min sürükleme</b> ve <b>min kütle</b> amaçlarında
            kullanılır. İşaretli parametreler değişir, işaretsizler sabit kalır.
          </p>

          <div className="field-label">Değişkenler (işaretle → değişir)</div>
          <div className="opt-vars">
            <div className="opt-var head">
              <span />
              <span>Parametre</span>
              <span>min</span>
              <span>max</span>
            </div>
            {vars.map((v) => (
              <div className={`opt-var${v.enabled ? ' on' : ''}`} key={v.name}>
                <input
                  type="checkbox"
                  checked={v.enabled}
                  onChange={(e) => patchVar(v.name, { enabled: e.target.checked })}
                />
                <span className="name">
                  {v.label} <em>{v.unit}</em>
                </span>
                <NumField
                  value={v.min}
                  step={v.step}
                  onCommit={(x) => { if (x !== null) patchVar(v.name, { min: x }) }}
                />
                <NumField
                  value={v.max}
                  step={v.step}
                  onCommit={(x) => { if (x !== null) patchVar(v.name, { max: x }) }}
                />
              </div>
            ))}
          </div>

          {err && <div className="opt-err">{err}</div>}
          {busy && <div className="opt-busy">Optimizasyon çalışıyor… (60 iterasyona kadar)</div>}

          {res && (
            <div className="opt-result">
              <div className="opt-msg">
                {res.message}
                <small>
                  {res.n_evals} değerlendirme · {fmt(res.runtime_s, 2)} s
                </small>
              </div>
              <div className="opt-table">
                <div className="opt-table head">
                  <span>Ölçüt</span><span>Önce</span><span>Sonra</span><span>Δ</span>
                </div>
                {OPT_METRICS.map((mt) => {
                  const b = res.before[mt.key]
                  const a = res.after[mt.key]
                  const delta = a - b
                  const good = mt.better === 'min' ? delta < 0 : delta > 0
                  return (
                    <div className="opt-table row" key={mt.key}>
                      <span>
                        {mt.label}{mt.unit ? ` (${mt.unit})` : ''}
                      </span>
                      <b>{fmt(b, mt.d)}</b>
                      <b>{fmt(a, mt.d)}</b>
                      <b className={Math.abs(delta) < 1e-9 ? '' : good ? 'good' : 'badtxt'}>
                        {delta >= 0 ? '+' : '−'}{fmt(Math.abs(delta), mt.d)}
                      </b>
                    </div>
                  )
                })}
              </div>
              {changedNames.length > 0 && (
                <div className="opt-changed">
                  Değişen: {changedNames.join(', ')}
                </div>
              )}
            </div>
          )}
        </div>

        <div className="modal-foot">
          <button className="primary" disabled={busy} onClick={() => void run()}>
            {busy ? 'Çalışıyor…' : 'Optimize Et'}
          </button>
          <button
            className="ghost"
            disabled={!res?.ok || busy}
            title="En iyi tasarımı mevcut spec'e uygula"
            onClick={() => { if (res?.ok && !busy) { onApply(res.best); onClose() } }}
          >
            Sonucu Uygula
          </button>
          <button className="ghost" onClick={onClose}>Kapat</button>
        </div>
      </div>
    </div>
  )
}

export default function App() {
  const [spec, setSpec] = useState<DesignSpec>(DEFAULT_SPEC)
  const [finOn, setFinOn] = useState(true)
  const [finBase, setFinBase] = useState<FinBase>(DEFAULT_FIN)
  const [profile, setProfile] = useState<Profile | null>(null)
  const [props, setProps] = useState<Properties | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [exporting, setExporting] = useState<'stl' | 'json' | null>(null)
  const [imported, setImported] = useState<{
    name: string; doc: StlImportResult; geo: THREE.BufferGeometry
  } | null>(null)
  const [importing, setImporting] = useState(false)
  const stlInputRef = useRef<HTMLInputElement>(null)
  const preImportGeoRef = useRef<StlGeometry | null>(null)
  const [view, setView] = useState<'design' | 'sim' | 'compare' | 'analyze' | 'cfd' | 'ml'>(() => {
    if (window.location.hash === '#sim') return 'sim'
    if (window.location.hash === '#compare') return 'compare'
    if (window.location.hash === '#analyze') return 'analyze'
    if (window.location.hash === '#cfd') return 'cfd'
    if (window.location.hash === '#ml') return 'ml'
    return 'design'
  })
  const [baseline, setBaseline] = useState<{ label: string; props: Properties } | null>(null)
  const [presets, setPresets] = useState<PresetInfo[]>([])
  const [presetBusy, setPresetBusy] = useState<string | null>(null)
  const [balanceBusy, setBalanceBusy] = useState(false)
  const [optOpen, setOptOpen] = useState(false)
  const [propTargetSpeed, setPropTargetSpeed] = useState(0.6)
  const [simCfg, setSimCfg] = useState<SimCfg>(DEFAULT_SIM)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [frameIdx, setFrameIdx] = useState(0)
  const profileSeqRef = useRef(0)
  const propsSeqRef = useRef(0)
  const simTRef = useRef(0)

  const sim = useSimulation()
  const cmp = useCompare()
  const anl = useSweep()
  const upd = useUpdate()

  useEffect(() => {
    const h = view === 'design' ? '' : `#${view}`
    if (window.location.hash !== h) {
      window.history.replaceState(null, '', h || window.location.pathname)
    }
  }, [view])

  const requestSpec = useMemo<DesignSpec>(() => {
    const fins = finOn
      ? [0, 90, 180, 270].map((phi) => ({
          ...finBase, phi_deg: phi, cd: 1.1, cd_axial: 0.02,
        }))
      : []
    return { ...spec, fins }
  }, [spec, finOn, finBase])

  const { cancel: cancelSim } = sim
  const { resetResult: resetCompare } = cmp
  const { clear: clearSweep } = anl
  const { clear: clearUpdate } = upd
  useEffect(() => {
    cancelSim()
    resetCompare()
    clearSweep()
    clearUpdate()
  }, [requestSpec, simCfg, cancelSim, resetCompare, clearSweep, clearUpdate])

  useEffect(() => { clearUpdate() }, [cmp.csvText, clearUpdate])

  useEffect(() => {
    fetchPresets()
      .then((p) => setPresets(p))
      .catch(() => setPresets([]))
  }, [])

  useEffect(() => {
    const seq = ++profileSeqRef.current
    fetchProfile(requestSpec)
      .then((p) => {
        if (profileSeqRef.current === seq) setProfile(p)
      })
      .catch((e: Error) => {
        if (profileSeqRef.current === seq) setError(e.message)
      })
  }, [requestSpec])

  useEffect(() => {
    const seq = ++propsSeqRef.current
    const id = window.setTimeout(() => {
      fetchProperties(requestSpec)
        .then((p) => {
          if (propsSeqRef.current === seq) {
            setProps(p)
            setError(null)
          }
        })
        .catch((e: Error) => {
          if (propsSeqRef.current === seq) setError(e.message)
        })
    }, 250)
    return () => window.clearTimeout(id)
  }, [requestSpec])

  useEffect(() => {
    if (!playing || view !== 'sim' || !sim.result) return
    const t = sim.result.t
    const last = t[t.length - 1]
    let prev = performance.now()
    let raf = 0
    const step = (now: number) => {
      const dtReal = Math.min((now - prev) / 1000, 0.1)
      prev = now
      simTRef.current += dtReal * speed
      if (simTRef.current >= last) simTRef.current = 0
      let lower = 0
      let upper = t.length - 1
      while (upper - lower > 1) {
        const middle = Math.floor((lower + upper) / 2)
        if (t[middle] <= simTRef.current) lower = middle
        else upper = middle
      }
      const idx = simTRef.current - t[lower] < t[upper] - simTRef.current ? lower : upper
      setFrameIdx(idx)
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [playing, view, speed, sim.result])

  const pose = useMemo<Pose | null>(() => {
    if (view !== 'sim' || !sim.result) return null
    const e = sim.result.eta[frameIdx]
    const q = sim.result.quat[frameIdx]
    if (!e || !q) return null
    return { p: [e[0], e[1], e[2]], q: [q[0], q[1], q[2], q[3]] }
  }, [view, sim.result, frameIdx])

  const trajectory = useMemo(() => {
    if (!sim.result) return null
    const eta = sim.result.eta
    const stride = Math.max(1, Math.ceil(eta.length / 400))
    const out: number[] = []
    for (let i = 0; i < eta.length - 1; i += stride) {
      out.push(eta[i][0], eta[i][1], eta[i][2])
    }
    const end = eta[eta.length - 1]
    out.push(end[0], end[1], end[2])
    return out
  }, [sim.result])

  const loadPreset = useCallback(async (name: string) => {
    setPresetBusy(name)
    setError(null)
    try {
      const d = await fetchPreset(name)
      const fins = d.spec.fins ?? []
      setFinOn(fins.length > 0)
      setSpec({ ...d.spec, fins: [] })
      if (fins.length > 0) {
        setFinBase({
          chord_m: fins[0].chord_m,
          span_m: fins[0].span_m,
          x_m: fins[0].x_m,
          h_m: fins[0].h_m,
          thickness_m: fins[0].thickness_m ?? 0.002,
          taper: fins[0].taper ?? 1,
          sweep_deg: fins[0].sweep_deg ?? 0,
          cl_alpha: fins[0].cl_alpha ?? null,
        })
      }
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setPresetBusy(null)
    }
  }, [])

  const balanceDesign = useCallback(async () => {
    setBalanceBusy(true)
    setError(null)
    try {
      const d = await fetchBalance(requestSpec)
      const fins = d.spec.fins ?? []
      setFinOn(fins.length > 0)
      setSpec({ ...d.spec, fins: [] })
      if (fins.length > 0) {
        setFinBase({
          chord_m: fins[0].chord_m,
          span_m: fins[0].span_m,
          x_m: fins[0].x_m,
          h_m: fins[0].h_m,
          thickness_m: fins[0].thickness_m ?? 0.002,
          taper: fins[0].taper ?? 1,
          sweep_deg: fins[0].sweep_deg ?? 0,
          cl_alpha: fins[0].cl_alpha ?? null,
        })
      }
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setBalanceBusy(false)
    }
  }, [requestSpec])

  const setField = useCallback(
    (key: SliderDef['key'], value: number) => {
      setSpec((s) => {
        // Slider sinirlari hizli gezinme icindir; sayisal kutu serbesttir.
        // Fiziksel iliskiler daha sonra hesaplama kapisinda uyarilir, burada
        // sessizce baska bir alani degistirip kullanicinin girdisini bozmayiz.
        return { ...s, [key]: value }
      })
    },
    [],
  )

  /** Itki sistemi alanlarini (spec.motor*) gunceller. */
  const setMotor = useCallback((patch: Partial<DesignSpec>) => {
    setSpec((s) => {
      const next: DesignSpec = { ...s, ...patch, propeller_enabled: true }
      if (patch.motor_tipi) {
        // Motor tipi yalnizca etiket degil, gorunen pervane mimarisini de
        // secen tasarim karari olsun. Kullanici daha sonra kafes/duct'u
        // ayrica degistirebilir.
        if (patch.motor_tipi === 'suzulme') {
          next.propeller_enclosure = 'duct'
          next.propeller_blades = next.propeller_blades ?? 3
        } else if (patch.motor_tipi === 'torpido') {
          next.propeller_enclosure = 'guard'
          next.propeller_blades = Math.max(4, next.propeller_blades ?? 4)
        } else if (patch.motor_tipi === 'cift_pervane') {
          next.propeller_enclosure = 'open'
          next.propeller_blades = next.propeller_blades ?? 3
        } else {
          next.propeller_enclosure = 'open'
        }
      }
      return next
    })
  }, [])

  // Simulasyonun varsayilan itkisi motorun en buyuk itkisinin %2'sidir
  // (0,05-0,50 N araligina kenetlenir). Motorun tam itkisi (or. 10 N)
  // kucuk demo govdesini 2-3 s'de takla attiriyordu; %2'lik seyir itkisi
  // hem vekil modelin egitim araliginda (0,05-0,50 N) kalir hem de
  // varsayilan kosuyu kararli tutar. Kullanicinin SimControls'te yaptigi
  // duzenlemeler yalnizca motor itkisi degisince ezilir.
  const [lastMotorThrust, setLastMotorThrust] = useState<number | undefined>(undefined)
  if (spec.itki_max_n !== lastMotorThrust) {
    setLastMotorThrust(spec.itki_max_n)
    const maxThrust = Math.max(0, spec.itki_max_n ?? 10)
    const t = Math.max(0.05, Math.min(0.50, 0.02 * maxThrust))
    setSimCfg((c) => (c.thrust_n === t ? c : { ...c, thrust_n: t }))
  }

  /** Optimize sonucunu mevcut spec'e uygular: geometri + kutle/hidro alanlari
   *  yazilir; kanatcik duzeni ve motor ayarlari korunur (optimizasyon
   *  bunlari degistirmez). */
  const applyOptimize = useCallback((best: Partial<DesignSpec>) => {
    setSpec((s) => {
      const next: DesignSpec = { ...s }
      const keys: (keyof DesignSpec)[] = [
        'L', 'D_max', 'nose_ratio', 'tail_ratio', 'nose_shape',
        'tail_shape', 'base_radius', 'wall_thickness_m',
        'shell_density_kg_m3', 'shell_mass_kg', 'roughness_m',
        'cd_x', 'cd_n', 'rho', 'components',
      ]
      for (const k of keys) {
        const v = best[k]
        if (v !== undefined && v !== null) {
          // eslint-disable-next-line @typescript-eslint/no-explicit-any
          ;(next as any)[k] = v
        }
      }
      next.fins = s.fins
      return next
    })
  }, [])

  const patchSim = useCallback((patch: Partial<SimCfg>) => {
    setSimCfg((c) => ({ ...c, ...patch }))
  }, [])

  const startSim = useCallback(() => {
    simTRef.current = 0
    setFrameIdx(0)
    setPlaying(true)
    setView('sim')
    sim.run(requestSpec, simCfg)
  }, [sim, requestSpec, simCfg])

  const onScrub = (v: number) => {
    if (!sim.result) return
    setPlaying(false)
    simTRef.current = sim.result.t[v]
    setFrameIdx(v)
  }

  const setComp = (i: number, patch: Partial<ComponentItem>) => {
    setSpec((s) => ({
      ...s,
      components: s.components.map((c, j) => (j === i ? { ...c, ...patch } : c)),
    }))
  }

  const setCgO = (i: number, k: 0 | 1 | 2, v: number | null) => {
    setSpec((s) => {
      const c = s.components[i]
      const cur: [number, number, number] = [c.x_m, c.y_m, c.z_m]
      const base: [number, number, number] = c.cg_override_m ?? [...cur]
      const next: [number, number, number] = [...base]
      next[k] = v === null ? cur[k] : v
      const isDefault = next[0] === cur[0] && next[1] === cur[1] && next[2] === cur[2]
      return {
        ...s,
        components: s.components.map((cc, j) => (
          j === i ? { ...cc, cg_override_m: isDefault ? null : next } : cc
        )),
      }
    })
  }

  const addComp = () => {
    setSpec((s) => ({
      ...s,
      components: [
        ...s.components,
        { name: `Eleman ${s.components.length + 1}`, mass_kg: 0.2, x_m: s.L / 2, y_m: 0, z_m: 0 },
      ],
    }))
  }

  const removeComp = (i: number) => {
    setSpec((s) => ({ ...s, components: s.components.filter((_, j) => j !== i) }))
  }

  const doExport = async (kind: 'stl' | 'json') => {
    setExporting(kind)
    setError(null)
    try {
      if (kind === 'stl') await exportStl(requestSpec)
      else await exportProject(requestSpec)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setExporting(null)
    }
  }

  const onStlFile = useCallback(async (file: File) => {
    setImporting(true)
    setError(null)
    try {
      const buf = await file.arrayBuffer()
      const doc = await importStl(buf)
      const [{ STLLoader }, THREE] = await Promise.all([
        import('three/examples/jsm/loaders/STLLoader.js'), import('three'),
      ])
      // goruntuleme geometrisi: ham STL + motor donusumu (oriente + olcekli)
      const geo = new STLLoader().parse(buf)
      const m = doc.transform.matrix
      const rot = new THREE.Matrix4().set(
        m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0,
        0, 0, 0, 1,
      )
      const c = doc.transform.center
      const o = doc.transform.offset
      // Birim sirasi KRITIK: center/offset motor tarafinda scale_f ile
      // carpilmis (metre) gelir; bu yuzden once HAM STL'i olcekle, sonra
      // merkez cikarma + donme + offset uygula. Sonda olcekleme cift
      // olcekleme hatasi yapar (mm STL yanlis konuma/olcege oturur).
      if (doc.scale_f !== 1) geo.scale(doc.scale_f, doc.scale_f, doc.scale_f)
      geo.translate(-c[0], -c[1], -c[2])
      geo.applyMatrix4(rot)
      geo.translate(o[0], o[1], o[2])
      geo.computeVertexNormals()
      geo.computeBoundingSphere()
      setImported({ name: file.name, doc, geo })
      setSpec((s) => {
        // Ilk import'ta parametrik govde degerlerini sakla; "Parametrik
        // gövdeye dön" bu degerleri geri yukler (ust uste importlarda ilk
        // hali korunur).
        if (preImportGeoRef.current === null) {
          preImportGeoRef.current = {
            L: s.L, D_max: s.D_max, nose_ratio: s.nose_ratio,
            tail_ratio: s.tail_ratio, nose_shape: s.nose_shape,
            tail_shape: s.tail_shape, base_radius: s.base_radius,
          }
        }
        return { ...s, ...doc.geometry }
      })
    } catch (e) {
      setError((e as Error).message)
    } finally {
      setImporting(false)
    }
  }, [])

  const clearImport = useCallback(() => {
    setImported(null)
    const prev = preImportGeoRef.current
    preImportGeoRef.current = null
    if (prev) setSpec((s) => ({ ...s, ...prev }))
  }, [])

  const reset = () => {
    setSpec(DEFAULT_SPEC)
    setFinOn(true)
    setFinBase(DEFAULT_FIN)
    setImported(null)
    preImportGeoRef.current = null
  }

  const takeBaseline = () => {
    if (!props) return
    setBaseline({
      label: new Date().toLocaleTimeString('tr-TR'),
      props,
    })
  }

  const dRow = (
    label: string, refV: number, curV: number, unit: string, d: number,
  ) => {
    const delta = curV - refV
    const sign = delta >= 0 ? '+' : '−'
    return (
      <div className="row" key={label}>
        <span>{label}</span>
        <b>
          {fmt(curV, d)}{unit ? ` ${unit}` : ''}{' '}
          <i>({sign}{fmt(Math.abs(delta), d)})</i>
        </b>
      </div>
    )
  }

  const baseMax = Math.max(spec.D_max / 2 - 0.001, 0)
  // Itki sistemi canli hesabi: sabit hizda suruklemeyi yenmek icin gereken itki.
  const itkiMax = spec.itki_max_n ?? 10
  const frontalArea = (Math.PI * spec.D_max ** 2) / 4
  const thrustNeed = 0.5 * spec.rho * spec.cd_x * frontalArea * propTargetSpeed ** 2
  const thrustRec = thrustNeed * 1.8
  const motorInsufficient = itkiMax < thrustNeed
  const g = props?.geometry
  const m = props?.mass
  const h = props?.hydrostatic
  const hd = props?.hydrodynamics
  const a = hd?.added_mass_diag_kg

  const nFrames = sim.result ? sim.result.t.length : 1
  const clock = sim.result
    ? `${sim.result.t[frameIdx].toFixed(2)} / ${sim.result.meta.duration.toFixed(1)} s`
    : '— / — s'

  return (
    <div className={view === 'cfd' ? 'app cfd-view' : 'app'}>
      <header>
        <div className="brand">
          <span className="logo">OpenHydro</span>
          <span className="tag">su altı aracı tasarım stüdyosu</span>
        </div>
        <nav className="viewtabs" aria-label="Çalışma alanları">
          <button
            className={view === 'design' ? 'on' : ''}
            onClick={() => setView('design')}
          >
            Tasarım
          </button>
          <button
            className={view === 'sim' ? 'on' : ''}
            onClick={() => setView('sim')}
          >
            Simülasyon
          </button>
          <button
            className={view === 'compare' ? 'on' : ''}
            onClick={() => setView('compare')}
          >
            Karşılaştırma
          </button>
          <button
            className={view === 'analyze' ? 'on' : ''}
            onClick={() => setView('analyze')}
          >
            Analiz
          </button>
          <button
            className={view === 'cfd' ? 'on' : ''}
            onClick={() => setView('cfd')}
          >
            CFD
          </button>
          <button
            className={view === 'ml' ? 'on' : ''}
            onClick={() => setView('ml')}
          >
            Makine Öğrenmesi
          </button>
        </nav>
        <div className="actions">
          <button className="ghost" onClick={reset}>Sıfırla</button>
          <button
            className="ghost"
            disabled={importing}
            title="Harici CAD/STL dosyasını gövde olarak yükle (eşdeğer dönel gövdeye uyarlanır)"
            onClick={() => stlInputRef.current?.click()}
          >
            {importing ? 'Yükleniyor…' : 'STL yükle'}
          </button>
          <input
            ref={stlInputRef}
            type="file"
            accept=".stl,model/stl"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) void onStlFile(f)
              e.target.value = ''
            }}
          />
          <button
            className="ghost"
            disabled={exporting !== null}
            onClick={() => doExport('json')}
          >
            {exporting === 'json' ? 'Hazırlanıyor…' : 'Proje JSON'}
          </button>
          <button
            className="primary"
            disabled={exporting !== null}
            title="Gövde + kanatçıklar tek dosyada (CFD/3B baskı)"
            onClick={() => doExport('stl')}
          >
            {exporting === 'stl' ? 'Hazırlanıyor…' : 'STL indir'}
          </button>
        </div>
      </header>

      {error && <div className="error-bar">{error}</div>}

      {imported && (
        <div className="stl-bar">
          <span>
            <b>STL gövde:</b> {imported.name} —{' '}
            {imported.doc.stats.n_triangles.toLocaleString('tr-TR')} üçgen,
            hacim {fmt(imported.doc.stats.volume_m3, 5)} m³,
            profil uyumu RMS %{fmt(imported.doc.fit.r_rms_rel * 100, 1)},
            hacim sapması %{fmt(Math.abs(imported.doc.fit.volume_err_pct), 1)}
            {imported.doc.scale_f !== 1
              ? ` (birim otomatik ölçeklendi ×${imported.doc.scale_f})`
              : ''}
            {imported.doc.transform.flipped
              ? ' · burun ucu ters bulundu, gövde döndürüldü'
              : ''}
            {!imported.doc.stats.closed
              ? ' · UYARI: kapalı kabuk değil (hacim yaklaşık)'
              : ''}
            {' '}— tüm hesaplar eşdeğer dönel gövde üzerinden çalışır
          </span>
          <button className="ghost" onClick={clearImport}>
            Parametrik gövdeye dön
          </button>
        </div>
      )}

      <aside className="panel left">
        {view === 'ml' ? (
          <section className="ml-side-panel">
            <span className="eyebrow">PİLOT EĞİTİM TASARIMI</span>
            <h2>Model nasıl öğreniyor?</h2>
            <ol>
              <li>Parametrik geometri ve görev girdileri hazırlanır.</li>
              <li>Python 6-DOF modeli her koşul için kısa hareket özeti üretir.</li>
              <li>Bir gövdenin tüm koşulları dışarıda tutularak yeni geometriye genelleme sınanır.</li>
              <li>ExtraTrees; Ridge ve medyan tabanıyla aynı katlamalarda kıyaslanır.</li>
            </ol>
            <div className="ml-side-note"><b>Sonraki bilimsel kapı</b><br />Tam montaj fizik parametreleri kapanınca veri uzayı genişletilir. Kabul edilmiş çok ağlı CFD noktaları ayrı etiket kaynağı olarak eklenir; düşük sadakatli hareket etiketleriyle karıştırılmaz.</div>
            <div className="ml-side-note muted"><b>Yorumlama kuralı</b><br />Yüksek R², simülatör etiketlerinin taklit başarısını gösterir. Etiket üreten fizik modelinin doğruluğunu tek başına kanıtlamaz.</div>
          </section>
        ) : view === 'analyze' ? (
          <AnalyzeControls
            spec={spec}
            form={anl.form}
            onPatch={anl.patch}
            status={anl.status}
            error={anl.error}
            onRun={() => void anl.run(requestSpec, simCfg)}
          />
        ) : view === 'compare' ? (
          <>
            <CompareControls
              info={cmp.info}
              status={cmp.status}
              error={cmp.error}
              busy={cmp.status === 'busy'}
              onLoadFile={(f) => { upd.clear(); void cmp.loadFile(f) }}
              onSample={() => { upd.clear(); void cmp.loadSample() }}
              onClear={() => {
                cmp.clear()
                upd.clear()
              }}
              onRun={() => {
                upd.clear()
                void cmp.run(requestSpec, simCfg)
              }}
            />
            <UpdateControls
              params={upd.params}
              onToggle={upd.toggle}
              method={upd.method}
              onMethodChange={upd.setMethod}
              holdout={upd.holdout}
              onLoadHoldout={upd.loadHoldout}
              onClearHoldout={upd.clearHoldout}
              status={upd.status}
              error={upd.error}
              disabled={!cmp.csvText}
              onRun={() => void upd.run(requestSpec, simCfg, cmp.csvText)}
            />
          </>
        ) : view === 'sim' ? (
          <SimControls
            spec={requestSpec}
            cfg={simCfg}
            onPatch={patchSim}
            status={sim.status}
            phase={sim.phase}
            error={sim.error}
            onRun={startSim}
            onCancel={sim.cancel}
          />
        ) : (
          <>
            <section className="mission-card">
              <div className="mission-card-top">
                <div>
                  <span className="eyebrow">SSG-01 · REFERANS GÖREV</span>
                  <h1>Sığ su gözlem aracı</h1>
                </div>
                <span className="status-pill ok">parametrik</span>
              </div>
              <p>0–30 m görev zarfında düz ilerleme, dalma–yükselme ve kontrol yüzeyleriyle dönüş için tasarlanan referans konfigürasyon.</p>
              <div className="mission-facts">
                <span><b>0,60–1,00</b> m toplam araç boyu</span>
                <span><b>0,12–0,16</b> m çap</span>
                <span><b>0,30–1,20</b> m/s</span>
              </div>
            </section>
            <section>
              <h2>SSG-01 başlangıç tasarımı</h2>
              <div className="featured-design-card">
                <div className="featured-design-copy">
                  <div className="preset-card-head"><b>Sığ su gözlem konfigürasyonu</b><span className="preset-cat">ANA MODEL</span></div>
                  <p>0,750 m referans gövde · 0,145 m çap · 0,60 m/s nominal hız · pervane itki modeli</p>
                  <button className="primary wide" onClick={reset}>SSG-01 varsayılanına dön</button>
                </div>
              </div>
              <details className="legacy-presets">
                <summary>Karşılaştırma arketiplerini göster</summary>
              <div className="preset-grid">
                {presets.length === 0 && (
                  <div className="muted">yükleniyor…</div>
                )}
                {presets.map((p) => (
                  <div className="preset-card" key={p.name}>
                    <PresetThumb thumb={p.thumbnail} />
                    <div className="preset-card-head">
                      <b>{p.label}</b>
                      {p.category && <span className="preset-cat">{p.category}</span>}
                    </div>
                    <small>{p.description ?? p.hint}</small>
                    {(p.target_speed_m_s != null || p.recommended_thrust_n != null) && (
                      <div className="preset-spec">
                        {p.target_speed_m_s != null && (
                          <span>hedef {fmt(p.target_speed_m_s, 2)} m/s</span>
                        )}
                        {p.recommended_thrust_n != null && (
                          <span>öneri {fmt(p.recommended_thrust_n, 2)} N</span>
                        )}
                      </div>
                    )}
                    <button
                      className="primary wide"
                      disabled={presetBusy !== null}
                      title={p.hint}
                      onClick={() => void loadPreset(p.name)}
                    >
                      {presetBusy === p.name ? 'Yükleniyor…' : 'Uygula'}
                    </button>
                  </div>
                ))}
              </div>
              <button
                className="primary wide"
                disabled={balanceBusy || presetBusy !== null}
                title="Nötr balast + tam boyuna trim (CGx=CBx)"
                onClick={() => void balanceDesign()}
                style={{ marginTop: 8 }}
              >
                {balanceBusy ? 'Dengeleniyor…' : '⚖ Dengele (balast + trim)'}
              </button>
              </details>
            </section>

            <section>
              <h2>Gövde profili</h2>
              {BODY_SLIDERS.map((s) => (
                <SliderSatır
                  key={s.key}
                  def={s}
                  value={s.key === 'base_radius' ? Math.min(spec.base_radius, baseMax) : spec[s.key]}
                  max={s.key === 'base_radius' ? baseMax : undefined}
                  onChange={(v) => setField(s.key, v)}
                />
              ))}
            </section>

            <section>
              <h2>Kabuk Malzemesi</h2>
              <p className="hint" style={{ marginTop: 0 }}>
                (3B baskı ile üretilebilir — duvar kalınlığı ve malzeme
                yoğunluğu baskı parametreleridir.)
              </p>
              {SHELL_SLIDERS.map((s) => (
                <SliderSatır
                  key={s.key}
                  def={s}
                  value={spec[s.key]}
                  onChange={(v) => setField(s.key, v)}
                />
              ))}
            </section>

            <section>
              <h2>İç elemanlar</h2>
              <div className="comp-table">
                {spec.components.map((c, i) => (
                  <div className="comp-row" key={i}>
                    <input
                      className="comp-name"
                      value={c.name}
                      onChange={(e) => setComp(i, { name: e.target.value })}
                    />
                    <label className="mini">
                      <span>kg</span>
                      <NumField
                        value={c.mass_kg}
                        step={0.05}
                        min={0}
                        onCommit={(v) => {
                          if (v !== null) setComp(i, { mass_kg: v })
                        }}
                      />
                    </label>
                    <label className="mini">
                      <span>x m</span>
                      <NumField
                        value={c.x_m}
                        step={0.01}
                        onCommit={(v) => {
                          if (v !== null) setComp(i, { x_m: v })
                        }}
                      />
                    </label>
                    <label className="mini">
                      <span>z m</span>
                      <NumField
                        value={c.z_m}
                        step={0.005}
                        onCommit={(v) => {
                          if (v !== null) setComp(i, { z_m: v })
                        }}
                      />
                    </label>
                    <button className="icon" title="Sil" onClick={() => removeComp(i)}>
                      ×
                    </button>
                    <label className="mini comp-mat">
                      <span>malzeme</span>
                      <select
                        value={c.material ?? 'generic'}
                        onChange={(e) => setComp(i, { material: e.target.value })}
                      >
                        {MATERIALS.map((mm) => (
                          <option key={mm} value={mm}>{mm}</option>
                        ))}
                      </select>
                    </label>
                    <label className="mini">
                      <span>kg* (override)</span>
                      <NumField
                        value={c.mass_override_kg ?? null}
                        emptyMeansNull
                        min={0}
                        step={0.05}
                        placeholder="oto"
                        onCommit={(v) => setComp(i, { mass_override_kg: v })}
                      />
                    </label>
                    <label className="mini comp-cg">
                      <span>CG* x,y,z (override)</span>
                      <div className="cg-3">
                        {([0, 1, 2] as const).map((k) => (
                          <NumField
                            key={k}
                            value={c.cg_override_m?.[k] ?? null}
                            emptyMeansNull
                            step={0.005}
                            placeholder={['x', 'y', 'z'][k]}
                            onCommit={(v) => setCgO(i, k, v)}
                          />
                        ))}
                        <button
                          className="icon"
                          title="Override temizle"
                          onClick={() => setComp(i, { cg_override_m: null })}
                        >
                          ×
                        </button>
                      </div>
                    </label>
                  </div>
                ))}
              </div>
              <button className="ghost wide" onClick={addComp}>+ Eleman ekle</button>
            </section>

            <section>
              <h2>Kuyruk kanatçıkları</h2>
              <label className="toggle">
                <input
                  type="checkbox"
                  checked={finOn}
                  onChange={(e) => setFinOn(e.target.checked)}
                />
                <span>4 kanatçık (90° aralıkla)</span>
              </label>
              {finOn && (
                <>
                  <Slider label="Kanat açıklığı (küçükse araç döner!)" value={finBase.span_m} min={0.01} max={0.2}
                    step={0.005} decimals={3} unit="m"
                    onChange={(v) => setFinBase((f) => ({ ...f, span_m: v }))} />
                  <Slider label="Kesit (kordon)" value={finBase.chord_m} min={0.01} max={0.25}
                    step={0.005} decimals={3} unit="m"
                    onChange={(v) => setFinBase((f) => ({ ...f, chord_m: v }))} />
                  <Slider label="Uç/kök oranı (0 = üçgen, 1 = dikdörtgen)" value={finBase.taper}
                    min={0} max={1} step={0.05} decimals={2} unit="boyutsuz"
                    onChange={(v) => setFinBase((f) => ({ ...f, taper: v }))} />
                  <Slider label="Geri süpürme (pozitif = kuyruğa doğru)" value={finBase.sweep_deg}
                    min={-45} max={45} step={5} decimals={0} unit="°"
                    onChange={(v) => setFinBase((f) => ({ ...f, sweep_deg: v }))} />
                  <Slider label="Eksenel konum (CB'den, - = kuyruk)" value={finBase.x_m} min={-0.6} max={0.3}
                    step={0.01} decimals={2} unit="m"
                    onChange={(v) => setFinBase((f) => ({ ...f, x_m: v }))} />
                  <Slider label="Fin orta düzleminin eksenden uzaklığı (h)" value={finBase.h_m} min={0}
                    max={spec.D_max / 2} step={0.005} decimals={3} unit="m"
                    onChange={(v) => setFinBase((f) => ({ ...f, h_m: v }))} />
                  <Slider label="Levha kalınlığı" value={finBase.thickness_m} min={0.001} max={0.01}
                    step={0.0005} decimals={4} unit="m"
                    onChange={(v) => setFinBase((f) => ({ ...f, thickness_m: v }))} />
                  <label className="mini">
                    <span>CLα (1/rad; boş = yaklaşık model)</span>
                    <NumField value={finBase.cl_alpha ?? null} min={0.000001} step={0.1}
                      onCommit={(v) => setFinBase((f) => ({ ...f, cl_alpha: v }))} />
                  </label>
                  <p className="hint">Katsayı girmek harici kalibrasyon sayılmaz. Finin gövde içinde kalan alanı mevcut kuvvet modelinde ayrıca düzeltilmemiştir.</p>
                </>
              )}
            </section>

            <section>
              <h2>İTKİ SİSTEMİ (PROPÜLZYON)</h2>
              <div className="field">
                <span>Motor tipi</span>
                <select
                  value={spec.motor_tipi ?? 'suzulme'}
                  onChange={(e) => setMotor({ motor_tipi: e.target.value })}
                >
                  {MOTOR_TYPES.map((mt) => (
                    <option key={mt.key} value={mt.key}>
                      {mt.label} — {mt.hint}
                    </option>
                  ))}
                </select>
              </div>
              <SliderSatır
                def={{ key: 'cd_x', label: 'En büyük itki', min: 0, max: 50, step: 0.5, decimals: 1, unit: 'N' }}
                value={itkiMax}
                onChange={(v) => setMotor({ itki_max_n: v })}
              />
              <SliderSatır
                def={{ key: 'cd_x', label: 'Motor gücü', min: 0, max: 500, step: 5, decimals: 0, unit: 'W' }}
                value={spec.motor_guc_w ?? 50}
                onChange={(v) => setMotor({ motor_guc_w: v })}
              />
              <SliderSatır
                def={{ key: 'cd_x', label: 'Motor verimi (η)', min: 0.2, max: 0.9, step: 0.01, decimals: 2, unit: 'boyutsuz' }}
                value={spec.motor_verim ?? 0.55}
                onChange={(v) => setMotor({ motor_verim: v })}
              />
              <SliderSatır
                def={{ key: 'cd_x', label: 'Batarya kapasitesi', min: 0, max: 500, step: 5, decimals: 0, unit: 'Wh' }}
                value={spec.batarya_wh ?? 90}
                onChange={(v) => setMotor({ batarya_wh: v })}
              />
              {motorHasPropeller(spec.motor_tipi) && (
                <div className="propeller-inputs">
                  <SliderSatır
                    def={{ key: 'cd_x', label: 'Pervane çapı', min: 0.02, max: 0.14, step: 0.001, decimals: 3, unit: 'm' }}
                    value={spec.propeller_diameter_m ?? 0.075}
                    onChange={(v) => setMotor({ propeller_diameter_m: v })}
                  />
                  <SliderSatır
                    def={{ key: 'cd_x', label: 'Pervane göbek çapı', min: 0.008, max: 0.06, step: 0.001, decimals: 3, unit: 'm' }}
                    value={spec.propeller_hub_diameter_m ?? 0.024}
                    onChange={(v) => setMotor({ propeller_hub_diameter_m: v })}
                  />
                  <SliderSatır
                    def={{ key: 'cd_x', label: 'Pervane hatvesi', min: 0.01, max: 0.16, step: 0.001, decimals: 3, unit: 'm' }}
                    value={spec.propeller_pitch_m ?? 0.060}
                    onChange={(v) => setMotor({ propeller_pitch_m: v })}
                  />
                  <SliderSatır
                    def={{ key: 'cd_x', label: 'Motor azami devri', min: 500, max: 12000, step: 100, decimals: 0, unit: 'rpm' }}
                    value={spec.motor_max_rpm ?? 3600}
                    onChange={(v) => setMotor({ motor_max_rpm: v })}
                  />
                  <SliderSatır
                    def={{ key: 'cd_x', label: 'Motor azami torku', min: 0.01, max: 5, step: 0.01, decimals: 2, unit: 'N·m' }}
                    value={spec.motor_max_torque_nm ?? 0.25}
                    onChange={(v) => setMotor({ motor_max_torque_nm: v })}
                  />
                  <label className="mini">
                    <span>Kanat sayısı</span>
                    <NumField
                      value={spec.propeller_blades ?? 3}
                      step={1}
                      min={2}
                      max={8}
                      onCommit={(v) => { if (v !== null) setMotor({ propeller_blades: Math.round(v) }) }}
                    />
                  </label>
                  <p className="hint">Bu değerler CAD/STL ön modeline aktarılır. Dönen pervane akışı için ayrıca MRF/actuator-disk CFD gerekir.</p>
                  <label className="mini">
                    <span>Pervane dönüş işareti (gövde +x ekseni)</span>
                    <select value={spec.propeller_rotation_direction ?? 1}
                      onChange={(e) => setMotor({ propeller_rotation_direction: Number(e.target.value) as -1 | 1 })}>
                      <option value={1}>+1</option>
                      <option value={-1}>−1</option>
                    </select>
                  </label>
                </div>
              )}

              {motorHasPropeller(spec.motor_tipi) && (
                <div className="field">
                  <span>Pervane çevresi</span>
                  <select value={spec.propeller_enclosure ?? 'open'} onChange={(e) => setMotor({ propeller_enclosure: e.target.value })}>
                    <option value="open">Açık pervane</option>
                    <option value="guard">Koruyucu kafes</option>
                    <option value="duct">Hidrodinamik duct/nozul</option>
                  </select>
                </div>
              )}
              {motorHasPropeller(spec.motor_tipi) && spec.propeller_enclosure === 'guard' && (
                <div className="propeller-inputs">
                  <SliderSatır def={{ key: 'cd_x', label: 'Kafes eksenel uzunluğu', min: 0.03, max: 0.18, step: 0.005, decimals: 3, unit: 'm' }} value={spec.propeller_guard_axial_length_m ?? 0.080} onChange={(v) => setMotor({ propeller_guard_axial_length_m: v })} />
                  <SliderSatır def={{ key: 'cd_x', label: 'Kafes radyal açıklığı', min: 0.003, max: 0.03, step: 0.001, decimals: 3, unit: 'm' }} value={spec.propeller_guard_radial_clearance_m ?? 0.010} onChange={(v) => setMotor({ propeller_guard_radial_clearance_m: v })} />
                  <SliderSatır def={{ key: 'cd_x', label: 'Kafes çubuk yarıçapı', min: 0.001, max: 0.01, step: 0.0005, decimals: 4, unit: 'm' }} value={spec.propeller_guard_rod_radius_m ?? 0.003} onChange={(v) => setMotor({ propeller_guard_rod_radius_m: v })} />
                </div>
              )}
              {motorHasPropeller(spec.motor_tipi) && spec.propeller_enclosure === 'duct' && (
                <div className="propeller-inputs">
                  <SliderSatır def={{ key: 'cd_x', label: 'Duct uzunluğu', min: 0.01, max: 0.12, step: 0.001, decimals: 3, unit: 'm' }} value={spec.propeller_duct_length_m ?? 0.045} onChange={(v) => setMotor({ propeller_duct_length_m: v })} />
                  <SliderSatır def={{ key: 'cd_x', label: 'Duct çıkış oranı', min: 1, max: 1.25, step: 0.01, decimals: 2, unit: '×' }} value={spec.propeller_duct_exit_ratio ?? 1.05} onChange={(v) => setMotor({ propeller_duct_exit_ratio: v })} />
                </div>
              )}
              <div className={`motor-card${motorInsufficient ? ' bad' : ''}`}>
                <div className="field-label" style={{ margin: '0 0 6px' }}>
                  Canlı itki hesabı (hedef hız)
                </div>
                <label className="mini">
                  <span>Hedef hız (m/s)</span>
                  <NumField
                    value={propTargetSpeed}
                    step={0.1}
                    min={0.05}
                    max={10}
                    onCommit={(v) => { if (v !== null) setPropTargetSpeed(v) }}
                  />
                </label>
                <div className="row">
                  <span>Cd eksenel</span>
                  <b>{fmt(spec.cd_x, 2)}</b>
                </div>
                <div className="row">
                  <span>Ön alan A = πD²/4</span>
                  <b>{fmt(frontalArea, 5)} m²</b>
                </div>
                <div className="row">
                  <span>Su yoğunluğu ρ</span>
                  <b>{fmt(spec.rho, 0)} kg/m³</b>
                </div>
                <div className="row">
                  <span>Gereken itki F = ½ρCdAv²</span>
                  <b>{fmt(thrustNeed, 2)} N</b>
                </div>
                <div className="row row-warn">
                  <span>Önerilen motor min itki (×1.8)</span>
                  <b>{fmt(thrustRec, 2)} N</b>
                </div>
                <div className={`row ${motorInsufficient ? 'row-bad' : 'row-ok'}`}>
                  <span>Motor en büyük itkisi</span>
                  <b>{fmt(itkiMax, 2)} N — {motorInsufficient ? 'yetersiz' : 'yeterli'}</b>
                </div>
                {motorInsufficient && (
                  <p className="opt-err" style={{ margin: '8px 0 0' }}>
                    Motor yetersiz, hedef hız ulaşılamaz (en büyük itki &lt;
                    gereken itki).
                  </p>
                )}
                <p className="hint">
                  Bu değer simülasyonun varsayılan itkisine aktarılır
                  (Simülasyon sekmesinde değiştirilebilir).
                </p>
              </div>
            </section>

            <section>
              <h2>Sürükleme ve sıvı</h2>
              {HYDRO_SLIDERS.map((s) => (
                <SliderSatır
                  key={s.key}
                  def={s}
                  value={spec[s.key]}
                  onChange={(v) => setField(s.key, v)}
                />
              ))}
            </section>

            <section>
              <h2>Optimizasyon</h2>
              <p className="hint" style={{ marginTop: 0 }}>
                Amaç fonksiyonunu ve hangi parametrelerin değişebileceğini
                seçin; motor sürükleme/kütle/GM/Munk ölçütlerine göre en iyi
                tasarımı arar (önce/sonra karşılaştırmalı).
              </p>
              <button
                className="primary wide"
                onClick={() => setOptOpen(true)}
              >
                ⚙️ Optimize Et
              </button>
            </section>

            {optOpen && <OptimizeDialog
              open={optOpen}
              spec={requestSpec}
              onClose={() => setOptOpen(false)}
              onApply={applyOptimize}
            />}
          </>
        )}
      </aside>

      {view === 'design' ? (
        <main className="stage design-stage">
          <div className="design-canvas-head">
            <div>
              <span className="eyebrow">Tasarım / Geometri</span>
              <h2>{imported ? 'İçe aktarılan gövde' : 'Parametrik gövde'}</h2>
              <p>{imported ? 'Görünüm STL yüzeyidir. Hesaplarda eşdeğer dönel gövde kullanılır.' : 'Burun, gövde ve kuyruğu düzenleyin. Merkez işaretleri konumlarını gövde üzerinde gösterir.'}</p>
            </div>
          </div>
          <Suspense fallback={<p role="status">3B görünüm yükleniyor…</p>}><BodyViewer
            profile={profile}
            properties={props}
            fins={requestSpec.fins}
            components={requestSpec.components}
            spec={requestSpec}
            importedGeo={imported?.geo ?? null}
          /></Suspense>
          <div className="legend">
            <span><i className="dot cg" /> CG (ağırlık merkezi)</span>
            <span><i className="dot cb" /> CB (kaldırma merkezi)</span>
            <span><i className="dot cp" /> CP (basınç merkezi)</span>
          </div>
          <div className="design-canvas-footer">
            <span><b>Gövde boyu</b> {fmt(requestSpec.L, 3)} m</span>
            <span><b>En büyük çap</b> {fmt(requestSpec.D_max, 3)} m</span>
            <span><b>Kanatçık</b> {requestSpec.fins.length} adet</span>
          </div>
        </main>
      ) : view === 'compare' ? (
        <main className="stage sim compare">
          <Suspense fallback={<p role="status">Karşılaştırma grafikleri yükleniyor…</p>}><CompareCharts result={cmp.result} update={upd.result} /></Suspense>
        </main>
      ) : view === 'analyze' ? (
        <main className="stage sim analyze">
          <Suspense fallback={<p role="status">Tarama grafikleri yükleniyor…</p>}><AnalyzeStage result={anl.result} input={anl.input}/></Suspense>
        </main>
      ) : view === 'cfd' ? (
        <main className="stage sim cfd">
          <Suspense fallback={<p role="status">CFD araçları yükleniyor…</p>}><CfdTab spec={requestSpec} /></Suspense>
        </main>
      ) : view === 'ml' ? (
        <main className="stage sim ml-stage">
          <Suspense fallback={<p role="status">Makine öğrenmesi sonuçları yükleniyor…</p>}><MlPilotStage /></Suspense>
        </main>
      ) : (
        <main className="stage sim">
          <div className="viewport">
            <Suspense fallback={<p role="status">3B görünüm yükleniyor…</p>}><BodyViewer
              profile={profile}
              properties={props}
              pose={pose}
              trajectory={trajectory}
              fins={requestSpec.fins}
              components={requestSpec.components}
              spec={requestSpec}
              simMode
            /></Suspense>
            <div className="legend">
              <span><i className="dot cb" /> İz</span>
              <span>z = 0 su yüzeyi</span>
            </div>
            <Playhead result={sim.result} idx={frameIdx} />
          </div>
          <div className="transport">
            <button
              className="icon play"
              disabled={!sim.result}
              title={playing ? 'Duraklat' : 'Oynat'}
              onClick={() => setPlaying((p) => !p)}
            >
              {playing ? '⏸' : '▶'}
            </button>
            <input
              className="scrub"
              type="range"
              min={0}
              max={nFrames - 1}
              value={frameIdx}
              disabled={!sim.result}
              onChange={(e) => onScrub(Number(e.target.value))}
            />
            <span className="clock">{clock}</span>
            <div className="seg">
              {[0.5, 1, 2].map((s) => (
                <button
                  key={s}
                  className={speed === s ? 'on' : ''}
                  onClick={() => setSpeed(s)}
                >
                  {s}×
                </button>
              ))}
            </div>
          </div>
          {sim.result ? (
            <Suspense fallback={<p role="status">Simülasyon grafikleri yükleniyor…</p>}><SimCharts result={sim.result} /></Suspense>
          ) : (
            <div className="charts-empty">
              {sim.status === 'connecting' || sim.status === 'running'
                ? 'Simülasyon çalıştırılıyor…'
                : 'Sonuç yok — sol panelden simülasyonu başlat'}
            </div>
          )}
        </main>
      )}

      <aside className="panel right">
        {view === 'analyze' ? (
          <AnalyzeSummary result={anl.result} />
        ) : view === 'compare' ? (
          <CompareMetrics result={cmp.result} update={upd.result} />
        ) : view === 'sim' ? (
          <SimSummary result={sim.result} />
        ) : (
          <>
            {!props && <div className="loading">Hesaplanıyor…</div>}
            {props && (
              <>
                <section>
                  <h2>Geometri</h2>
                  <Row label="Hacim" value={`${fmt(g?.volume_m3, 5)} m³`} />
                  <Row label="Islak alan" value={`${fmt(g?.wetted_area_m2, 4)} m²`} />
                  <Row label="L / D" value={fmt(g?.ld_ratio, 2)} />
                  <Row label="En büyük çap" value={`${fmt(g?.max_diameter_m, 3)} m`} />
                  <Row label="CB (x)" value={`${fmt(g?.cb_x_m, 3)} m`} />
                </section>
                <section>
                  <h2>Kütle</h2>
                  <Row label="Toplam kütle" value={`${fmt(m?.mass_kg, 3)} kg`} />
                  <Row label="Kabuk" value={`${fmt(m?.shell_mass_kg, 3)} kg`} />
                  <Row label="Finler (tahmini)" value={`${fmt(m?.fin_mass_kg, 3)} kg`} />
                  <Row label="Nötr kütle (ρV)" value={`${fmt(m?.neutral_mass_kg, 3)} kg`} />
                  <Row label="CG (x, z)" value={`${fmt(m?.cg_m[0], 3)}, ${fmt(m?.cg_m[2], 3)} m`} />
                  <Row label="Ixx / Iyy" value={`${fmt(m?.inertia_diag_kg_m2[0], 4)} / ${fmt(m?.inertia_diag_kg_m2[1], 4)}`} />
                  {m?.model_scope?.warning_tr && (
                    <p className="hint" role="note">
                      Kütle modeli geçici: {m.model_scope.warning_tr}
                    </p>
                  )}
                  {!!m?.fins_excluded_unknown_density && (
                    <p className="hint" role="note">
                      Malzeme yoğunluğu tanımlanmayan {m.fins_excluded_unknown_density} fin kütle/atalet hesabına eklenmedi.
                    </p>
                  )}
                </section>
                <section>
                  <h2>Hidrostatik <TermHelp term="Hidrostatik"/></h2>
                  <Row label="Ağırlık W" value={`${fmt(h?.weight_n, 1)} N`} />
                  <Row label="Kaldırma B" value={`${fmt(h?.buoyancy_n, 1)} N`} />
                  <Row label="Net B − W" value={`${fmt(h?.net_force_n, 1)} N`} />
                  <Row label="Denge payı" value={fmt(h?.equilibrium_margin, 4)} />
                  <Row
                    label="GM (tam batık)"
                    value={`${fmt(h?.gm_submerged_m, 4)} m — ${h?.gm_stable ? 'kararlı' : 'kararsız'}`}
                    badge={h?.gm_stable ? 'ok' : 'bad'}
                  />
                  <Row label="Su çekimi (yüzeyde)" value={h?.draft_m != null ? `${fmt(h.draft_m, 4)} m` : 'Yüzme dengesi bulunamadı'} />
                </section>
                <section>
                  <h2>Hidrodinamik <TermHelp term="Hidrodinamik"/></h2>
                  <Row label="A11 (eksenel)" value={`${fmt(a?.[0], 3)} kg`} />
                  <Row label="A22 (çapraz)" value={`${fmt(a?.[1], 3)} kg`} />
                  <Row label="A55 (yunuslama)" value={`${fmt(a?.[4], 4)} kg·m²`} />
                  <Row label="Munk (A33 − A11)" value={`${fmt(hd?.munk_kg, 2)} kg`} />
                </section>
                {props.propulsion && (
                  <section>
                    <h2>Pervane / motor çalışma noktası</h2>
                    <Row label="Pervane çapı" value={`${fmt(props.propulsion.diameter_m, 3)} m`} />
                    <Row label="Hatve / kanat" value={`${fmt(props.propulsion.pitch_m, 3)} m / ${props.propulsion.blades}`} />
                    <Row label="Azami devir" value={`${fmt(props.propulsion.max_rpm, 0)} rpm`} />
                    <Row label="Tahmini tam gaz itki" value={`${fmt(props.propulsion.full_throttle.thrust_n, 2)} N`} />
                    <Row label="İlerleme oranı J" value={fmt(props.propulsion.full_throttle.advance_ratio, 3)} />
                    <Row label="Elektrik gücü" value={`${fmt(props.propulsion.full_throttle.power_w, 1)} W`} />
                    <p className="hint">Bu değerler düşük sadakatli ön haritadır; üretici pervane eğrisi veya dönen CFD sonucu değildir.</p>
                  </section>
                )}
                <section>
                  <h2>Stabilite (CP kalibresi)</h2>
                  <Row
                    label="CP yunuslama (x)"
                    value={props.stability?.xcp_pitch_m != null ? `${fmt(props.stability.xcp_pitch_m, 3)} m` : '—'}
                  />
                  <Row
                    label="Kalibre yunuslama"
                    value={caliberText(props.stability?.caliber_pitch)}
                    badge={caliberBadge(props.stability?.caliber_pitch)}
                  />
                  <Row
                    label="Kalibre sapma"
                    value={caliberText(props.stability?.caliber_yaw)}
                    badge={caliberBadge(props.stability?.caliber_yaw)}
                  />
                  <p className="hint">CP (turuncu) kuyrukta + kalibre &gt; 1 ise kendi kendine düzelir.</p>
                </section>
                <section>
                  <h2>Önce / sonra</h2>
                  {baseline && m && h && g ? (
                    <>
                      <div className="row">
                        <span>Referans</span>
                        <b>{baseline.label}</b>
                      </div>
                      {dRow('Kütle', baseline.props.mass.mass_kg, m.mass_kg, 'kg', 3)}
                      {dRow('GM (batık)', baseline.props.hydrostatic.gm_submerged_m, h.gm_submerged_m, 'm', 4)}
                      {dRow('Denge payı', baseline.props.hydrostatic.equilibrium_margin, h.equilibrium_margin, '', 4)}
                      {dRow('B − W', baseline.props.hydrostatic.net_force_n, h.net_force_n, 'N', 1)}
                      {dRow('L / D', baseline.props.geometry.ld_ratio, g.ld_ratio, '', 2)}
                    </>
                  ) : (
                    <p className="hint">
                      Mevcut tasarımı referans alıp değiştirdikten sonra kütle,
                      GM ve denge payı değişimlerini (parantez) görün.
                    </p>
                  )}
                  <div className="btn-row">
                    <button className="ghost" disabled={!props} onClick={takeBaseline}>
                      Mevcutu referans al
                    </button>
                    {baseline && (
                      <button className="ghost" onClick={() => setBaseline(null)}>
                        Temizle
                      </button>
                    )}
                  </div>
                </section>
              </>
            )}
          </>
        )}
      </aside>
    </div>
  )
}

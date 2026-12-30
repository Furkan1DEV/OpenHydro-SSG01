import { useEffect, useMemo, useRef, useState } from 'react'
import type { Layout } from 'plotly.js'
import { mountPlot } from './plotRuntime'
import SeriesPlot from './SeriesPlot'
import type { PlotTrace } from './SeriesPlot'
import { Slider, NumField } from './widgets'

const ACCENT = '#49b6d9'
const BL_COLOR = 'rgba(240, 163, 94, 0.85)'
const GRID_COLOR = 'rgba(96, 140, 190, 0.45)'

/* =====================================================================
   Backend sözleşmesi (CFD mesh uçları)
   POST /api/cfd/mesh          → MeshResponse
   POST /api/cfd/export-su2    → binary .su2
   POST /api/cfd/run           → CfdResponse (mesh alanları opsiyonel)
   ===================================================================== */

interface CfdSummary {
  cd_total: number
  cd_friction: number
  cd_form: number
  cd_base: number
  sep_x_m: number | null
  sep_percent: number | null
  u_max_ms: number
  re_length: number
  ld_ratio?: number
  frontal_area_m2?: number
  wetted_area_m2?: number
  solve_time_s?: number
  /** Opsiyonel mesh bilgisi (backend yeni sürümünde dönebilir). */
  mesh_cells?: number | MeshCellsLike
  y_plus?: number | { estimate?: number }
}

interface MeshCellsLike {
  total?: number
  body?: number
  bl?: number
  field?: number
}

interface CfdField {
  x: number[]
  z: number[]
  speed: (number | null)[][]
  cp: (number | null)[][]
  streamlines?: { x: number[]; z: number[] }[]
  body_profile?: { x_m: number[]; r_m: number[] }
}

interface CfdResponse {
  ok: boolean
  summary: CfdSummary
  cp: { x_m: number[]; cp: number[]; r_m?: number[] }
  ue: { x_m: number[]; ue_ratio: number[]; ue_ms?: number[] }
  cf: { x_m: number[]; cf: number[]; regime?: number[] }
  field: CfdField | null
  notes: string[]
}

interface CustomFvResponse {
  ok: boolean
  solver: string
  summary: {
    cd_total: number
    cd_skin: number
    cd_pressure: number
    cd_base: number
    drag_n: number
    re_length: number
    n_cells: number
    transition_re: number
    fv_residual: number
    normal_bc_defect_rel: number
    thin_layer_screen: { delta_star_over_radius_limit: number; first_index: number | null; first_s_m: number | null }
    separation_screen?: { first_index: number | null; first_s_m: number | null }
    solve_time_s: number
  }
  profile?: {
    s_m: number[]
    cp: number[]
    cf: number[]
    theta_m: number[]
    thin_layer_local_ok: boolean[]
    regime: number[]
  } | null
  notes: string[]
}

interface MeshCells {
  total: number
  body: number
  bl: number
  field: number
}

interface MeshQuality {
  min_orthogonality_deg: number
  mean_orthogonality_deg: number
  max_aspect_ratio: number
  max_growth_ratio: number
  max_skewness: number
  min_cell_area_m2: number
  max_cell_area_m2: number
}

interface MeshYPlus {
  estimate: number
  u_tau_ms: number
  first_layer_m: number
  re_length: number
}

/** 2B meridyen önizleme: her çizgi i için (x_lines[i][j], r_lines[i][j]). */
interface MeshPreviewGeom {
  x_lines: number[][]
  r_lines: number[][]
  bl_x_lines: number[][]
  bl_r_lines: number[][]
  body: { x_m: number[]; r_m: number[] }
}

interface MeshResponse {
  ok: boolean
  cells: MeshCells
  quality: MeshQuality
  y_plus: MeshYPlus
  preview: MeshPreviewGeom
  warnings: string[]
  params: { effective: Record<string, unknown> }
}

/* =====================================================================
   SU2 RANS sözleşmesi
   GET  /api/cfd/su2/info              → Su2Info
   POST /api/cfd/su2/run               → Su2Job (queued)
   GET  /api/cfd/su2/jobs/{job_id}     → Su2Job
   POST /api/cfd/su2/jobs/{id}/cancel  → { ok, status }
   ===================================================================== */

interface Su2Defaults {
  turbulence_model?: string
  iterations?: number
  cfl?: number
  muscl?: boolean
  cfl_adapt?: boolean
  conv_residual?: number
  threads?: number
}

interface Su2Validation {
  case?: string
  su2_cd?: number
  openfoam_cd?: number
  difference_pct?: number
  note?: string
  generic_mesh?: {
    cells?: number
    n_normal?: number
    bl_layers?: number
    bl_growth?: number
    edge_sharpness?: number
    cd?: number
    difference_pct?: number
    note?: string
  }
}

interface Su2Info {
  ok?: boolean
  available: boolean
  version?: string
  executable?: string
  threads_default?: number
  threads_max?: number
  models?: string[]
  defaults?: Su2Defaults
  validation?: Su2Validation
  install_hint?: string
  message?: string
}

interface Su2History {
  iter?: (number | null)[]
  rms_p?: (number | null)[]
  rms_u?: (number | null)[]
  rms_k?: (number | null)[]
  rms_w?: (number | null)[]
  cd?: (number | null)[]
}

interface Su2CpCurve {
  x_m?: number[]
  r_m?: number[]
  cp?: number[]
}

interface Su2Result {
  cd?: number
  cd_last?: number
  drag_n?: number
  converged?: boolean
  cd_stable?: boolean
  cd_cv?: number | null
  final_rms_p?: number
  iterations_done?: number
  runtime_s?: number
  mesh_cells?: number
  y_plus_max?: number
  cp?: Su2CpCurve
  cf?: { x_m?: number[]; cf?: number[] }
  surface_points?: number
}

interface Su2JobMesh {
  cells?: MeshCells
  quality?: MeshQuality
  y_plus?: MeshYPlus
  warnings?: string[]
}

type Su2Status = 'queued' | 'running' | 'converged' | 'completed' | 'failed' | 'cancelled'

interface Su2Job {
  ok?: boolean
  job_id: string
  status: Su2Status
  progress?: number
  iterations_done?: number
  iterations_target?: number
  elapsed_s?: number
  eta_s?: number
  history?: Su2History
  result?: Su2Result | null
  warnings?: string[]
  error?: string | null
  log_tail?: string[]
  /** Backend SU2 config metnini (string) döndürür; eski sürümlerde nesne olabilir. */
  config?: unknown
  mesh?: Su2JobMesh
}

type SolverMode = 'panel' | 'custom' | 'su2'

function isSu2Terminal(st: Su2Status | undefined): boolean {
  return st === 'converged' || st === 'completed' || st === 'failed' || st === 'cancelled'
}

function su2StatusLabel(st: Su2Status | undefined): string {
  switch (st) {
    case 'queued': return 'Sırada'
    case 'running': return 'Çalışıyor'
    case 'converged': return 'Yakınsadı'
    case 'completed': return 'Tamamlandı'
    case 'failed': return 'Başarısız'
    case 'cancelled': return 'İptal edildi'
    default: return 'Hazır'
  }
}

function su2StatusTone(st: Su2Status | undefined): string {
  if (st === 'converged' || st === 'completed') return 'ok'
  if (st === 'failed') return 'bad'
  if (st === 'cancelled') return 'warn'
  return 'run'
}

/** İş config'i nesne olarak dönerse türbülans modelini okur (backend metin döndürür). */
function jobTurbulenceModel(job: Su2Job | null): string | null {
  const c = job?.config
  if (!c || typeof c !== 'object') return null
  const v = (c as { turbulence_model?: unknown }).turbulence_model
  return typeof v === 'string' && v ? v : null
}

/** Saniyeyi okunur süreye çevirir (s / dk / sa). */
function fmtDuration(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec) || sec < 0) return '—'
  if (sec < 60) return `${sec.toFixed(0)} s`
  const m = sec / 60
  if (m < 60) return `${m.toFixed(1)} dk`
  const h = Math.floor(m / 60)
  return `${h} sa ${Math.round(m - h * 60)} dk`
}

/** Artık grafiği için yakınsama verisi: pozitifse log10, negatifse zaten log10. */
function logSeries(
  name: string,
  iter: (number | null)[] | undefined,
  vals: (number | null)[] | undefined,
  color: string,
): PlotTrace | null {
  if (!iter?.length || !vals?.length) return null
  const x: number[] = []
  const y: number[] = []
  const n = Math.min(iter.length, vals.length)
  for (let i = 0; i < n; i++) {
    const it = iter[i]
    const v = vals[i]
    if (typeof it !== 'number' || typeof v !== 'number') continue
    if (!Number.isFinite(it) || !Number.isFinite(v)) continue
    const lv = v > 0 ? Math.log10(v) : v
    if (!Number.isFinite(lv)) continue
    x.push(it)
    y.push(lv)
  }
  if (!y.length) return null
  return {
    x, y, type: 'scatter', mode: 'lines', name,
    line: { color, width: 2 },
    hovertemplate: `iter=%{x}<br>${name}=%{y:.3f}<extra></extra>`,
  }
}

/** NaN/sonsuz Cd değerlerini atarak canlı Cd izi üretir. */
function cdSeries(
  iter: (number | null)[] | undefined,
  vals: (number | null)[] | undefined,
): PlotTrace | null {
  if (!iter?.length || !vals?.length) return null
  const x: number[] = []
  const y: number[] = []
  const n = Math.min(iter.length, vals.length)
  for (let i = 0; i < n; i++) {
    const it = iter[i]
    const v = vals[i]
    if (typeof it !== 'number' || typeof v !== 'number') continue
    if (!Number.isFinite(it) || !Number.isFinite(v) || v <= 0) continue
    x.push(it)
    y.push(v)
  }
  if (!y.length) return null
  return {
    x, y, type: 'scatter', mode: 'lines', name: 'Cd (SU2)',
    line: { color: ACCENT, width: 2 },
    hovertemplate: 'iter=%{x}<br>Cd=%{y:.5f}<extra></extra>',
  }
}

/* =====================================================================
   Mesh ayar durumu ve hazır kalite preset'leri
   ===================================================================== */

interface MeshParams {
  /** Gövde üstü yerel yüz boyutu (mm). */
  localFaceMm: number
  /** Eksenel hücre sayısı; null → yerel yüz boyutundan türetilir. */
  nBodyCells: number | null
  /** Alan çözünürlüğü: radyal hücre (n_normal). */
  nNormal: number
  /** Sınır tabaka katman sayısı. */
  blLayers: number
  /** Katmanlı yapı büyüme oranı. */
  blGrowth: number
  /** İlk katman kalınlığı (µm). */
  firstLayerUm: number
  /** Kenar keskinliği: burun/kuyruk kümeleme (0–1). */
  edgeSharpness: number
  /** Uzak alan boyu (×L). */
  farfieldL: number
}

type PresetKey = 'kaba' | 'orta' | 'ince' | 'ozel'
type PresetMeshKey = 'kaba' | 'orta' | 'ince'

const PRESETS: Record<PresetMeshKey, { label: string; localFaceMm: number; nNormal: number; blLayers: number; firstLayerUm: number; note: string }> = {
  kaba: { label: 'Kaba', localFaceMm: 8, nNormal: 45, blLayers: 8, firstLayerUm: 80, note: '8 mm · 45 · 8' },
  orta: { label: 'Orta', localFaceMm: 5, nNormal: 70, blLayers: 12, firstLayerUm: 40, note: '5 mm · 70 · 12' },
  ince: { label: 'İnce', localFaceMm: 2.5, nNormal: 110, blLayers: 18, firstLayerUm: 20, note: '2.5 mm · 110 · 18' },
}

const PRESET_ORDER: PresetKey[] = ['kaba', 'orta', 'ince', 'ozel']

const DEFAULT_MESH: MeshParams = {
  localFaceMm: 5,
  nBodyCells: null,
  nNormal: 70,
  blLayers: 12,
  blGrowth: 1.2,
  firstLayerUm: 40,
  edgeSharpness: 0.5,
  farfieldL: 5,
}

function presetMatches(m: MeshParams, k: PresetMeshKey): boolean {
  const p = PRESETS[k]
  return m.localFaceMm === p.localFaceMm
    && m.nNormal === p.nNormal
    && m.blLayers === p.blLayers
    && m.firstLayerUm === p.firstLayerUm
}

/** Yerel yüz boyutundan eksenel hücre tahmini (L / yerel boyut). */
function autoBodyCells(specLen: number, localFaceMm: number): number {
  const lf = Math.max(localFaceMm, 0.05) / 1000
  const n = Math.round((Number.isFinite(specLen) && specLen > 0 ? specLen : 1) / lf)
  return Math.min(4000, Math.max(8, n))
}

const EFFECTIVE_LABELS: Record<string, string> = {
  n_body_cells: 'Eksenel hücre (n_body_cells)',
  n_normal: 'Radyal hücre (n_normal)',
  bl_layers: 'BL katman sayısı',
  first_layer_m: 'İlk katman (m)',
  bl_growth: 'Büyüme oranı',
  local_face_size_m: 'Yerel yüz boyutu (m)',
  edge_sharpness: 'Kenar keskinliği',
  farfield_L: 'Uzak alan (×L)',
  total_cells: 'Toplam hücre',
  cells_total: 'Toplam hücre',
  n_cells_total: 'Toplam hücre',
}

const BASE_LAYOUT: Partial<Layout> = {
  paper_bgcolor: 'rgba(0,0,0,0)',
  plot_bgcolor: '#0d1523',
  font: { color: '#8b9bb4', size: 11.5, family: "'Segoe UI', system-ui, sans-serif" },
  margin: { l: 56, r: 16, t: 16, b: 42 },
  showlegend: false,
  xaxis: {
    gridcolor: '#1c2941', zerolinecolor: '#26374f',
    tickfont: { color: '#8b9bb4' },
  },
  yaxis: {
    gridcolor: '#1c2941', zerolinecolor: '#26374f',
    tickfont: { color: '#8b9bb4' },
  },
}

/* =====================================================================
   Yardımcılar (saf fonksiyonlar)
   ===================================================================== */

/** Plotly'yi dogrudan cizen kucuk sarmalayici (contour/3B icin). */
function PlotlyBox({
  traces, layout, height,
}: { traces: unknown[]; layout: Record<string, unknown>; height: number }) {
  const ref = useRef<HTMLDivElement>(null)
  const [plotError, setPlotError] = useState<string | null>(null)
  useEffect(() => {
    const el = ref.current
    if (!el) return
    const merged = { ...BASE_LAYOUT, ...layout, height }
    return mountPlot(el, traces, merged, {
      displaylogo: false, responsive: true,
      modeBarButtonsToRemove: ['lasso2d', 'select2d'],
    }, setPlotError)
  }, [traces, layout, height])
  return <>{plotError && <p role="alert">{plotError}</p>}<div ref={ref} style={{ width: '100%', height }} /></>
}

function Card({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="cfd-card">
      <span className="cfd-card-label">{label} <TermHelp term={label}/></span>
      <b className="cfd-card-value">{value}</b>
      {sub ? <span className="cfd-card-sub">{sub}</span> : null}
    </div>
  )
}

type QState = 'ok' | 'warn' | 'bad' | 'info'

function QualityCard({
  label, value, sub, state,
}: { label: string; value: string; sub?: string; state: QState }) {
  return (
    <div className={`cfd-q cfd-q-${state}`}>
      <span className="cfd-q-label">{label}</span>
      <b className="cfd-q-value">{value}</b>
      {sub ? <span className="cfd-q-sub">{sub}</span> : null}
    </div>
  )
}

function fmt(v: number | null | undefined, digits = 4): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  return v.toFixed(digits)
}

function fmtInt(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  return Math.round(v).toLocaleString('tr-TR')
}

/** Etkin parametre degerlerini okunur bicimde yazar. */
function fmtEffective(v: unknown): string {
  if (typeof v === 'number') {
    if (!Number.isFinite(v)) return '—'
    const a = Math.abs(v)
    if (a === 0) return '0'
    if (a >= 1000) return fmtInt(v)
    if (a >= 1) return v.toFixed(2)
    if (a >= 0.001) return v.toFixed(4)
    return v.toExponential(2)
  }
  if (typeof v === 'boolean') return v ? 'evet' : 'hayır'
  if (typeof v === 'string') return v
  if (v === null || v === undefined) return '—'
  return '—'
}

/** HTTP hata govdesinden Turkce mesaj cikarir (detail ya da duz metin). */
async function readError(res: Response): Promise<string> {
  let txt = ''
  try { txt = await res.text() } catch { txt = '' }
  if (!txt) return `HTTP ${res.status}`
  try {
    const j = JSON.parse(txt) as { detail?: unknown }
    const d = j?.detail
    if (typeof d === 'string' && d) return d
    if (d !== undefined) return JSON.stringify(d).slice(0, 240)
  } catch { /* duz metin */ }
  return txt.slice(0, 240)
}

/** Ayni uzunluktaki x/r cizgi listelerini Plotly icin tek diziye açar. */
function linesToXY(xl: number[][] | undefined, rl: number[][] | undefined) {
  const x: (number | null)[] = []
  const y: (number | null)[] = []
  const n = Math.min(xl?.length ?? 0, rl?.length ?? 0)
  for (let i = 0; i < n; i++) {
    const xa = xl?.[i] ?? []
    const ya = rl?.[i] ?? []
    if (!xa.length || !ya.length) continue
    const m = Math.max(xa.length, ya.length)
    for (let j = 0; j < m; j++) {
      const xv = xa.length === 1 ? xa[0] : xa[j]
      const yv = ya.length === 1 ? ya[0] : ya[j]
      if (typeof xv !== 'number' || typeof yv !== 'number' || !Number.isFinite(xv) || !Number.isFinite(yv)) continue
      x.push(xv)
      y.push(yv)
    }
    x.push(null)
    y.push(null)
  }
  return { x, y }
}

function mirrorR(xy: { x: (number | null)[]; y: (number | null)[] }) {
  return { x: xy.x, y: xy.y.map((v) => (v === null ? null : -v)) }
}

function orthoState(v: number): QState {
  if (!Number.isFinite(v)) return 'info'
  if (v > 20) return 'ok'
  if (v >= 10) return 'warn'
  return 'bad'
}

function aspectState(v: number): QState {
  if (!Number.isFinite(v)) return 'info'
  if (v < 1000) return 'ok'
  if (v < 5000) return 'warn'
  return 'bad'
}

function skewState(v: number): QState {
  if (!Number.isFinite(v)) return 'info'
  if (v < 0.8) return 'ok'
  if (v < 0.95) return 'warn'
  return 'bad'
}

function growthState(v: number): QState {
  if (!Number.isFinite(v)) return 'info'
  if (v <= 1.2) return 'ok'
  if (v <= 1.3) return 'warn'
  return 'bad'
}

function yPlusState(v: number): QState {
  if (!Number.isFinite(v)) return 'info'
  if (v < 5) return 'ok'
  if (v <= 30) return 'warn'
  return 'bad'
}

function yPlusSub(v: number): string {
  if (!Number.isFinite(v)) return 'tahmin yok'
  if (v < 5) return 'duvar çözünürlüğü iyi'
  if (v <= 30) return 'duvar fonksiyonu bölgesi'
  return 'kaba — ilk katmanı inceltin'
}

function summaryCellText(v: number | MeshCellsLike): string {
  if (typeof v === 'number') return fmtInt(v)
  return fmtInt(v?.total)
}

function summaryCellSub(v: number | MeshCellsLike): string | undefined {
  if (typeof v !== 'object' || v === null) return undefined
  const parts: string[] = []
  if (v.body != null) parts.push(`gövde ${fmtInt(v.body)}`)
  if (v.bl != null) parts.push(`BL ${fmtInt(v.bl)}`)
  if (v.field != null) parts.push(`alan ${fmtInt(v.field)}`)
  return parts.length ? parts.join(' · ') : undefined
}

function summaryYPlusText(v: number | { estimate?: number }): string {
  const n = typeof v === 'number' ? v : v?.estimate
  return typeof n === 'number' && Number.isFinite(n) ? n.toFixed(2) : '—'
}

/* =====================================================================
   Bilesen
   ===================================================================== */

interface Props {
  spec: any
}

export default function CfdTab({ spec }: Props) {
  const [uInf, setUInf] = useState(0.6)
  const [panels, setPanels] = useState(160)
  const [transition, setTransition] = useState<number | null>(null)
  const [showField, setShowField] = useState(true)

  const [mesh, setMesh] = useState<MeshParams>(DEFAULT_MESH)
  const [preset, setPreset] = useState<PresetKey>('orta')

  const [meshPreview, setMeshPreview] = useState<MeshResponse | null>(null)
  const [previewSig, setPreviewSig] = useState<string | null>(null)
  const [meshBusy, setMeshBusy] = useState(false)
  const [exportBusy, setExportBusy] = useState(false)
  const [meshError, setMeshError] = useState<string | null>(null)
  const [meshInfo, setMeshInfo] = useState<string | null>(null)

  const [running, setRunning] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [data, setData] = useState<CfdResponse | null>(null)
  const [customRun, setCustomRun] = useState<{ input: string; result: CustomFvResponse } | null>(null)
  const [customBusy, setCustomBusy] = useState(false)
  const [customCells, setCustomCells] = useState(180)
  const customInput = JSON.stringify({ spec, u_inf_m_s: uInf, n_cells: customCells, nu_m2_s: 1.05e-6, transition_re: 5e5, include_profile: true })
  const customData = customRun?.input === customInput ? customRun.result : null
  const [profileKey, setProfileKey] = useState<'cp' | 'cf' | 'theta_m'>('cp')
  const [fieldTab, setFieldTab] = useState<'speed' | 'cp'>('speed')
  const [show3d, setShow3d] = useState(false)

  /* ---- SU2 RANS durumu ---- */

  // Arayuzde tek gorunen cozum yolu: OpenHydro-FV. Eski panel/SU2 kodu
  // arsiv ve uyumluluk icin tutulur; kullanici akisina sunulmaz.
  const [solverMode, setSolverMode] = useState<SolverMode>('custom')
  const [su2Info, setSu2Info] = useState<Su2Info | null>(null)
  const [su2InfoError, setSu2InfoError] = useState<string | null>(null)

  const [su2Model, setSu2Model] = useState('SST')
  const [su2Iterations, setSu2Iterations] = useState(1000)
  const [su2Cfl, setSu2Cfl] = useState(10)
  const [su2Muscl, setSu2Muscl] = useState(true)
  const [su2CflAdapt, setSu2CflAdapt] = useState(true)
  const [su2Conv, setSu2Conv] = useState(-7)
  const [su2Threads, setSu2Threads] = useState(12)
  const [su2RunModel, setSu2RunModel] = useState('SST')

  const [su2Job, setSu2Job] = useState<Su2Job | null>(null)
  const [su2Starting, setSu2Starting] = useState(false)
  const [su2CancelBusy, setSu2CancelBusy] = useState(false)
  const [su2Error, setSu2Error] = useState<string | null>(null)
  const [su2PanelFailed, setSu2PanelFailed] = useState(false)

  const su2PollRef = useRef<number | null>(null)
  const su2PollFailsRef = useRef(0)
  const su2DefaultsRef = useRef(false)
  const su2AutoPanelRef = useRef(false)
  const panelDataRef = useRef<CfdResponse | null>(null)
  const panelBusyRef = useRef(false)

  /* ---- mesh parametreleri ---- */

  function updateMesh(patch: Partial<MeshParams>) {
    const next = { ...mesh, ...patch }
    setMesh(next)
    const match = (['kaba', 'orta', 'ince'] as PresetMeshKey[]).find((k) => presetMatches(next, k))
    setPreset(match ?? 'ozel')
  }

  function applyPreset(key: PresetKey) {
    setMeshError(null)
    setMeshInfo(null)
    setPreset(key)
    if (key === 'ozel') return
    const p = PRESETS[key]
    setMesh((prev) => ({
      ...prev,
      localFaceMm: p.localFaceMm,
      nNormal: p.nNormal,
      blLayers: p.blLayers,
      firstLayerUm: p.firstLayerUm,
    }))
  }

  /** Referans torpedoda SU2-OpenFOAM farki %0.09 veren dogruluk profili.
   *  Sivri kuyrukta 0.8, tabanli govdede 0.7 keskinlik min ortogonalligi korur. */
  function applySu2MeshProfile() {
    const baseR = Number(spec?.base_radius ?? 0)
    const sharp = Number.isFinite(baseR) && baseR > 1e-9 ? 0.7 : 0.8
    setMeshError(null)
    setMesh((prev) => ({
      ...prev,
      nNormal: 90,
      blLayers: 20,
      edgeSharpness: sharp,
    }))
    setPreset('ozel')
    setMeshInfo(
      `SU2 doğruluk mesh profili uygulandı: 90 radyal · 20 BL · ${sharp.toFixed(1)} keskinlik. ` +
      'Mesh önizlemesini yenileyin.',
    )
  }

  const specLen = typeof spec?.L === 'number' ? spec.L : 1
  const autoCells = autoBodyCells(specLen, mesh.localFaceMm)

  /** Mesh istegi govdesi (SU2 indirme ve onizleme ayni parametreleri kullanir). */
  function meshPayload() {
    return {
      spec,
      u_inf_m_s: uInf,
      local_face_size_m: mesh.localFaceMm / 1000,
      n_body_cells: mesh.nBodyCells,
      n_normal: Math.round(mesh.nNormal),
      bl_layers: Math.round(mesh.blLayers),
      bl_growth: mesh.blGrowth,
      first_layer_m: mesh.firstLayerUm * 1e-6,
      edge_sharpness: mesh.edgeSharpness,
      farfield_L: mesh.farfieldL,
    }
  }

  const currentSig = useMemo(() => JSON.stringify({
    spec,
    u: uInf,
    lf: mesh.localFaceMm,
    nbc: mesh.nBodyCells,
    nn: mesh.nNormal,
    bl: mesh.blLayers,
    g: mesh.blGrowth,
    fl: mesh.firstLayerUm,
    es: mesh.edgeSharpness,
    ff: mesh.farfieldL,
  }), [spec, uInf, mesh])

  const stale = meshPreview !== null && previewSig !== null && previewSig !== currentSig

  async function previewMesh() {
    setMeshBusy(true)
    setMeshError(null)
    setMeshInfo(null)
    try {
      const res = await fetch('/api/cfd/mesh', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...meshPayload(), preview_max_lines: 70 }),
      })
      if (!res.ok) {
        throw new Error(`Mesh servisi hata verdi (HTTP ${res.status}): ${await readError(res)}`)
      }
      const json = (await res.json()) as MeshResponse
      if (!json || json.ok === false) throw new Error('Mesh servisi geçersiz yanıt döndü.')
      setMeshPreview(json)
      setPreviewSig(currentSig)
    } catch (e) {
      setMeshError(e instanceof Error ? e.message : String(e))
    } finally {
      setMeshBusy(false)
    }
  }

  async function downloadSu2() {
    setExportBusy(true)
    setMeshError(null)
    setMeshInfo(null)
    try {
      const res = await fetch('/api/cfd/export-su2', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(meshPayload()),
      })
      if (!res.ok) {
        throw new Error(`SU2 dışa aktarma başarısız (HTTP ${res.status}): ${await readError(res)}`)
      }
      const blob = await res.blob()
      if (!blob.size) throw new Error('SU2 dosyası boş döndü.')
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = 'openhydro_mesh.su2'
      document.body.appendChild(a)
      a.click()
      a.remove()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
      setMeshInfo(`SU2 mesh indirildi (${(blob.size / 1024).toFixed(0)} kB).`)
    } catch (e) {
      setMeshError(e instanceof Error ? e.message : String(e))
    } finally {
      setExportBusy(false)
    }
  }

  /* ---- CFD çalıştırma ---- */

  async function runCfd(silent = false): Promise<boolean> {
    setRunning(true)
    if (!silent) setError(null)
    try {
      const res = await fetch('/api/cfd/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          spec,
          u_inf_m_s: uInf,
          n_panels: panels,
          nu_m2_s: 1.05e-6,
          transition_x_m: transition,
          include_field: silent ? false : showField,
          field_resolution: Math.max(10, Math.min(240, Math.round(mesh.nNormal))),
          local_face_size_m: mesh.localFaceMm / 1000,
          n_body_cells: mesh.nBodyCells,
          n_normal: Math.round(mesh.nNormal),
          bl_layers: Math.round(mesh.blLayers),
          bl_growth: mesh.blGrowth,
          first_layer_m: mesh.firstLayerUm * 1e-6,
          edge_sharpness: mesh.edgeSharpness,
        }),
      })
      if (!res.ok) {
        const txt = await res.text()
        throw new Error(`CFD servisi hata verdi (HTTP ${res.status}): ${txt.slice(0, 200)}`)
      }
      const json = (await res.json()) as CfdResponse
      setData(json)
      return true
    } catch (e) {
      if (!silent) setError(e instanceof Error ? e.message : String(e))
      return false
    } finally {
      setRunning(false)
    }
  }

  async function runCustomFv() {
    setCustomBusy(true)
    setCustomRun(null)
    setError(null)
    try {
      const res = await fetch('/api/cfd/custom-fv', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: customInput,
      })
      if (!res.ok) throw new Error(`OpenHydro-FV hata verdi (HTTP ${res.status}): ${(await res.text()).slice(0, 200)}`)
      setCustomRun({ input: customInput, result: await res.json() as CustomFvResponse })
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setCustomBusy(false)
    }
  }

  /* ---- SU2 RANS: bilgi, başlatma, polling, iptal ---- */

  const su2Available = su2Info?.available === true
  const su2ThreadsMax = Math.max(1, Math.round(su2Info?.threads_max ?? 20))

  function stopSu2Polling() {
    if (su2PollRef.current !== null) {
      window.clearInterval(su2PollRef.current)
      su2PollRef.current = null
    }
  }

  async function pollSu2(jobId: string) {
    try {
      const res = await fetch(`/api/cfd/su2/jobs/${encodeURIComponent(jobId)}`)
      if (!res.ok) {
        su2PollFailsRef.current += 1
        if (res.status === 404) {
          stopSu2Polling()
          setSu2Error(`SU2 işi bulunamadı (HTTP 404): ${await readError(res)}`)
          return
        }
        if (su2PollFailsRef.current >= 5) {
          stopSu2Polling()
          setSu2Error(`SU2 durumu alınamıyor (HTTP ${res.status}): ${await readError(res)}`)
        }
        return
      }
      su2PollFailsRef.current = 0
      const job = (await res.json()) as Su2Job
      setSu2Job(job)
      if (isSu2Terminal(job.status)) {
        stopSu2Polling()
        if ((job.status === 'converged' || job.status === 'completed')
          && !panelDataRef.current && !panelBusyRef.current && !su2AutoPanelRef.current) {
          su2AutoPanelRef.current = true
          void runCfd(true).then((ok) => { if (!ok) setSu2PanelFailed(true) })
        }
      }
    } catch (e) {
      su2PollFailsRef.current += 1
      if (su2PollFailsRef.current >= 5) {
        stopSu2Polling()
        setSu2Error(`SU2 servisine ulaşılamadı: ${e instanceof Error ? e.message : String(e)}`)
      }
    }
  }

  async function startSu2() {
    if (!su2Available) {
      setSu2Error("SU2 binary'si bulunamadı — scripts/setup_su2.ps1 ile kurun.")
      return
    }
    setSu2Starting(true)
    setSu2Error(null)
    setSu2Job(null)
    setSu2PanelFailed(false)
    setSu2RunModel(su2Model)
    su2AutoPanelRef.current = false
    su2PollFailsRef.current = 0
    stopSu2Polling()
    try {
      const res = await fetch('/api/cfd/su2/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...meshPayload(),
          turbulence_model: su2Model,
          iterations: Math.max(100, Math.min(5000, Math.round(su2Iterations))),
          cfl: su2Cfl,
          muscl: su2Muscl,
          cfl_adapt: su2CflAdapt,
          conv_residual: su2Conv,
          threads: Math.max(1, Math.min(su2ThreadsMax, Math.round(su2Threads))),
          preview_max_lines: 8,
        }),
      })
      if (!res.ok) {
        const msg = await readError(res)
        if (res.status === 409) {
          setSu2Error(`Zaten çalışan bir SU2 işi var — bitmesini bekleyin ya da iptal edin. (${msg})`)
        } else if (res.status === 503) {
          setSu2Error(`SU2 çözücüsü kullanılamıyor: ${msg}`)
        } else {
          setSu2Error(`SU2 başlatılamadı (HTTP ${res.status}): ${msg}`)
        }
        return
      }
      const job = (await res.json()) as Su2Job
      setSu2Job(job)
      if (isSu2Terminal(job.status)) {
        if ((job.status === 'converged' || job.status === 'completed')
          && !panelDataRef.current && !panelBusyRef.current && !su2AutoPanelRef.current) {
          su2AutoPanelRef.current = true
          void runCfd(true).then((ok) => { if (!ok) setSu2PanelFailed(true) })
        }
        return
      }
      su2PollRef.current = window.setInterval(() => { void pollSu2(job.job_id) }, 1000)
      void pollSu2(job.job_id)
    } catch (e) {
      setSu2Error(`SU2 servisine ulaşılamadı: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSu2Starting(false)
    }
  }

  async function cancelSu2() {
    const id = su2Job?.job_id
    if (!id) return
    setSu2CancelBusy(true)
    setSu2Error(null)
    try {
      const res = await fetch(`/api/cfd/su2/jobs/${encodeURIComponent(id)}/cancel`, { method: 'POST' })
      if (!res.ok) throw new Error(await readError(res))
      stopSu2Polling()
      setSu2Job((prev) => (prev ? { ...prev, status: 'cancelled' } : prev))
    } catch (e) {
      setSu2Error(`SU2 işi iptal edilemedi: ${e instanceof Error ? e.message : String(e)}`)
    } finally {
      setSu2CancelBusy(false)
    }
  }

  function clearSu2Job() {
    stopSu2Polling()
    setSu2Job(null)
    setSu2Error(null)
    setSu2PanelFailed(false)
    su2AutoPanelRef.current = false
  }

  /* SU2 bilgisi: mount'ta bir kez, hata → kullanılamaz kabul et. */
  useEffect(() => {
    let alive = true
    void (async () => {
      try {
        const res = await fetch('/api/cfd/su2/info')
        if (!res.ok) throw new Error(`HTTP ${res.status} — ${await readError(res)}`)
        const info = (await res.json()) as Su2Info
        if (!alive) return
        setSu2Info(info)
        setSu2InfoError(null)
        if (info.available) {
          // SU2 arayuzden kaldirildi; durumu yalnizca arsiv tanisi olarak oku.
          if (!su2DefaultsRef.current) {
            su2DefaultsRef.current = true
            const d = info.defaults ?? {}
            const maxThreads = Math.max(1, Math.round(info.threads_max ?? 20))
            if (typeof d.turbulence_model === 'string' && d.turbulence_model) setSu2Model(d.turbulence_model)
            if (typeof d.iterations === 'number' && Number.isFinite(d.iterations)) setSu2Iterations(Math.round(d.iterations))
            if (typeof d.cfl === 'number' && Number.isFinite(d.cfl)) setSu2Cfl(d.cfl)
            if (typeof d.muscl === 'boolean') setSu2Muscl(d.muscl)
            if (typeof d.cfl_adapt === 'boolean') setSu2CflAdapt(d.cfl_adapt)
            if (typeof d.conv_residual === 'number' && Number.isFinite(d.conv_residual)) setSu2Conv(d.conv_residual)
            const defThreads = typeof d.threads === 'number' && Number.isFinite(d.threads)
              ? d.threads
              : (typeof info.threads_default === 'number' && Number.isFinite(info.threads_default)
                ? info.threads_default
                : 12)
            setSu2Threads(Math.max(1, Math.min(maxThreads, Math.round(defThreads))))
          }
        } else {
          setSolverMode('panel')
          setSu2InfoError(info.message ?? "SU2 binary'si bulunamadı.")
        }
      } catch (e) {
        if (!alive) return
        setSu2Info({ ok: false, available: false })
        setSolverMode('panel')
        setSu2InfoError(`SU2 durumu sorgulanamadı: ${e instanceof Error ? e.message : String(e)}`)
      }
    })()
    return () => { alive = false }
  }, [])

  /* Unmount'ta polling'i kapat. */
  useEffect(() => () => { stopSu2Polling() }, [])

  /* Panel verisinin son halini polling kapanışlarından okumak için. */
  useEffect(() => {
    panelDataRef.current = data
    panelBusyRef.current = running
  }, [data, running])

  /* ---- grafikler ---- */

  const cpTraces = useMemo<PlotTrace[]>(() => {
    if (!data) return []
    return [{
      x: data.cp.x_m, y: data.cp.cp, type: 'scatter', mode: 'lines',
      name: 'Cp', line: { color: ACCENT, width: 2 },
      hovertemplate: 'x=%{x:.3f} m<br>Cp=%{y:.3f}<extra></extra>',
    }]
  }, [data])

  const cfTraces = useMemo<PlotTrace[]>(() => {
    if (!data) return []
    return [{
      x: data.cf.x_m, y: data.cf.cf, type: 'scatter', mode: 'lines',
      name: 'Cf', line: { color: '#f0a35e', width: 2 },
      hovertemplate: 'x=%{x:.3f} m<br>Cf=%{y:.5f}<extra></extra>',
    }]
  }, [data])

  const cpLayout = useMemo<Partial<Layout>>(() => ({
    xaxis: { title: { text: 'x (m)', font: { size: 11 } } },
    yaxis: { title: { text: 'Cp', font: { size: 11 } } },
    margin: { l: 56, r: 16, t: 10, b: 40 },
  }), [])

  const cfLayout = useMemo<Partial<Layout>>(() => ({
    xaxis: { title: { text: 'x (m)', font: { size: 11 } } },
    yaxis: { title: { text: 'Cf', font: { size: 11 } } },
    margin: { l: 56, r: 16, t: 10, b: 40 },
  }), [])

  /* ---- mesh önizleme grafiği (2B meridyen kesiti) ---- */

  const meshTraces = useMemo<unknown[]>(() => {
    const p = meshPreview?.preview
    if (!p) return []
    const traces: unknown[] = []

    const grid = linesToXY(p.x_lines, p.r_lines)
    if (grid.x.length) {
      traces.push({
        x: grid.x, y: grid.y, type: 'scatter', mode: 'lines',
        line: { color: GRID_COLOR, width: 0.7 },
        name: 'ızgara', showlegend: false, hoverinfo: 'skip',
      })
      const gm = mirrorR(grid)
      traces.push({
        x: gm.x, y: gm.y, type: 'scatter', mode: 'lines',
        line: { color: GRID_COLOR, width: 0.7 },
        name: 'ızgara', showlegend: false, hoverinfo: 'skip',
      })
    }

    const bl = linesToXY(p.bl_x_lines, p.bl_r_lines)
    if (bl.x.length) {
      traces.push({
        x: bl.x, y: bl.y, type: 'scatter', mode: 'lines',
        line: { color: BL_COLOR, width: 1 },
        name: 'sınır tabaka', showlegend: false, hoverinfo: 'skip',
      })
      const bm = mirrorR(bl)
      traces.push({
        x: bm.x, y: bm.y, type: 'scatter', mode: 'lines',
        line: { color: BL_COLOR, width: 1 },
        name: 'sınır tabaka', showlegend: false, hoverinfo: 'skip',
      })
    }

    const bx = p.body?.x_m
    const br = p.body?.r_m
    if (bx?.length && br?.length && bx.length === br.length) {
      const neg = br.map((r) => -r)
      traces.push(
        {
          x: bx, y: br, type: 'scatter', mode: 'lines',
          line: { color: ACCENT, width: 2.6 },
          name: 'gövde', showlegend: false, hoverinfo: 'skip',
        },
        {
          x: bx, y: neg, type: 'scatter', mode: 'lines',
          line: { color: ACCENT, width: 2.6 },
          name: 'gövde', showlegend: false, hoverinfo: 'skip',
        },
      )
    }
    return traces
  }, [meshPreview])

  const meshLayout = useMemo<Record<string, unknown>>(() => ({
    xaxis: {
      title: { text: 'x (m)', font: { size: 11 } },
      constrain: 'domain', gridcolor: '#1c2941', zerolinecolor: '#26374f',
      tickfont: { color: '#8b9bb4' },
    },
    yaxis: {
      title: { text: 'r (m)', font: { size: 11 } },
      scaleanchor: 'x', scaleratio: 1, constrain: 'domain',
      gridcolor: '#1c2941', zerolinecolor: '#26374f',
      tickfont: { color: '#8b9bb4' },
    },
    margin: { l: 52, r: 14, t: 8, b: 38 },
    showlegend: false,
  }), [])

  const fieldTraces = useMemo<unknown[]>(() => {
    const f = data?.field
    if (!f) return []
    const matrix = fieldTab === 'speed' ? f.speed : f.cp
    const traces: unknown[] = [{
      type: 'contour',
      x: f.x, y: f.z, z: matrix,
      colorscale: fieldTab === 'speed' ? 'Viridis' : 'RdBu',
      connectgaps: false,
      colorbar: {
        title: { text: fieldTab === 'speed' ? '|V| (m/s)' : 'Cp', font: { size: 11 } },
        thickness: 12, len: 0.85,
        tickfont: { color: '#8b9bb4' },
      },
      hovertemplate: fieldTab === 'speed'
        ? 'x=%{x:.3f}<br>r=%{y:.3f}<br>|V|=%{z:.3f}<extra></extra>'
        : 'x=%{x:.3f}<br>r=%{y:.3f}<br>Cp=%{z:.3f}<extra></extra>',
    }]
    if (f.body_profile) {
      const { x_m, r_m } = f.body_profile
      const minus = r_m.map((r) => -r)
      traces.push(
        { x: x_m, y: r_m, type: 'scatter', mode: 'lines', name: 'gövde',
          line: { color: '#dce6f2', width: 1.4 }, showlegend: false, hoverinfo: 'skip' },
        { x: x_m, y: minus, type: 'scatter', mode: 'lines', name: 'gövde',
          line: { color: '#dce6f2', width: 1.4 }, showlegend: false, hoverinfo: 'skip' },
      )
    }
    for (const s of f.streamlines ?? []) {
      traces.push({
        x: s.x, y: s.z, type: 'scatter', mode: 'lines',
        line: { color: 'rgba(255,255,255,0.35)', width: 1 },
        showlegend: false, hoverinfo: 'skip',
      })
    }
    return traces
  }, [data, fieldTab])

  const fieldLayout = useMemo<Record<string, unknown>>(() => ({
    xaxis: { title: { text: 'x (m)', font: { size: 11 } } },
    yaxis: { title: { text: 'r (m)', font: { size: 11 } } },
    margin: { l: 56, r: 12, t: 10, b: 40 },
  }), [])

  const surfaceTraces = useMemo<unknown[]>(() => {
    if (!data) return []
    const xs = data.cp.x_m
    const cps = data.cp.cp
    const rs = data.cp.r_m ?? xs.map(() => 0)
    const nt = 48
    const th = Array.from({ length: nt + 1 }, (_, k) => (2 * Math.PI * k) / nt)
    const X = xs.map((x) => th.map(() => x))
    const Y = xs.map((_, i) => th.map((t) => rs[i] * Math.cos(t)))
    const Z = xs.map((_, i) => th.map((t) => rs[i] * Math.sin(t)))
    const C = xs.map((_, i) => th.map(() => cps[i]))
    return [{
      type: 'surface', x: X, y: Y, z: Z, surfacecolor: C,
      colorscale: 'RdBu', cmin: -1, cmax: 1,
      colorbar: {
        title: { text: 'Cp', font: { size: 11 } }, thickness: 12, len: 0.75,
        tickfont: { color: '#8b9bb4' },
      },
      hovertemplate: 'x=%{x:.3f} m<br>Cp=%{surfacecolor:.3f}<extra></extra>',
    }]
  }, [data])

  const surfaceLayout = useMemo<Record<string, unknown>>(() => ({
    margin: { l: 0, r: 0, t: 0, b: 0 },
    scene: {
      bgcolor: 'rgba(0,0,0,0)',
      aspectmode: 'data',
      xaxis: { title: { text: 'x (m)', font: { size: 10 } }, color: '#8b9bb4', gridcolor: '#1c2941' },
      yaxis: { title: { text: 'y', font: { size: 10 } }, color: '#8b9bb4', gridcolor: '#1c2941' },
      zaxis: { title: { text: 'z', font: { size: 10 } }, color: '#8b9bb4', gridcolor: '#1c2941' },
      camera: { eye: { x: 1.4, y: -1.6, z: 0.9 } },
    },
  }), [])

  /* ---- sonuç özeti değerleri ---- */

  const s = data?.summary
  const q = meshPreview?.quality
  const yb = meshPreview?.y_plus
  const cells = meshPreview?.cells

  const effectiveRows = useMemo(() => {
    const eff = meshPreview?.params?.effective
    if (!eff || typeof eff !== 'object') return []
    return Object.entries(eff)
      .filter(([, v]) => v === null || typeof v === 'string' || typeof v === 'boolean' || typeof v === 'number')
      .slice(0, 16)
  }, [meshPreview])

  const presetLabel = preset === 'ozel' ? 'Özel' : PRESETS[preset].label

  /* ---- SU2 türetilmiş değerler ---- */

  const su2Models = su2Info?.models?.length ? su2Info.models : ['SST', 'SA']
  const su2JobStatus = su2Job?.status
  const su2Busy = su2Starting || su2JobStatus === 'queued' || su2JobStatus === 'running'
  const su2Running = su2JobStatus === 'queued' || su2JobStatus === 'running'
  const su2Result = su2Job?.result ?? null
  const su2Pct = (() => {
    const p = su2Job?.progress
    if (typeof p !== 'number' || !Number.isFinite(p)) return 0
    const v = p <= 1 ? p * 100 : p
    return Math.max(0, Math.min(100, v))
  })()
  const su2CellsTotal = su2Job?.mesh?.cells?.total ?? su2Result?.mesh_cells ?? meshPreview?.cells?.total ?? null
  const su2EtaS = su2CellsTotal && su2CellsTotal > 0
    ? (su2CellsTotal * Math.max(1, Math.round(su2Iterations))) / 700000
    : null
  const su2LogTail = (su2Job?.log_tail ?? []).slice(-5)
  const panelCd = typeof s?.cd_total === 'number' && Number.isFinite(s.cd_total) ? s.cd_total : null
  const su2Cd = typeof su2Result?.cd === 'number' && Number.isFinite(su2Result.cd) ? su2Result.cd : null
  const panelDiff = su2Cd !== null && panelCd && panelCd > 0 ? ((su2Cd - panelCd) / panelCd) * 100 : null
  const validation = su2Info?.validation
  const su2VersionText = su2Info?.version ? `SU2 ${su2Info.version}` : 'SU2'

  const su2RmsTraces = useMemo<PlotTrace[]>(() => {
    const h = su2Job?.history
    if (!h) return []
    return [
      logSeries('rmsP', h.iter, h.rms_p, ACCENT),
      logSeries('rmsU', h.iter, h.rms_u, '#f0a35e'),
      logSeries('rmsK', h.iter, h.rms_k, '#3fb950'),
    ].filter((t): t is PlotTrace => t !== null)
  }, [su2Job])

  const su2CdTraces = useMemo<PlotTrace[]>(() => {
    const h = su2Job?.history
    if (!h) return []
    const t = cdSeries(h.iter, h.cd)
    return t ? [t] : []
  }, [su2Job])

  const su2RmsLayout = useMemo<Partial<Layout>>(() => ({
    xaxis: { title: { text: 'iterasyon', font: { size: 11 } } },
    yaxis: { title: { text: 'log10(rms)', font: { size: 11 } } },
    margin: { l: 56, r: 16, t: 10, b: 40 },
  }), [])

  const su2CdLayout = useMemo<Partial<Layout>>(() => ({
    xaxis: { title: { text: 'iterasyon', font: { size: 11 } } },
    yaxis: { title: { text: 'Cd', font: { size: 11 } } },
    margin: { l: 56, r: 16, t: 10, b: 40 },
  }), [])

  const su2CpTraces = useMemo<PlotTrace[]>(() => {
    const traces: PlotTrace[] = []
    const cp = su2Result?.cp
    if (cp?.cp?.length) {
      traces.push({
        x: cp.x_m ?? cp.cp.map((_, i) => i),
        y: cp.cp, type: 'scatter', mode: 'lines',
        name: 'SU2 RANS (k-ω SST)',
        line: { color: ACCENT, width: 2.6 },
        hovertemplate: 'x=%{x:.3f} m<br>Cp=%{y:.3f}<extra></extra>',
      })
    }
    const pc = data?.cp
    if (pc?.cp?.length) {
      traces.push({
        x: pc.x_m, y: pc.cp, type: 'scatter', mode: 'lines',
        name: 'Panel',
        line: { color: '#f0a35e', width: 1.8, dash: 'dash' },
        hovertemplate: 'x=%{x:.3f} m<br>Cp=%{y:.3f}<extra></extra>',
      })
    }
    return traces
  }, [su2Result, data])

  const su2CpLayout = useMemo<Partial<Layout>>(() => ({
    xaxis: { title: { text: 'x (m)', font: { size: 11 } } },
    yaxis: { title: { text: 'Cp', font: { size: 11 } } },
    margin: { l: 56, r: 16, t: 10, b: 40 },
  }), [])

  return (
    <section className="cfd">
      <h3>Sualtı Aracı CFD — mesh kurulumu, panel çözücü ve SU2 RANS</h3>
      <p className="hint">
        Gövde meshini OpenFOAM/SU2 tarzı parametrelerle kurun (yerel yüz boyutu,
        sınır tabaka katmanları, büyüme oranı, kenar keskinliği), kalite metriklerini
        ve y+ tahminini görün; hazır olduğunda binary SU2 meshini indirin, panel
        yöntemiyle saniyeler içinde ya da gerçek SU2 RANS çözücüsüyle dakikalar
        içinde Cp/Cf/Cd çözümü alın.
      </p>
      <h3 className="project-cfd-heading">SSG-01 CFD — OpenHydro-FV</h3>
      <p className="hint project-cfd-intro">
        Akış hızını ve meridyen çözünürlüğünü seçin; gövde sürüklemesini, yüzey basıncını ve sınır tabakası profilini inceleyin.
      </p>

      {/* ============ ÇÖZÜCÜ MODU ============ */}
      <div className="cfd-solver-switch">
        <button
          type="button"
          className={`cfd-solver-card${solverMode === 'panel' ? ' on' : ''}`}
          onClick={() => setSolverMode('panel')}
        >
          <span className="cfd-solver-card-head">
            <b className="cfd-solver-name">Hızlı Panel</b>
            <span className="cfd-solver-badge">saniyeler</span>
          </span>
          <span className="cfd-solver-desc">
            Tasarım döngüsü için potansiyel akış + sınır tabaka; anında Cd/Cp/Cf.
          </span>
        </button>
        <button
          type="button"
          className={`cfd-solver-card${solverMode === 'custom' ? ' on' : ''}`}
          onClick={() => setSolverMode('custom')}
        >
          <span className="cfd-solver-card-head">
            <b className="cfd-solver-name">OpenHydro-FV</b>
            <span className="cfd-solver-badge ok">kendi çözücümüz</span>
          </span>
          <span className="cfd-solver-desc">
            Panel dış akışı üzerinde bağımsız sonlu hacim momentum-integral çözümü; denetlenebilir araştırma modu.
          </span>
        </button>
        <button
          type="button"
          className={`cfd-solver-card${solverMode === 'su2' ? ' on' : ''}`}
          onClick={() => setSolverMode('su2')}
          disabled={!su2Available}
          title={su2Available
            ? 'Gerçek SU2 RANS çözücüsü (INC_RANS, k-ω SST, eksenel-simetrik)'
            : "SU2 binary'si bulunamadı — scripts/setup_su2.ps1 ile kurun"}
        >
          <span className="cfd-solver-card-head">
            <b className="cfd-solver-name">SU2 RANS</b>
            {su2Available ? (
              <span className="cfd-solver-badge ok">{su2Info?.version ?? '—'} hazır</span>
            ) : (
              <span className="cfd-solver-badge off">
                {su2Info === null ? 'denetleniyor…' : 'SU2 bulunamadı'}
              </span>
            )}
          </span>
          <span className="cfd-solver-desc">
            Dakikalar; endüstri standardı k-ω SST RANS, OpenFOAM ile doğrulanmış.
          </span>
        </button>
      </div>
      <p className="cfd-solver-note">
        Panel: saniyeler · OpenHydro-FV: saniyeler · SU2: dakikalar; OpenHydro-FV araştırma çözücüsüdür, SU2 tam RANS'tır.
        {su2InfoError ? <> <span className="cfd-solver-warn">{su2InfoError}</span></> : null}
      </p>

      <div className="cfd-layout">
        {/* ============ MESH AYARLARI ============ */}
        <aside className="cfd-mesh-panel">
          <h4>Koşu girdileri</h4>
          <Slider label="Akış hızı" value={uInf} min={0.2} max={4} step={0.05} decimals={2} unit="m/s" onChange={setUInf} />
          <details className="mesh-preview-settings">
          <summary>Alan ağı önizlemesi · {presetLabel}</summary>
          <p className="cfd-panel-note">Bu ayarlar yalnız alan ağını değiştirir. OpenHydro-FV sürükleme hesabının çözünürlüğünü aşağıdaki meridyen hücre sayısı belirler.</p>

          <div className="cfd-group-title">Mesh kalitesi</div>
          <div className="cfd-presets">
            {PRESET_ORDER.map((k) => (
              <button
                key={k}
                type="button"
                className={`cfd-preset${preset === k ? ' on' : ''}`}
                title={k === 'ozel'
                  ? 'Tüm değerler serbestçe düzenlenir'
                  : `${PRESETS[k].localFaceMm} mm yerel yüz · ${PRESETS[k].nNormal} radyal · ${PRESETS[k].blLayers} BL katmanı · ${PRESETS[k].firstLayerUm} µm ilk katman`}
                onClick={() => applyPreset(k)}
              >
                <b>{k === 'ozel' ? 'Özel' : PRESETS[k].label}</b>
                <small>{k === 'ozel' ? 'serbest' : PRESETS[k].note}</small>
              </button>
            ))}
          </div>
          <p className="cfd-panel-note">
            Preset seçimi değerleri uygular. Herhangi bir alanı elle değiştirdiğinizde
            durum otomatik olarak <b>Özel</b> olur; tüm alanlar her zaman düzenlenebilir.
          </p>

          <div className="cfd-group-title">Akış ve yüzey</div>
          <Slider
            label="Gövde üstü yerel yüz boyutu" value={mesh.localFaceMm} min={0.5} max={20} step={0.5}
            decimals={1} unit="mm" onChange={(v) => updateMesh({ localFaceMm: v })}
          />
          <div className="cfd-estimate">
            ≈ {fmtInt(mesh.nBodyCells ?? autoCells)} yüzey hücresi
            <em>{mesh.nBodyCells === null
              ? ` (yerel yüz boyutundan, eksenel)`
              : ' (elle girilen eksenel)'}</em>
          </div>

          <div className="cfd-field-box">
            <span>Eksenel hücre sayısı — boş: otomatik</span>
            <NumField
              value={mesh.nBodyCells}
              onCommit={(v) => updateMesh({ nBodyCells: v === null ? null : Math.round(v) })}
              emptyMeansNull
              step={1}
              min={8}
              max={4000}
              placeholder="otomatik"
              title="Gövde boyunca eksenel hücre sayısı; boş bırakılırsa yerel yüz boyutundan türetilir"
            />
          </div>

          <Slider
            label="Alan çözünürlüğü (radyal hücre)" value={mesh.nNormal} min={30} max={160} step={5}
            decimals={0} unit="n" onChange={(v) => updateMesh({ nNormal: Math.round(v) })}
          />

          <div className="cfd-group-title">Sınır tabakası (katmanlı yapı)</div>
          <Slider
            label="Katman sayısı" value={mesh.blLayers} min={0} max={30} step={1}
            decimals={0} onChange={(v) => updateMesh({ blLayers: Math.round(v) })}
          />
          <Slider
            label="Büyüme oranı (growth rate)" value={mesh.blGrowth} min={1.05} max={1.4} step={0.01}
            decimals={2} unit="×" onChange={(v) => updateMesh({ blGrowth: v })}
          />
          <Slider
            label="İlk katman kalınlığı" value={mesh.firstLayerUm} min={5} max={300} step={5}
            decimals={0} unit="µm" onChange={(v) => updateMesh({ firstLayerUm: v })}
          />

          <div className="cfd-group-title">Ağ dağılımı</div>
          <Slider
            label="Kenar keskinliği (burun/kuyruk kümeleme)" value={mesh.edgeSharpness} min={0} max={1} step={0.05}
            decimals={2} onChange={(v) => updateMesh({ edgeSharpness: v })}
          />
          <p className="cfd-panel-note">
            0 = düzgün dağılım, 1 = burun/kuyrukta güçlü yoğunlaşma.
          </p>
          <Slider
            label="Uzak alan boyu" value={mesh.farfieldL} min={3} max={10} step={0.5}
            decimals={1} unit="×L" onChange={(v) => updateMesh({ farfieldL: v })}
          />

          <div className="cfd-btn-row">
            <button className="primary" onClick={previewMesh} disabled={meshBusy}>
              {meshBusy ? 'Mesh kuruluyor…' : 'Mesh Önizle'}
            </button>
            <button className="ghost cfd-su2-only" onClick={downloadSu2} disabled={exportBusy}>
              {exportBusy ? 'Dışa aktarılıyor…' : 'SU2 Mesh İndir'}
            </button>
          </div>
          {meshInfo ? <div className="cfd-info-line">{meshInfo}</div> : null}
          {meshError ? <div className="cfd-err">{meshError}</div> : null}
          </details>

          {solverMode === 'panel' ? (
            <>
              <div className="cfd-group-title">Panel çözücü</div>
              <Slider
                label="Panel çözücü sayısı" value={panels} min={40} max={400} step={10}
                decimals={0} onChange={(v) => setPanels(Math.round(v))}
              />
              <p className="cfd-panel-note">
                Not: panel sayısı mesh yüzey hücresi sayısından otomatik de gelebilir;
                buradaki değer çözücü kaynak panel ayrımını belirler.
              </p>
              <div className="cfd-field-box">
                <span>Geçiş noktası x (m) — boş: otomatik</span>
                <NumField
                  value={transition} onCommit={setTransition} emptyMeansNull
                  step={0.01} min={0} max={5} placeholder="otomatik"
                  title="Sınır katmanı geçiş konumu; boş bırakılırsa Re_x = 5e5 kullanılır"
                />
              </div>
              <label className="chk">
                <input type="checkbox" checked={showField} onChange={(e) => setShowField(e.target.checked)} />
                Akış alanını göster
              </label>
              <button className="primary wide" onClick={() => { void runCfd() }} disabled={running}>
                {running ? 'Hesaplanıyor…' : 'CFD Çalıştır'}
              </button>
            </>
          ) : solverMode === 'custom' ? (
            <>
              <div className="cfd-group-title">OpenHydro-FV kendi çözücümüz</div>
              <span className="cfd-su2-badge">Gövde meridyeni · integral sınır tabakası</span>
              <p className="cfd-panel-note">
                Panel dış akışından gelen Ue(s) üzerinde θ momentum-integral denklemini
                predictor–corrector sonlu hacim adımıyla çözer. Tam 3B RANS değildir;
                sonuçlar SU2/OpenFOAM ile çapraz kontrol edilmelidir.
              </p>
              <Slider
                label="Meridyen hücre sayısı" value={customCells} min={40} max={400} step={20}
                decimals={0} unit="hücre" onChange={(v) => setCustomCells(Math.round(v))}
              />
              <div className="cfd-equation-box">
                <b>Çözülen denklem</b>
                <code>dθ/ds = Cf/2 − (H + 2) θ/Ue · dUe/ds</code>
                <span>Cf: duvar kayma katsayısı · H: şekil faktörü · Ue: dış kenar hızı</span>
              </div>
              <button className="primary wide" onClick={() => { void runCustomFv() }} disabled={customBusy}>
                {customBusy ? 'Hesaplanıyor…' : 'Gövde sürüklemesini hesapla'}
              </button>
            </>
          ) : (
            <>
              <div className="cfd-group-title">SU2 RANS çözücü</div>
              <span className="cfd-su2-badge">
                {su2VersionText} · INC_RANS · k-ω SST · eksenel-simetrik
              </span>
              <p className="cfd-panel-note">
                Panel: saniyeler · SU2: dakikalar; ikisi aynı gövdeyi çözer, SU2 tam RANS'tır.
              </p>

              <div className="cfd-su2-profile">
                <div>
                  <b>SU2 doğruluk mesh'i</b>
                  <span>
                    90 radyal · 20 BL · uca göre 0.7–0.8 keskinlik · growth 1.2.
                    Sivri kuyrukta Cd farkı %0.09; tabanlı gövdede min orth &gt;20°.
                  </span>
                </div>
                <button type="button" className="ghost" onClick={applySu2MeshProfile}>
                  Uygula
                </button>
              </div>

              {!su2Available ? (
                <div className="cfd-su2-off">
                  <b>SU2 binary'si bulunamadı</b>
                  <p>
                    Kurulum: <code>scripts/setup_su2.ps1</code> çalıştırın; beklenen
                    yol <code>tools/su2/bin/SU2_CFD.exe</code>.
                  </p>
                  <p>
                    {su2Info?.install_hint
                      ?? 'SU2 açık kaynaklı bir RANS çözücüsüdür; OpenFOAM/SU2 kurulumu ile aynı arayüzden tam RANS çözümü alabilirsiniz.'}
                  </p>
                </div>
              ) : null}

              <div className="cfd-sub-label">Türbülans modeli</div>
              <div className="cfd-seg">
                {su2Models.map((m) => (
                  <button
                    key={m}
                    type="button"
                    className={`cfd-seg-btn${su2Model === m ? ' on' : ''}`}
                    onClick={() => setSu2Model(m)}
                    title={m === 'SST'
                      ? 'k-ω SST: ters basınç gradyanı ve ayrılma için endüstri standardı'
                      : 'Spalart-Allmaras: tek denklemli, hızlı ve sağlam'}
                  >{m}</button>
                ))}
              </div>

              <div className="cfd-sub-label">İterasyon</div>
              <div className="cfd-iter-presets">
                {[{ v: 300, l: 'Hızlı' }, { v: 1000, l: 'Dengeli' }, { v: 2500, l: 'Yüksek' }].map((p) => (
                  <button
                    key={p.v}
                    type="button"
                    className={`cfd-preset${su2Iterations === p.v ? ' on' : ''}`}
                    onClick={() => setSu2Iterations(p.v)}
                    title={`${p.l} · ${p.v} iterasyon`}
                  >
                    <b>{p.l}</b>
                    <small>{p.v}</small>
                  </button>
                ))}
              </div>
              <Slider
                label="İterasyon sayısı" value={su2Iterations} min={100} max={5000} step={100}
                decimals={0} onChange={(v) => setSu2Iterations(Math.round(v))}
              />

              <Slider
                label="CFL" value={su2Cfl} min={2} max={30} step={1}
                decimals={0} onChange={(v) => setSu2Cfl(v)}
              />
              <label className="chk">
                <input type="checkbox" checked={su2Muscl} onChange={(e) => setSu2Muscl(e.target.checked)} />
                MUSCL (2. mertebe upwind)
              </label>
              <label className="chk">
                <input type="checkbox" checked={su2CflAdapt} onChange={(e) => setSu2CflAdapt(e.target.checked)} />
                Adaptif CFL
              </label>

              <div className="cfd-field-box">
                <span>Yakınsama hedefi — log10(rms)</span>
                <select
                  className="cfd-select"
                  value={su2Conv}
                  onChange={(e) => setSu2Conv(Number(e.target.value))}
                >
                  <option value={-6}>-6 · hızlı</option>
                  <option value={-7}>-7 · önerilen</option>
                  <option value={-8}>-8 · sıkı</option>
                </select>
              </div>

              <Slider
                label="Thread (paralel)" value={Math.min(su2Threads, su2ThreadsMax)} min={1} max={su2ThreadsMax} step={1}
                decimals={0} onChange={(v) => setSu2Threads(Math.round(v))}
              />

              <div className="cfd-estimate">
                {su2EtaS !== null ? (
                  <>≈ {fmtDuration(su2EtaS)} <em>({fmtInt(su2CellsTotal)} hücre × {fmtInt(su2Iterations)} iter / 700k hücre-iter/sn)</em></>
                ) : (
                  <>≈ süre için mesh önizlemesi yapın <em>(hücre sayısı bilinmiyor)</em></>
                )}
              </div>

              <div className="cfd-btn-row">
                <button
                  className="primary wide"
                  onClick={() => { void startSu2() }}
                  disabled={!su2Available || su2Busy}
                >
                  {su2Starting ? 'SU2 başlatılıyor…' : su2Running ? 'SU2 çalışıyor…' : 'SU2 RANS Çalıştır'}
                </button>
                {su2Running ? (
                  <button className="ghost" onClick={() => { void cancelSu2() }} disabled={su2CancelBusy}>
                    {su2CancelBusy ? 'İptal ediliyor…' : 'İptal'}
                  </button>
                ) : null}
              </div>
            </>
          )}
        </aside>

        {/* ============ ÖNİZLEME + KALİTE ============ */}
        <div className="cfd-main">
          <div className="cfd-box">
            <h4>
              Mesh önizleme — 2B meridyen kesiti
              {stale ? <span className="cfd-stale">önizleme eski — parametreler değişti</span> : null}
            </h4>

            {cells ? (
              <div className="cfd-chips">
                <span className="cfd-chip total">Toplam<b>{fmtInt(cells.total)}</b></span>
                <span className="cfd-chip body">Gövde<b>{fmtInt(cells.body)}</b></span>
                <span className="cfd-chip bl">BL<b>{fmtInt(cells.bl)}</b></span>
                <span className="cfd-chip field">Alan<b>{fmtInt(cells.field)}</b></span>
              </div>
            ) : null}

            {meshPreview ? (
              <>
                <PlotlyBox traces={meshTraces} layout={meshLayout} height={420} />
                <p className="hint">
                  İnce mavi çizgiler mesh ızgarası, turuncu bant sınır tabakası bölgesi,
                  kalın accent eğri gövde profilidir. Eksenler eşit ölçeklidir (m).
                </p>
              </>
            ) : (
              <div className="cfd-immediate">
                Henüz mesh önizlemesi yok — soldaki ayarları seçip “Mesh Önizle” düğmesine basın.
              </div>
            )}
          </div>

          {q && cells ? (
            <>
              <div className="cfd-quality">
                <QualityCard
                  label="Hücre sayısı" value={fmtInt(cells.total)} state="info"
                  sub={`gövde ${fmtInt(cells.body)} · BL ${fmtInt(cells.bl)} · alan ${fmtInt(cells.field)}`}
                />
                <QualityCard
                  label="Min ortogonallik" value={`${fmt(q.min_orthogonality_deg, 1)}°`}
                  sub={`ort. ${fmt(q.mean_orthogonality_deg, 1)}° · hedef > 20°`}
                  state={orthoState(q.min_orthogonality_deg)}
                />
                <QualityCard
                  label="Max aspect ratio" value={fmtInt(q.max_aspect_ratio)}
                  sub="hedef < 1000" state={aspectState(q.max_aspect_ratio)}
                />
                <QualityCard
                  label="Max skewness" value={fmt(q.max_skewness, 3)}
                  sub="hedef < 0.80" state={skewState(q.max_skewness)}
                />
                <QualityCard
                  label="Büyüme oranı" value={fmt(q.max_growth_ratio, 2)}
                  sub="hedef ≤ 1.20" state={growthState(q.max_growth_ratio)}
                />
                <QualityCard
                  label="y+ tahmini" value={fmt(yb?.estimate, 2)}
                  sub={yPlusSub(yb?.estimate ?? NaN)} state={yPlusState(yb?.estimate ?? NaN)}
                />
              </div>

              <div className="cfd-detail-line">
                <span>İlk katman: {fmt(yb?.first_layer_m, 6)} m</span>
                <span>u_τ: {fmt(yb?.u_tau_ms, 5)} m/s</span>
                <span>Re_L: {yb?.re_length ? yb.re_length.toExponential(2) : '—'}</span>
                <span>Hücre alanı: {fmt(q.min_cell_area_m2, 2)}–{fmt(q.max_cell_area_m2, 2)} m²</span>
              </div>

              {meshPreview?.warnings?.length ? (
                <div className="cfd-warn-box">
                  <b>Uyarılar</b>
                  <ul>
                    {meshPreview.warnings.map((w, i) => <li key={i}>{w}</li>)}
                  </ul>
                </div>
              ) : (
                <div className="cfd-ok-line">Mesh kalite kontrollerinde uyarı yok.</div>
              )}

              {effectiveRows.length ? (
                <details className="cfd-eff">
                  <summary>Etkin mesh parametreleri</summary>
                  <table className="cfd-table">
                    <tbody>
                      {effectiveRows.map(([k, v]) => (
                        <tr key={k}>
                          <td>{EFFECTIVE_LABELS[k] ?? k}</td>
                          <td>{fmtEffective(v)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </details>
              ) : null}
            </>
          ) : null}

          {solverMode === 'custom' && customData ? (
            <div className="cfd-box cfd-custom-panel">
              <h4>
                OpenHydro-FV sonucu
                <span className="cfd-solver-badge">Ön hesap</span>
              </h4>
              <div className="cfd-cards">
                <Card label="Toplam Cd" value={fmt(customData.summary.cd_total,4)} sub="Sürtünme + basınç + taban"/>
                <Card label="Sürükleme" value={`${fmt(customData.summary.drag_n,3)} N`} sub="Referans alan: πD²/4"/>
                <Card label="Hücre" value={fmtInt(customData.summary.n_cells)} sub="Meridyen boyunca"/>
                <Card label="Re_L" value={customData.summary.re_length.toExponential(2)} sub="ν = 1,05×10⁻⁶ m²/s"/>
              </div>
              <div className="cfd-detail-line">
                <span>Eksenel sürtünme Cd: {fmt(customData.summary.cd_skin, 5)}</span>
                <span title="Panel merkezlerinde en büyük normal hız kusurunun serbest akım hızına oranı">Maks. |uₙ| / U∞: {customData.summary.normal_bc_defect_rel.toExponential(2)}</span>
                <span>Gövde ön tahmini (Thwaites–Mangler + Buri ayrılma sınırı); kanatçık ve pervane yükleri modellenmez.</span>
                {customData.summary.separation_screen?.first_s_m != null && (
                  <span>Ayrılma sınırı (Cf = 0): s = {fmt(customData.summary.separation_screen.first_s_m, 4)} m</span>
                )}
                <span>Basınç sürüklemesi: {fmt(customData.summary.cd_pressure, 5)}</span>
                <span>Taban: {fmt(customData.summary.cd_base, 5)}</span>
                <span>Çözüm süresi: {fmt(customData.summary.solve_time_s, 3)} s</span>
              </div>
              <div className="cfd-warn-box">
                {customData.summary.thin_layer_screen.first_s_m != null ? <><b>İnce tabaka varsayımı zayıflıyor.</b> İlk uyarı: s = {fmt(customData.summary.thin_layer_screen.first_s_m, 4)} m. Öteleme kalınlığı (Hθ) yerel yarıçapın %10’una ulaşıyor. Bu bir model kullanım uyarısıdır; ayrılma noktası değildir. Sürükleme, bu bölge dahil tam gövde integralidir.</> : <>İnce tabaka taraması: istasyonlarda Hθ/r &lt; 0,10. Bu kontrol tek başına doğruluk ölçüsü değildir.</>}
              </div>
              {customData.profile && <section aria-label="Meridyen profili">
                <label>Yüzey boyunca <select value={profileKey} onChange={e => setProfileKey(e.target.value as typeof profileKey)}>
                  <option value="cp">Basınç katsayısı Cp</option><option value="cf">Sürtünme katsayısı Cf</option><option value="theta_m">Momentum kalınlığı θ</option>
                </select></label>
                <SeriesPlot height={245} data={[{ x: customData.profile.s_m, y: customData.profile[profileKey].map((v,i) => profileKey === 'theta_m' && !customData.profile!.thin_layer_local_ok[i] ? null : v), mode: 'lines', name: profileKey, line: { color: ACCENT } }]} layout={{ showlegend: false, xaxis: { title: { text: 'Burundan yay uzunluğu s (m)' } }, yaxis: { title: { text: { cp: 'Cp (–)', cf: 'Cf (–)', theta_m: 'θ (m)' }[profileKey] } } }} />
                <span>Profilin anlamı <TermHelp term={{cp:'Cp',cf:'Cf',theta_m:'θ'}[profileKey]}/></span>
                {profileKey === 'theta_m' && customData.summary.thin_layer_screen.first_index != null && <p>Hθ/r ≥ 0,10 olan istasyonlar θ grafiğinde boş bırakılır. Bu yerel tarama, kalan noktaların doğruluğunu kanıtlamaz. Ham profil koşu dosyasındadır.</p>}
              </section>}
              <button onClick={() => {
                const file = new Blob([JSON.stringify({ input: JSON.parse(customInput), result: customData }, null, 2)], { type: 'application/json' })
                const link = document.createElement('a'); link.href = URL.createObjectURL(file); link.download = 'openhydro_fv_kosu.json'; link.click(); window.setTimeout(() => URL.revokeObjectURL(link.href), 1000)
              }}>Koşu girdileri ve profili indir</button>
            </div>
          ) : null}

          {/* ============ SU2 RANS SONUÇ / İLERLEME ============ */}
          {solverMode === 'su2' || su2Job || su2Error ? (
            <div className="cfd-box cfd-su2-panel">
              <h4>
                SU2 RANS — yüksek doğruluk <TermHelp term="k-ω SST"/>
                <span className="cfd-solver-badge ok">
                  {su2VersionText} · INC_RANS · k-ω SST · eksenel-simetrik
                </span>
              </h4>

              {!su2Job && !su2Error ? (
                su2Available ? (
                  <div className="cfd-immediate">
                    Mesh ayarlarını seçip “SU2 RANS Çalıştır”a basın — gerçek k-ω SST RANS,
                    eksenel-simetrik.
                  </div>
                ) : (
                  <div className="cfd-su2-off">
                    <b>SU2 binary'si bulunamadı — scripts/setup_su2.ps1 ile kurun</b>
                    <p>
                      Beklenen çalıştırılabilir: <code>tools/su2/bin/SU2_CFD.exe</code>.
                      Kurulum sonrası sayfayı yenileyin.
                    </p>
                    <p>
                      {su2Info?.install_hint
                        ?? 'OpenFOAM/SU2 kurulumu: SU2 açık kaynaklı bir RANS çözücüsüdür; OpenFOAM ile aynı denklemleri çözer.'}
                    </p>
                  </div>
                )
              ) : null}

              {su2Running ? (
                <>
                  <div className="cfd-su2-status-row">
                    <span className={`cfd-su2-status ${su2StatusTone(su2JobStatus)}`}>
                      {su2StatusLabel(su2JobStatus)}
                    </span>
                    <b className="cfd-su2-pct">%{su2Pct.toFixed(0)}</b>
                  </div>
                  <div className="cfd-progress">
                    <span className="cfd-progress-bar" style={{ width: `${su2Pct}%` }} />
                  </div>

                  <div className="cfd-chips">
                    <span className="cfd-chip total">
                      İterasyon<b>{fmtInt(su2Job?.iterations_done)} / {fmtInt(su2Job?.iterations_target ?? su2Iterations)}</b>
                    </span>
                    <span className="cfd-chip body">Geçen süre<b>{fmtDuration(su2Job?.elapsed_s)}</b></span>
                    <span className="cfd-chip bl">ETA<b>{fmtDuration(su2Job?.eta_s)}</b></span>
                    <span className="cfd-chip field">Mesh hücresi<b>{fmtInt(su2CellsTotal)}</b></span>
                  </div>

                  <div className="cfd-live-grid">
                    <div className="cfd-box">
                      <h4>Artık yakınsama (log10 rms)</h4>
                      {su2RmsTraces.length ? (
                        <SeriesPlot data={su2RmsTraces} layout={su2RmsLayout} height={240} />
                      ) : (
                        <div className="cfd-immediate">İlk çözüm adımları bekleniyor…</div>
                      )}
                    </div>
                    <div className="cfd-box">
                      <h4>Canlı Cd</h4>
                      {su2CdTraces.length ? (
                        <SeriesPlot data={su2CdTraces} layout={su2CdLayout} height={240} />
                      ) : (
                        <div className="cfd-immediate">Cd henüz hesaplanmadı…</div>
                      )}
                    </div>
                  </div>

                  {su2LogTail.length ? (
                    <details className="cfd-eff" open>
                      <summary>SU2 günlüğü — son {su2LogTail.length} satır</summary>
                      <pre className="cfd-log">{su2LogTail.join('\n')}</pre>
                    </details>
                  ) : null}

                  <div className="cfd-btn-row">
                    <button className="ghost" onClick={() => { void cancelSu2() }} disabled={su2CancelBusy}>
                      {su2CancelBusy ? 'İptal ediliyor…' : 'İptal'}
                    </button>
                  </div>
                </>
              ) : null}

              {su2Result && su2Job && (su2Job.status === 'converged' || su2Job.status === 'completed') ? (
                <>
                  <div className="cfd-result-hero">
                    <div className="cfd-result-main">
                      <span className="cfd-card-label">SU2 RANS Cd</span>
                      <b className="cfd-card-value cfd-hero-value">{fmt(su2Result.cd, 4)}</b>
                      <span className="cfd-card-sub">
                        INC_RANS · k-ω {jobTurbulenceModel(su2Job) ?? su2RunModel} · eksenel-simetrik
                      </span>
                    </div>
                    <div className="cfd-compare">
                      <div>
                        <span>Panel Cd</span>
                        <b>{panelCd !== null ? fmt(panelCd, 4) : '—'}</b>
                      </div>
                      <div>
                        <span>Fark</span>
                        <b className={panelDiff === null ? '' : Math.abs(panelDiff) <= 5 ? 'ok' : 'warn'}>
                          {panelDiff === null ? '—' : `%${Math.abs(panelDiff).toFixed(1)}`}
                        </b>
                      </div>
                      <div>
                        <span>Referans OpenFOAM*</span>
                        <b>{fmt(validation?.openfoam_cd, 4)}</b>
                      </div>
                    </div>
                    <span className={`cfd-su2-status ${su2Result.converged ? 'ok' : 'warn'}`}>
                      {su2Result.converged
                        ? 'Yakınsadı'
                        : su2Result.cd_stable === false ? 'Cd stabil değil' : 'Artık hedefi'}
                    </span>
                  </div>

                  <p className="cfd-panel-note">
                    {panelDiff !== null && Math.abs(panelDiff) > 10
                      ? `Panel ile %${Math.abs(panelDiff).toFixed(1)} fark: SU2 taban/iz bölgesini RANS ile çözer; panel ampirik taban sürüklemesi kullanır. `
                      : ''}
                    * OpenFOAM referansı L=1.1 m sivri kuyruk torpedo (U=0.30 m/s) içindir; mevcut gövde değil.
                  </p>

                  <div className="cfd-cards">
                    <Card
                      label="İterasyon" value={fmtInt(su2Result.iterations_done)}
                      sub={`hedef ${fmtInt(su2Job.iterations_target ?? su2Iterations)}`}
                    />
                    <Card
                      label="Çözüm süresi" value={fmtDuration(su2Result.runtime_s)}
                      sub={`toplam ${fmtDuration(su2Job.elapsed_s)}`}
                    />
                    <Card label="Mesh hücresi" value={fmtInt(su2Result.mesh_cells)} sub="hacim hücresi" />
                    <Card
                      label="y+ max" value={fmt(su2Result.y_plus_max, 2)}
                      sub={yPlusSub(su2Result.y_plus_max ?? NaN)}
                    />
                    <Card label="Son rmsP" value={fmt(su2Result.final_rms_p, 2)} sub="log10 ölçeği" />
                    <Card
                      label="Cd stabilitesi"
                      value={su2Result.cd_stable == null
                        ? '—'
                        : su2Result.cd_stable ? 'kararlı' : 'salınımlı'}
                      sub={su2Result.cd_cv != null
                        ? `son 50 iter CV %${(su2Result.cd_cv * 100).toFixed(2)}`
                        : 'CV hesaplanamadı'}
                    />
                    <Card
                      label="Sürükleme kuvveti" value={`${fmt(su2Result.drag_n, 2)} N`}
                      sub={`U∞ = ${uInf.toFixed(2)} m/s`}
                    />
                  </div>

                  {su2CpTraces.length ? (
                    <div className="cfd-box">
                      <h4>Cp karşılaştırması — SU2 RANS / panel</h4>
                      <SeriesPlot data={su2CpTraces} layout={su2CpLayout} height={260} />
                      <p className="hint">
                        Kalın accent: SU2 RANS (k-ω SST) · turuncu kesikli: panel yöntemi.
                        {data === null
                          ? (su2PanelFailed
                            ? ' Panel Cp verisi alınamadı; yalnız SU2 eğrisi gösteriliyor.'
                            : ' Panel karşılaştırması arka planda hesaplanıyor…')
                          : ''}
                      </p>
                    </div>
                  ) : null}

                  {validation ? (
                    <div className="cfd-box">
                      <h4>Doğrulama — OpenFOAM ile karşılaştırma</h4>
                      <table className="cfd-table cfd-valid-table">
                        <tbody>
                          <tr>
                            <td>OpenFOAM (INC_RANS, k-ω SST)</td>
                            <td>{fmt(validation.openfoam_cd, 4)}</td>
                          </tr>
                          <tr>
                            <td>SU2 {su2Info?.version ?? ''} (INC_RANS, k-ω SST)</td>
                            <td>{fmt(validation.su2_cd, 5)}</td>
                          </tr>
                          <tr className="total">
                            <td>Fark</td>
                            <td>%{fmt(validation.difference_pct, 2)}</td>
                          </tr>
                        </tbody>
                      </table>
                      <p className="hint">
                        Referans ağ: aynı torpido geometrisi, U=0.30 m/s
                        {validation.note ? ` · ${validation.note}` : ''}
                      </p>
                      {validation.generic_mesh ? (
                        <p className="cfd-valid-generic">
                          <b>Kendi mesh üretecimiz:</b>{' '}
                          {fmtInt(validation.generic_mesh.cells)} hücre · Cd{' '}
                          {fmt(validation.generic_mesh.cd, 5)} · fark %
                          {fmt(validation.generic_mesh.difference_pct, 2)}
                          {validation.generic_mesh.note ? (
                            <>
                              <br />
                              <span className="hint">{validation.generic_mesh.note}</span>
                            </>
                          ) : null}
                        </p>
                      ) : null}
                      {validation.case ? (
                        <p className="cfd-panel-note">Referans koşu: {validation.case}</p>
                      ) : null}
                    </div>
                  ) : null}

                  {su2Job.warnings?.length ? (
                    <div className="cfd-warn-box">
                      <b>SU2 uyarıları</b>
                      <ul>
                        {su2Job.warnings.map((w, i) => <li key={i}>{w}</li>)}
                      </ul>
                    </div>
                  ) : null}

                  <div className="cfd-btn-row">
                    <button className="ghost" onClick={clearSu2Job}>Yeni koşu için temizle</button>
                  </div>
                </>
              ) : null}

              {su2Job && (su2Job.status === 'failed' || su2Job.status === 'cancelled') ? (
                <>
                  <div className={su2Job.status === 'failed' ? 'cfd-err' : 'cfd-warn-box'}>
                    <b>{su2Job.status === 'failed' ? 'SU2 çözümü başarısız' : 'SU2 işi iptal edildi'}</b>
                    <p>
                      {su2Job.error
                        ?? (su2Job.status === 'failed'
                          ? 'Çözücü hata verdi; günlük kaydını inceleyip parametreleri değiştirin.'
                          : 'İş kullanıcı tarafından durduruldu; yeni bir koşu başlatabilirsiniz.')}
                    </p>
                  </div>
                  {su2LogTail.length ? (
                    <details className="cfd-eff" open>
                      <summary>SU2 günlüğü — son {su2LogTail.length} satır</summary>
                      <pre className="cfd-log">{su2LogTail.join('\n')}</pre>
                    </details>
                  ) : null}
                  <div className="cfd-btn-row">
                    <button className="ghost" onClick={clearSu2Job}>Temizle</button>
                  </div>
                </>
              ) : null}

              {su2Error ? <div className="cfd-err">{su2Error}</div> : null}
            </div>
          ) : null}

          {error ? <div className="cfd-err">{error}</div> : null}

          {!customData && !data && !running ? (
            <div className="cfd-immediate">
              Sonuç için “Gövde sürüklemesini hesapla” düğmesine basın.
            </div>
          ) : null}

          {running && !data ? (
            <div className="cfd-immediate">Panel matrisi kuruluyor ve sınır katmanı çözülüyor…</div>
          ) : null}

          {data && s ? (
            <>
              <div className="cfd-cards">
                <Card label="Toplam Cd" value={fmt(s.cd_total, 4)} sub="boyutsuz (ön alan)" />
                <Card label="Maks. yüzey hızı" value={fmt(s.u_max_ms, 2)} sub={`U∞ = ${uInf.toFixed(2)} m/s`} />
                <Card label="Re_L" value={s.re_length.toExponential(2)} sub={`L/D = ${fmt(s.ld_ratio, 1)}`} />
                <Card
                  label="Ayrılma noktası"
                  value={s.sep_x_m === null ? 'yok' : `${s.sep_x_m.toFixed(3)} m`}
                  sub={s.sep_percent === null ? 'yapışık akış' : `boyun %${s.sep_percent.toFixed(1)}`}
                />
                {s.mesh_cells != null ? (
                  <Card label="Mesh hücresi" value={summaryCellText(s.mesh_cells)} sub={summaryCellSub(s.mesh_cells)} />
                ) : null}
                {s.y_plus != null ? (
                  <Card label="y+ (tahmini)" value={summaryYPlusText(s.y_plus)} sub="duvar çözünürlüğü" />
                ) : null}
                <Card label="Çözüm süresi" value={`${fmt(s.solve_time_s, 2)} s`} sub={`${panels} panel`} />
              </div>

              <div className="cfd-grid2">
                <div className="cfd-box">
                  <h4>Basınç katsayısı Cp(x)</h4>
                  <SeriesPlot data={cpTraces} layout={cpLayout} height={240} />
                </div>
                <div className="cfd-box">
                  <h4>Cidar sürtünme katsayısı Cf(x)</h4>
                  <SeriesPlot data={cfTraces} layout={cfLayout} height={240} />
                </div>
              </div>

              <div className="cfd-grid2">
                <div className="cfd-box">
                  <h4>Cd kırılımı (ön alan üzerinden)</h4>
                  <table className="cfd-table">
                    <tbody>
                      <tr><td>Sürtünme (friction)</td><td>{fmt(s.cd_friction, 5)}</td></tr>
                      <tr><td>Form / basınç</td><td>{fmt(s.cd_form, 5)}</td></tr>
                      <tr><td>Taban (base)</td><td>{fmt(s.cd_base, 5)}</td></tr>
                      <tr className="total"><td>Toplam Cd</td><td>{fmt(s.cd_total, 5)}</td></tr>
                    </tbody>
                  </table>
                </div>
                <div className="cfd-box">
                  <h4>Bu ne demek?</h4>
                  <ul className="cfd-notes">
                    {data.notes.map((n, i) => <li key={i}>{n}</li>)}
                  </ul>
                </div>
              </div>

              {data.field ? (
                <div className="cfd-box">
                  <h4>2B akış alanı</h4>
                  <div className="cfd-tabs">
                    <button
                      className={`cfd-tab${fieldTab === 'speed' ? ' on' : ''}`}
                      onClick={() => setFieldTab('speed')}
                    >Hız büyüklüğü</button>
                    <button
                      className={`cfd-tab${fieldTab === 'cp' ? ' on' : ''}`}
                      onClick={() => setFieldTab('cp')}
                    >Basınç katsayısı (Cp)</button>
                  </div>
                  <PlotlyBox traces={fieldTraces} layout={fieldLayout} height={360} />
                  <p className="hint">İnce beyaz çizgiler akım çizgileridir; gövde içi maskelenmiştir.</p>
                </div>
              ) : null}

              <div className="cfd-box">
                <h4>
                  3B yüzey basıncı (Cp renkli gövde dönüşümü)
                  <button
                    className="cfd-tab"
                    style={{ marginLeft: 10 }}
                    onClick={() => setShow3d((v) => !v)}
                  >{show3d ? 'gizle' : 'göster'}</button>
                </h4>
                {show3d ? (
                  <PlotlyBox traces={surfaceTraces} layout={surfaceLayout} height={420} />
                ) : (
                  <p className="hint">
                    Gövde ekseni etrafında döndürülmüş Cp dağılımı (kırmızı: yüksek
                    basınç/durgunluk, mavi: emme). “göster”e basın.
                  </p>
                )}
              </div>
            </>
          ) : null}
        </div>
      </div>
    </section>
  )
}
import { TermHelp } from './TermHelp'

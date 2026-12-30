import type {
  CompareResult, DesignSpec, Profile, Properties, SimCfg, SimResult,
  StlImportResult, SweepResult, UpdateResult,
} from './types'

async function postJson<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const res = await req(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
  if (!res.ok) {
    throw new Error(await readDetail(res))
  }
  return (await res.json()) as T
}

function friendlyError(e: unknown): Error {
  // Tarayicinin ham ag hatasi (motor kapali / yanlis adres) anlasilmaz;
  // cozumu soyleyen mesaja cevir. HTTP hatalari oldugu gibi gecer.
  if (e instanceof TypeError) {
    return new Error(
      'Motora ulaşılamadı. OpenHydro.bat ile motoru başlatıp sayfayı yenileyin.',
    )
  }
  return e instanceof Error ? e : new Error(String(e))
}

async function req(url: string, init?: RequestInit): Promise<Response> {
  try {
    return await fetch(url, init)
  } catch (e) {
    throw friendlyError(e)
  }
}

async function readDetail(res: Response): Promise<string> {
  try {
    const data = await res.json()
    if (typeof data.detail === 'string') return data.detail
    if (data.detail) return JSON.stringify(data.detail)
  } catch {
    /* govru degil */
  }
  return `HTTP ${res.status}`
}

export function fetchProfile(spec: DesignSpec, nPoints = 121): Promise<Profile> {
  return postJson<Profile>(`/api/design/profile?n_points=${nPoints}`, spec)
}

export function fetchProperties(spec: DesignSpec): Promise<Properties> {
  return postJson<Properties>('/api/design/properties', spec)
}

export interface DispersionSummary {
  n_runs: number
  distance_mean_m: number
  distance_std_m: number
  theta_max_mean_deg: number
  theta_max_p95_deg: number
  dz_mean_m: number
  dz_std_m: number
  tumble_prob: number
  surface_prob: number
}

/** Monte-Carlo dagilim kosusu; tohum sabit (7) → tekrarlanabilir. */
export function runDispersion(
  spec: DesignSpec, cfg: SimCfg, nRuns: number, seed = 7, signal?: AbortSignal,
): Promise<{ summary: DispersionSummary }> {
  return postJson('/api/dispersion', { ...cfg, spec, n_runs: nRuns, seed }, signal)
}

export function simulateRest(spec: DesignSpec, cfg: SimCfg, signal?: AbortSignal): Promise<SimResult> {
  return postJson<SimResult>('/api/simulate', { spec, ...cfg }, signal)
}

export function runCompare(
  spec: DesignSpec, cfg: SimCfg, csv: string, signal?: AbortSignal,
): Promise<CompareResult> {
  return postJson<CompareResult>('/api/compare', { spec, ...cfg, csv }, signal)
}

export interface SweepFormReq {
  param: string
  start: number
  stop: number
  count: number
  mode: string
  duration: number
  thrust_n: number
}

export function runSweep(
  spec: DesignSpec, cfg: SimCfg, form: SweepFormReq, signal?: AbortSignal,
): Promise<SweepResult> {
  return postJson<SweepResult>('/api/sweep', sweepRequest(spec,cfg,form), signal)
}

export function sweepRequest(spec:DesignSpec,cfg:SimCfg,form:SweepFormReq) {
  return {
    spec,
    dt: cfg.dt,
    p0: cfg.p0,
    euler0: cfg.euler0,
    nu0: cfg.nu0,
    current: cfg.current,
    drag_on: cfg.drag_on,
    ...form,
  }
}

export function runUpdate(
  spec: DesignSpec, cfg: SimCfg, csv: string, params: string[],
  method: string, holdoutCsv: string | null,
  signal?: AbortSignal,
): Promise<UpdateResult> {
  return postJson<UpdateResult>('/api/update', {
    spec, ...cfg, csv, params, method, holdout_csv: holdoutCsv,
  }, signal)
}

export async function fetchSampleCsv(signal?: AbortSignal): Promise<string> {
  const res = await req('/api/experiments/sample', { signal })
  if (!res.ok) throw new Error(await readDetail(res))
  return res.text()
}

export interface PresetInfo {
  name: string
  label: string
  hint: string
  /** Galeri karti (Agent B contract): aciklama, kategori, onerilen hiz/itki. */
  description?: string
  category?: string
  target_speed_m_s?: number
  recommended_thrust_n?: number
  /** 48 nokta [x_norm, r_m] — SVG siluet icin. */
  thumbnail?: [number, number][]
}

export interface PresetDetail {
  spec: DesignSpec
  properties: Properties
}

export async function fetchPresets(): Promise<PresetInfo[]> {
  const res = await req('/api/design/presets')
  if (!res.ok) throw new Error(await readDetail(res))
  return ((await res.json()) as { presets: PresetInfo[] }).presets
}

export async function fetchPreset(name: string): Promise<PresetDetail> {
  const res = await req(`/api/design/preset/${name}`)
  if (!res.ok) throw new Error(await readDetail(res))
  return (await res.json()) as PresetDetail
}

export async function fetchBalance(spec: DesignSpec): Promise<PresetDetail> {
  const res = await req('/api/design/balance', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(spec),
  })
  if (!res.ok) throw new Error(await readDetail(res))
  return (await res.json()) as PresetDetail
}

// ---------------------------------------------------------------------------
// Tasarim optimizasyonu (Agent D: openhydro/api/optimize.py)
// ---------------------------------------------------------------------------
export type OptimizeObjective =
  | 'min_drag' | 'max_ld' | 'min_mass' | 'max_gm' | 'min_munk'

export interface OptimizeFreeVar {
  /** DesignSpec alan adi: L, D_max, nose_ratio, tail_ratio, base_radius,
   *  nose_shape, tail_shape, wall_thickness_m, shell_density_kg_m3. */
  name: string
  min: number
  max: number
}

export interface OptimizeRequest {
  objective: OptimizeObjective
  target_speed_m_s: number
  free_vars: OptimizeFreeVar[]
  mass_tolerance?: number
  max_iter?: number
}

export interface OptimizeMetrics {
  mass_kg: number
  ld_ratio: number
  net_force_n: number
  equilibrium_margin: number
  gm_submerged_m: number
  wetted_area_m2: number
  munk_kg: number
}

export interface OptimizeResult {
  ok: boolean
  objective: OptimizeObjective | string
  best: Partial<DesignSpec>
  before: OptimizeMetrics
  after: OptimizeMetrics
  n_evals: number
  runtime_s: number
  message: string
}

export function fetchOptimize(
  spec: DesignSpec, req: OptimizeRequest,
): Promise<OptimizeResult> {
  return postJson<OptimizeResult>('/api/design/optimize', { spec, ...req })
}

async function download(url: string, spec: DesignSpec, filename: string) {
  const res = await req(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(spec),
  })
  if (!res.ok) throw new Error(await readDetail(res))
  const blob = await res.blob()
  const href = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = href
  a.download = filename
  a.click()
  URL.revokeObjectURL(href)
}

export function exportStl(spec: DesignSpec): Promise<void> {
  return download('/api/export/stl', spec, 'openhydro_body.stl')
}

export function exportProject(spec: DesignSpec): Promise<void> {
  return download('/api/export/project', spec, 'openhydro_project.json')
}

export async function importStl(data: ArrayBuffer): Promise<StlImportResult> {
  const res = await req('/api/import/stl', {
    method: 'POST',
    headers: { 'Content-Type': 'model/stl' },
    body: data,
  })
  if (!res.ok) throw new Error(await readDetail(res))
  return (await res.json()) as StlImportResult
}

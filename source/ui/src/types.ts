export interface ComponentItem {
  name: string
  mass_kg: number
  x_m: number
  y_m: number
  z_m: number
  material?: string
  mass_override_kg?: number | null
  cg_override_m?: [number, number, number] | null
}

export interface FinItem {
  chord_m: number
  span_m: number
  x_m: number
  phi_deg: number
  h_m: number
  cd: number
  cl_alpha?: number | null
  cd_axial?: number
  thickness_m?: number
  material?: string
  taper?: number
  sweep_deg?: number
}

export interface DesignSpec {
  L: number
  D_max: number
  nose_ratio: number
  tail_ratio: number
  nose_shape: number
  tail_shape: number
  base_radius: number
  shell_density_kg_m3: number
  wall_thickness_m: number
  shell_mass_kg: number | null
  roughness_m: number
  cd_x: number
  cd_n: number
  rho: number
  // Itki sistemi (propulziyon). Opsiyonel: eski preset/projelerde yoktur,
  // UI varsayilanlari (suzulme / 10 N / 50 W / 0.55 / 90 Wh) kullanir.
  motor_tipi?: string
  itki_max_n?: number
  motor_guc_w?: number
  motor_verim?: number
  batarya_wh?: number
  propeller_diameter_m?: number
  propeller_hub_diameter_m?: number
  propeller_blades?: number
  propeller_pitch_m?: number
  motor_max_rpm?: number
  motor_max_torque_nm?: number
  propeller_enabled?: boolean
  propeller_rotation_direction?: -1 | 1
  propeller_enclosure?: 'open' | 'guard' | 'duct' | string
  propeller_guard_radial_clearance_m?: number
  propeller_guard_rod_radius_m?: number
  propeller_guard_rod_count?: number
  propeller_guard_axial_length_m?: number
  propeller_duct_length_m?: number
  propeller_duct_exit_ratio?: number
  components: ComponentItem[]
  fins: FinItem[]
}

export interface GeometryProps {
  volume_m3: number
  wetted_area_m2: number
  lateral_area_m2: number
  base_area_m2: number
  max_diameter_m: number
  ld_ratio: number
  cb_x_m: number
}

export interface MassBudgetRow {
  name: string
  mass_kg: number
  material: string
  x_m: number
  overridden: boolean
}

export interface MassProps {
  mass_kg: number
  shell_mass_kg: number
  fin_mass_kg: number
  fins_excluded_unknown_density: number
  neutral_mass_kg: number
  cg_m: number[]
  cb_m: number[]
  inertia_diag_kg_m2: number[]
  budget?: MassBudgetRow[]
  model_scope?: {
    status: string
    included: string[]
    excluded: string[]
    warning_tr: string
  }
}

export interface HydrostaticProps {
  weight_n: number
  buoyancy_n: number
  net_force_n: number
  equilibrium_margin: number
  gm_submerged_m: number
  gm_stable: boolean
  draft_m: number | null
}

export interface HydrodynamicsProps {
  added_mass_diag_kg: number[]
  munk_kg: number
}

export interface StabilityProps {
  u0_mps: number
  xcp_pitch_m: number | null
  xcp_yaw_m: number | null
  caliber_pitch: number | null
  caliber_yaw: number | null
  stable_pitch: boolean | null
  stable_yaw: boolean | null
}

export interface PropulsionProps {
  type: string
  diameter_m: number
  hub_diameter_m: number
  pitch_m: number
  blades: number
  max_rpm: number
  motor_power_w: number
  motor_efficiency: number
  operating_speed_mps: number
  full_throttle: {
    thrust_n: number
    rpm: number
    advance_ratio: number
    power_w: number
    ct: number
    cq: number
    torque_nm?: number
    useful_power_w?: number
    shaft_power_w?: number
  }
}

export interface Properties {
  geometry: GeometryProps
  mass: MassProps
  hydrostatic: HydrostaticProps
  hydrodynamics: HydrodynamicsProps
  surface?: { roughness_m: number }
  stability?: StabilityProps | null
  propulsion?: PropulsionProps | null
}

export interface Profile {
  x: number[]
  r: number[]
  L: number
  D_max: number
}

export type Vec3 = [number, number, number]
export type Vec6 = [number, number, number, number, number, number]

export interface StlImportStats {
  n_triangles: number
  volume_m3: number
  wetted_area_m2: number
  bbox_m: [number, number, number]
  centroid_m: Vec3
  closed: boolean
  flipped_normals: boolean
}

export interface StlGeometry {
  L: number
  D_max: number
  nose_ratio: number
  tail_ratio: number
  nose_shape: number
  tail_shape: number
  base_radius: number
}

export interface StlImportResult {
  stats: StlImportStats
  geometry: StlGeometry
  fit: {
    volume_err_pct: number
    r_rms_rel: number
    diameter_err_pct: number
  }
  profile: { x: number[]; r: number[] }
  transform: {
    matrix: number[]
    offset: Vec3
    center: Vec3
    axis: number
    flipped: boolean
  }
  scale_f: number
}

export interface SimCfg {
  duration: number
  scenario_duration_s?: number | null
  dt: number
  p0: Vec3
  euler0: Vec3
  nu0: Vec6
  current: Vec3
  thrust_n: number
  thrust_profile?: [number, number][] | null
  stop_on_event?: boolean
  drag_on: boolean
  max_points: number
  scenario?: string | null
}

export interface SimEvent {
  t: number
  name: string
}

export interface SimMeta {
  n_steps: number
  n_points: number
  stride: number
  dt: number
  duration: number
  wall_time_s: number
  drag_on: boolean
  thrust_n: number
  thrust_profile_used?: boolean
  events?: SimEvent[]
  stop_reason?: string | null
  scenario_key?: string | null
  scenario_label?: string | null
  controller_active?: boolean
  wall_time_limit_ok: boolean
}

export interface SimResult {
  t: number[]
  eta: number[][]
  quat: number[][]
  nu: number[][]
  energy: number[]
  meta: SimMeta
}

export type WsMsg =
  | { type: 'progress'; phase: string }
  | { type: 'result'; meta: SimMeta }
  | { type: 'chunk'; t: number[]; eta: number[][]; quat: number[][]; nu: number[][]; energy: number[] }
  | { type: 'done' }
  | { type: 'error'; detail: string }

export interface Pose {
  p: Vec3
  q: [number, number, number, number]
}

export type CompareChannel = 'x_m' | 'z_m' | 'theta_rad' | 'u_mps'

export interface ChannelMetrics {
  rmse: number
  nrmse: number | null
  r2: number | null
}

export interface CompareSeries {
  t: number[]
  x_m?: number[]
  z_m?: number[]
  theta_rad?: number[]
  u_mps?: number[]
}

export interface CompareResult {
  channels: CompareChannel[]
  exp: CompareSeries
  sim: CompareSeries
  metrics: Partial<Record<CompareChannel, ChannelMetrics>>
  model_error_pct: number | null
  overlap: { t0: number; t1: number; n_points: number }
  meta: SimMeta
}

export type SweepMode = 'properties' | 'simulate'

export interface SweepColumn {
  key: string
  label: string
  unit: string
}

export type SweepRow = Record<string, number>

export interface SweepMeta {
  count: number
  start: number
  stop: number
  wall_time_s: number
  duration: number | null
  thrust_n: number | null
}

export interface SweepResult {
  param: string
  mode: SweepMode
  columns: SweepColumn[]
  rows: SweepRow[]
  meta: SweepMeta
  /** Adds: kolon anahtarı -> { label, unit }. Eski alanlar korunur. */
  column_meta?: Record<string, { label: string; unit: string }>
}

export interface UpdateTracePoint {
  step: number
  err: number
  [key: string]: number
}

export interface UpdateResult {
  params: string[]
  method: string
  holdout: boolean
  before: Record<string, number>
  after: Record<string, number>
  error_before_pct: number
  error_after_pct: number
  error_before_train_pct: number | null
  error_after_train_pct: number | null
  n_evals: number
  trace: UpdateTracePoint[]
  exp: CompareSeries
  sim_before: CompareSeries
  sim_after: CompareSeries
  metrics_before: Partial<Record<CompareChannel, ChannelMetrics>>
  metrics_after: Partial<Record<CompareChannel, ChannelMetrics>>
  meta: SimMeta
}

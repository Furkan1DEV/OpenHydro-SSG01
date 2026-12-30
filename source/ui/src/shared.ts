export { PARAM_INFO, METRIC_INFO, GOOD_DIRECTION_LABEL, displayUnit } from './metricInfo'
export type { MetricInfo } from './metricInfo'

export const PLOT_COLORS = [  '#49b6d9',
  '#58a6ff',
  '#ff7a59',
  '#3fb950',
  '#d2a8ff',
  '#f2cc60',
]

export function fmt(v: number | null | undefined, d = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  return v.toFixed(d)
}

export interface SweepParamDef {
  key: string
  label: string
  unit?: string
  min: number
  max: number
  step: number
  decimals: number
}

export const SWEEP_PARAMS: SweepParamDef[] = [
  { key: 'L', label: 'Boy (L)', unit: 'm', min: 0.3, max: 2, step: 0.01, decimals: 2 },
  { key: 'D_max', label: 'Çap (D)', unit: 'm', min: 0.04, max: 0.4, step: 0.005, decimals: 3 },
  { key: 'nose_ratio', label: 'Burun oranı', min: 0, max: 0.6, step: 0.01, decimals: 2 },
  { key: 'tail_ratio', label: 'Kuyruk oranı', min: 0, max: 0.5, step: 0.01, decimals: 2 },
  { key: 'base_radius', label: 'Kuyruk yarıçapı', unit: 'm', min: 0, max: 0.06, step: 0.001, decimals: 3 },
  { key: 'nose_shape', label: 'Burun formu (n)', min: 1, max: 5, step: 0.1, decimals: 1 },
  { key: 'tail_shape', label: 'Kuyruk formu (m)', min: 1, max: 5, step: 0.1, decimals: 1 },
  { key: 'wall_thickness_m', label: 'Et kalınlığı', unit: 'm', min: 0.001, max: 0.012, step: 0.0005, decimals: 4 },
  { key: 'shell_density_kg_m3', label: 'Kabuk yoğunluğu', unit: 'kg/m³', min: 600, max: 2400, step: 10, decimals: 0 },
  { key: 'cd_x', label: 'Cd eksenel', min: 0.05, max: 1.5, step: 0.01, decimals: 2 },
  { key: 'cd_n', label: 'Cd çapraz akış', min: 0.3, max: 2.5, step: 0.05, decimals: 2 },
  { key: 'rho', label: 'Su yoğunluğu', unit: 'kg/m³', min: 997, max: 1030, step: 1, decimals: 0 },
]

export function sweepParamDef(key: string): SweepParamDef {
  const found = SWEEP_PARAMS.find((p) => p.key === key)
  if (!found) throw new Error(`bilinmeyen tarama alanı: ${key}`)
  return found
}

export function cellFmt(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—'
  const a = Math.abs(v)
  if (a === 0) return '0'
  if (a >= 100) return v.toFixed(1)
  if (a >= 1) return v.toFixed(3)
  if (a >= 0.01) return v.toFixed(4)
  return v.toFixed(6)
}

/** type=number alanlari icin: bos veya gecersiz ara yazimda ('' , '-' , '1e')
 *  durum DEGISMEZ; negatif degerler klavyeyle girilebilir. Gecerliyse sayi.
 *  '-0', '-0.' gibi eksi isaretli sifir ara yazimlari da durumu degistirmez;
 *  aksi halde React "0" yazip eksiyi silerdi. */
export function numInput(raw: string): number | null {
  const t = raw.trim()
  if (t === '') return null
  const v = Number(t)
  if (!Number.isFinite(v)) return null
  if (v === 0 && t.startsWith('-')) return null
  return v
}

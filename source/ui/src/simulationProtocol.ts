import type { SimResult, WsMsg } from './types'

const object = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const numbers = (v: unknown): v is number[] => Array.isArray(v) && v.every((x) => typeof x === 'number' && Number.isFinite(x))
const rows = (v: unknown, width: number, n: number): boolean =>
  Array.isArray(v) && v.length === n && v.every((r) => numbers(r) && r.length === width)

export function validSamples(v: unknown): v is Omit<SimResult, 'meta'> {
  if (!object(v) || !numbers(v.t) || !numbers(v.energy) || !v.t.length || v.t.length > 5001) return false
  const times = v.t
  return v.energy.length === v.t.length && rows(v.eta, 6, v.t.length) &&
    rows(v.quat, 4, v.t.length) && rows(v.nu, 6, v.t.length) &&
    times.every((t, i) => t >= 0 && (i === 0 || t > times[i - 1]))
}

export function readSimMessage(value: unknown): WsMsg {
  if (!object(value)) throw new Error('Sunucudan bozuk mesaj')
  switch (value.type) {
    case 'progress':
      if (typeof value.phase === 'string') return value as unknown as WsMsg
      break
    case 'result':
      if (object(value.meta)) return value as unknown as WsMsg
      break
    case 'chunk':
      if (validSamples(value)) return value as unknown as WsMsg
      break
    case 'error':
      if (typeof value.detail === 'string') return value as unknown as WsMsg
      break
    case 'done': return { type: 'done' }
  }
  throw new Error('Sunucudan bozuk veya desteklenmeyen mesaj')
}

import { useCallback, useState } from 'react'
import { useTaskScope } from './useTaskScope'
import { runUpdate } from './api'
import type { DesignSpec, SimCfg, UpdateResult } from './types'

export type UpdateStatus = 'idle' | 'busy' | 'done' | 'error'

export interface HoldoutFile {
  name: string
  text: string
}

export const ESTIMABLE_PARAMS: { key: string; label: string }[] = [
  { key: 'cd_x', label: 'Cd eksenel' },
  { key: 'cd_n', label: 'Cd çapraz akış' },
  { key: 'shell_density_kg_m3', label: 'Kabuk yoğunluğu' },
  { key: 'wall_thickness_m', label: 'Et kalınlığı' },
]

export const UPDATE_METHODS: { key: string; label: string }[] = [
  { key: 'least_squares', label: 'En küçük kareler (önerilen)' },
  { key: 'coordinate', label: 'Koordinat arama' },
]

export function useUpdate() {
  const [params, setParams] = useState<string[]>(['cd_x', 'cd_n'])
  const [method, storeMethod] = useState('least_squares')
  const [holdout, setHoldout] = useState<HoldoutFile | null>(null)
  const [result, setResult] = useState<UpdateResult | null>(null)
  const [status, setStatus] = useState<UpdateStatus>('idle')
  const [error, setError] = useState<string | null>(null)
  const { begin, invalidate } = useTaskScope()

  const clear = useCallback(() => {
    invalidate()
    setResult(null)
    setError(null)
    setStatus('idle')
  }, [invalidate])

  const setMethod = useCallback((value: string) => {
    clear()
    storeMethod(value)
  }, [clear])

  const toggle = useCallback((key: string) => {
    clear()
    setParams((p) => (p.includes(key) ? p.filter((k) => k !== key) : [...p, key]))
  }, [clear])

  const loadHoldout = useCallback((file: File) => {
    clear()
    setHoldout(null)
    const task = begin()
    if (file.size > 4_000_000) {
      setError('CSV dosyası en fazla 4 MB olabilir')
      return
    }
    file
      .text()
      .then((text) => { if (task.live()) setHoldout({ name: file.name, text }) })
      .catch(() => { if (task.live()) setError(`${file.name} okunamadı`) })
  }, [begin, clear])

  const clearHoldout = useCallback(() => { clear(); setHoldout(null) }, [clear])

  const run = useCallback(
    async (spec: DesignSpec, cfg: SimCfg, csv: string | null) => {
      if (!csv || params.length === 0) return
      const task = begin()
      setStatus('busy')
      setResult(null)
      setError(null)
      try {
        const r = await runUpdate(
          spec, cfg, csv, params, method, holdout ? holdout.text : null,
          task.signal,
        )
        if (!task.live()) return
        setResult(r)
        setStatus('done')
      } catch (e) {
        if (!task.live()) return
        setError((e as Error).message)
        setStatus('error')
      }
    },
    [params, method, holdout, begin],
  )

  return {
    params, toggle, method, setMethod, holdout, loadHoldout, clearHoldout,
    result, status, error, run, clear,
  }
}

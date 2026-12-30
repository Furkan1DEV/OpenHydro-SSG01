import { useCallback, useState } from 'react'
import { useTaskScope } from './useTaskScope'
import { runSweep, sweepRequest } from './api'
import type { DesignSpec, SimCfg, SweepMode, SweepResult } from './types'

export type SweepStatus = 'idle' | 'busy' | 'done' | 'error'

export interface SweepForm {
  param: string
  start: number
  stop: number
  count: number
  mode: SweepMode
  duration: number
  thrust_n: number
}

export const DEFAULT_SWEEP_FORM: SweepForm = {
  param: 'L',
  start: 0.7,
  stop: 1.1,
  count: 11,
  mode: 'properties',
  duration: 10,
  thrust_n: 0.2,
}

export function useSweep() {
  const [form, setForm] = useState<SweepForm>(DEFAULT_SWEEP_FORM)
  const [result, setResult] = useState<SweepResult | null>(null)
  const [status, setStatus] = useState<SweepStatus>('idle')
  const [error, setError] = useState<string | null>(null)
  const [input,setInput] = useState<ReturnType<typeof sweepRequest>|null>(null)
  const { begin, invalidate } = useTaskScope()

  const patch = useCallback((p: Partial<SweepForm>) => {
    invalidate()
    setResult(null)
    setError(null)
    setStatus('idle')
    setForm((f) => ({ ...f, ...p }))
  }, [invalidate])

  const run = useCallback(
    async (spec: DesignSpec, cfg: SimCfg) => {
      const task = begin()
      setStatus('busy')
      setResult(null)
      setError(null)
      try {
        const r = await runSweep(spec, cfg, form, task.signal)
        if (!task.live()) return
        setResult(r)
        setInput(sweepRequest(spec,cfg,form))
        setStatus('done')
      } catch (e) {
        if (!task.live()) return
        setError((e as Error).message)
        setStatus('error')
      }
    },
    [form, begin],
  )

  const clear = useCallback(() => {
    invalidate()
    setResult(null)
    setError(null)
    setStatus('idle')
  }, [invalidate])

  return { form, patch, result, status, error, run, clear, input:result?input:null }
}

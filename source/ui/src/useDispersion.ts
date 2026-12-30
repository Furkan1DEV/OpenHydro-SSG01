import { useCallback, useState } from 'react'
import { runDispersion } from './api'
import { useTaskScope } from './useTaskScope'
import type { DispersionSummary } from './api'
import type { DesignSpec, SimCfg } from './types'

export function useDispersion(spec: DesignSpec, cfg: SimCfg) {
  const [nRuns, storeRuns] = useState(40)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [summary, setSummary] = useState<DispersionSummary | null>(null)
  const { begin, invalidate } = useTaskScope()
  const clear = useCallback(() => {
    invalidate()
    setBusy(false)
    setError(null)
    setSummary(null)
  }, [invalidate])
  const setNRuns = useCallback((value: number) => { clear(); storeRuns(value) }, [clear])
  const run = useCallback(async () => {
    const task = begin()
    setBusy(true)
    setSummary(null)
    setError(null)
    try {
      const data = await runDispersion(spec, cfg, nRuns, 7, task.signal)
      if (task.live()) setSummary(data.summary)
    } catch (e) {
      if (task.live()) setError((e as Error).message)
    } finally {
      if (task.live()) setBusy(false)
    }
  }, [spec, cfg, nRuns, begin])
  return { nRuns, setNRuns, busy, error, summary, run }
}

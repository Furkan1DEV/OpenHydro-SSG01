import { useCallback, useState } from 'react'
import { useTaskScope } from './useTaskScope'
import { fetchSampleCsv, runCompare } from './api'
import type { CompareResult, DesignSpec, SimCfg } from './types'

export type CompareStatus = 'idle' | 'busy' | 'done' | 'error'

export interface CsvInfo {
  name: string
  rows: number
  channels: string[]
}

const KNOWN = ['t_s', 'x_m', 'z_m', 'theta_rad', 'theta_deg', 'u_mps']

function quickParse(name: string, text: string): CsvInfo {
  let header: string[] | null = null
  let rows = 0
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim()
    if (!line || line.startsWith('#')) continue
    const cells = line.split(',').map((c) => c.trim().toLowerCase())
    if (!header) {
      header = cells
      continue
    }
    rows++
  }
  if (!header) throw new Error('Boş dosya: başlık satırı yok')
  if (new Set(header).size !== header.length) throw new Error('Tekrarlanan sütun adı')
  if (header.includes('theta_rad') && header.includes('theta_deg')) {
    throw new Error('theta_rad ve theta_deg birlikte kullanılamaz')
  }
  if (!header.includes('t_s')) {
    throw new Error(`Başlıkta 't_s' yok (bulunan: ${header.join(', ')})`)
  }
  const unknown = header.find((h) => h && !KNOWN.includes(h))
  if (unknown) {
    throw new Error(`Bilinmeyen sütun: '${unknown}' (izinli: ${KNOWN.join(', ')})`)
  }
  const channels = header.filter((h) => h && h !== 't_s')
  if (channels.length === 0) {
    throw new Error('En az bir kanal gerekli: x_m, z_m, theta_rad, u_mps')
  }
  if (rows < 2) throw new Error(`En az 2 veri satiri gerekli (${rows} bulundu)`)
  return { name, rows, channels }
}

export function useCompare() {
  const [csvText, setCsvText] = useState<string | null>(null)
  const [info, setInfo] = useState<CsvInfo | null>(null)
  const [result, setResult] = useState<CompareResult | null>(null)
  const [status, setStatus] = useState<CompareStatus>('idle')
  const [error, setError] = useState<string | null>(null)
  const { begin, invalidate } = useTaskScope()

  const resetResult = useCallback(() => {
    invalidate()
    setResult(null)
    setError(null)
    setStatus('idle')
  }, [invalidate])

  const startLoad = useCallback(() => {
    resetResult()
    setCsvText(null)
    setInfo(null)
    return begin()
  }, [begin, resetResult])

  const applyCsv = useCallback((name: string, text: string) => {
    invalidate()
    setCsvText(null)
    setInfo(null)
    setResult(null)
    try {
      const parsed = quickParse(name, text)
      setCsvText(text)
      setInfo(parsed)
      setResult(null)
      setError(null)
      setStatus('idle')
    } catch (e) {
      setError((e as Error).message)
      setStatus('error')
    }
  }, [invalidate])

  const loadFile = useCallback(
    async (file: File) => {
      const task = startLoad()
      try {
        if (file.size > 4_000_000) throw new Error('CSV dosyası en fazla 4 MB olabilir')
        const text = await file.text()
        if (task.live()) applyCsv(file.name, text)
      } catch (e) {
        if (!task.live()) return
        applyCsv(file.name, '')
        setError((e as Error).message)
        setStatus('error')
      }
    },
    [applyCsv, startLoad],
  )

  const loadSample = useCallback(async () => {
    const task = startLoad()
    try {
      const text = await fetchSampleCsv(task.signal)
      if (task.live()) applyCsv('sample_e1.csv', text)
    } catch (e) {
      if (!task.live()) return
      applyCsv('sample_e1.csv', '')
      setError((e as Error).message)
      setStatus('error')
    }
  }, [applyCsv, startLoad])

  const run = useCallback(
    async (spec: DesignSpec, cfg: SimCfg) => {
      if (!csvText) return
      const task = begin()
      setStatus('busy')
      setResult(null)
      setError(null)
      try {
        const r = await runCompare(spec, cfg, csvText, task.signal)
        if (!task.live()) return
        setResult(r)
        setStatus('done')
      } catch (e) {
        if (!task.live()) return
        setError((e as Error).message)
        setStatus('error')
      }
    },
    [csvText, begin],
  )

  const clear = useCallback(() => {
    invalidate()
    setCsvText(null)
    setInfo(null)
    setResult(null)
    setError(null)
    setStatus('idle')
  }, [invalidate])

  return {
    csvText, info, result, status, error,
    loadFile, loadSample, run, clear, resetResult,
  }
}

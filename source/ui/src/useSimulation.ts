import { useCallback, useEffect, useRef, useState } from 'react'
import { simulateRest } from './api'
import { readSimMessage, validSamples } from './simulationProtocol'
import type { DesignSpec, SimCfg, SimMeta, SimResult, WsMsg } from './types'

export type SimStatus = 'idle' | 'connecting' | 'running' | 'done' | 'error'

export interface SimState {
  status: SimStatus
  phase: string | null
  result: SimResult | null
  error: string | null
}

const INITIAL: SimState = { status: 'idle', phase: null, result: null, error: null }

interface Chunks {
  t: number[]
  eta: number[][]
  quat: number[][]
  nu: number[][]
  energy: number[]
}

/** /ws/simulate akisi: parcali sonuc toplar; WS acilamazsa REST'e duser. */
export function useSimulation() {
  const [state, setState] = useState<SimState>(INITIAL)
  const wsRef = useRef<WebSocket | null>(null)
  const runIdRef = useRef(0)
  const restRef = useRef<AbortController | null>(null)

  useEffect(() => () => {
    runIdRef.current++
    wsRef.current?.close()
    restRef.current?.abort()
  }, [])

  const cancel = useCallback(() => {
    runIdRef.current++
    wsRef.current?.close()
    wsRef.current = null
    restRef.current?.abort()
    restRef.current = null
    setState(INITIAL)
  }, [])

  const run = useCallback((spec: DesignSpec, cfg: SimCfg) => {
    const runId = ++runIdRef.current
    wsRef.current?.close()
    restRef.current?.abort()
    setState({ status: 'connecting', phase: null, result: null, error: null })

    const chunks: Chunks = { t: [], eta: [], quat: [], nu: [], energy: [] }
    let meta: SimMeta | null = null
    let serverError: string | null = null
    let finished = false
    let computeStarted = false
    let requestSent = false
    let fallbackStarted = false

    const live = () => runIdRef.current === runId

    const fallbackRest = async () => {
      if (!live() || fallbackStarted) return
      fallbackStarted = true
      const abort = new AbortController()
      restRef.current = abort
      try {
        const res = await simulateRest(spec, cfg, abort.signal)
        if (!validSamples(res) || res.t.length < 2 || typeof res.meta !== 'object' || res.meta === null || Array.isArray(res.meta)) throw new Error('Eksik veya bozuk simülasyon sonucu')
        if (live()) setState({ status: 'done', phase: null, result: res, error: null })
      } catch (e) {
        if (live()) {
          setState({ status: 'error', phase: null, result: null, error: (e as Error).message })
        }
      }
    }

    const handle = (m: WsMsg) => {
      if (!live() || finished || serverError) return
      switch (m.type) {
        case 'progress':
          computeStarted = true
          setState((s) => ({ ...s, status: 'running', phase: m.phase }))
          break
        case 'result':
          computeStarted = true
          meta = m.meta
          setState((s) => ({ ...s, status: 'running', phase: 'stream' }))
          break
        case 'chunk':
          if (!meta || chunks.t.length + m.t.length > 5001 ||
              (chunks.t.length && m.t[0] <= chunks.t[chunks.t.length - 1])) {
            throw new Error('Sırasız simülasyon akışı')
          }
          chunks.t.push(...m.t)
          chunks.eta.push(...m.eta)
          chunks.quat.push(...m.quat)
          chunks.nu.push(...m.nu)
          chunks.energy.push(...m.energy)
          break
        case 'done':
          if (!meta || chunks.t.length < 2 ||
              [chunks.eta, chunks.quat, chunks.nu, chunks.energy].some((a) => a.length !== chunks.t.length)) {
            serverError = 'Eksik simülasyon akışı; sonucu yeniden çalıştırın.'
            setState({ status: 'error', phase: null, result: null, error: serverError })
            break
          }
          finished = true
          setState({
            status: 'done',
            phase: null,
            result: { ...chunks, meta },
            error: null,
          })
          break
        case 'error':
          serverError = m.detail
          setState({ status: 'error', phase: null, result: null, error: m.detail })
          break
      }
    }

    const proto = window.location.protocol === 'https:' ? 'wss' : 'ws'
    const url = `${proto}://${window.location.host}/ws/simulate`
    let ws: WebSocket
    try {
      ws = new WebSocket(url)
    } catch {
      void fallbackRest()
      return
    }
    wsRef.current = ws

    ws.onopen = () => {
      if (!live() || fallbackStarted || requestSent) { ws.close(); return }
      // Once delivery is attempted, do not automatically launch a second job.
      requestSent = true
      try { ws.send(JSON.stringify({ type: 'simulate', spec, ...cfg })) }
      catch { ws.close() }
    }
    ws.onmessage = (ev) => {
      if (!live() || finished || serverError || fallbackStarted) return
      try {
        handle(readSimMessage(JSON.parse(String(ev.data))))
      } catch {
        serverError = 'Sunucudan bozuk mesaj'
        if (live()) {
          setState({ status: 'error', phase: null, result: null, error: serverError })
        }
      }
    }
    ws.onerror = () => {
      /* kapanis yakalanir */
    }
    ws.onclose = () => {
      if (!live()) return
      wsRef.current = null
      if (!finished && !serverError) {
        if (computeStarted || requestSent) {
          setState({ status: 'error', phase: null, result: null,
            error: 'Hesap sırasında bağlantı kesildi. Yinelenen hesap başlatılmadı; yeniden çalıştırabilirsiniz.' })
        } else void fallbackRest()
      }
    }
  }, [])

  return { ...state, run, cancel }
}

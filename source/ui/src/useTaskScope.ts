import { useCallback, useEffect, useRef } from 'react'

/** Latest request owns the result; abort is transport-only, not worker cancellation. */
export function useTaskScope() {
  const scope = useRef<{ id: number; abort: AbortController | null }>({ id: 0, abort: null })
  const invalidate = useCallback(() => {
    scope.current.id++
    scope.current.abort?.abort()
    scope.current.abort = null
  }, [])
  useEffect(() => invalidate, [invalidate])
  const begin = useCallback(() => {
    invalidate()
    const id = scope.current.id
    const abort = new AbortController()
    scope.current.abort = abort
    return { signal: abort.signal, live: () => scope.current.id === id && !abort.signal.aborted }
  }, [invalidate])
  return { begin, invalidate }
}

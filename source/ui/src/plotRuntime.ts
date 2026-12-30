const owners = new WeakMap<HTMLDivElement, object>()

/** Plotly is loaded only when a graph mounts; no initial-page Plotly parser cost. */
export function mountPlot(
  el: HTMLDivElement, data: unknown[], layout: object, config: object,
  onError: (message: string | null) => void,
): () => void {
  let active = true
  const owner = {}
  owners.set(el, owner)
  let runtime: typeof import('plotly.js-dist-min')['default'] | null = null
  void import('plotly.js-dist-min').then(async ({ default: Plotly }) => {
    if (!active) return
    runtime = Plotly
    try {
      const axes = Object.fromEntries(Object.entries(layout).filter(([k])=>/^[xy]axis\d*$/.test(k)).map(([k,v])=>[k,{...v,gridcolor:'#dce2e7',zerolinecolor:'#8c9da9',tickfont:{...v.tickfont,color:'#435560'}}]))
      await Plotly.react(el, data, {...layout,...axes, paper_bgcolor:'#fff',plot_bgcolor:'#fff',font:{color:'#293f50',family:'Segoe UI, sans-serif',size:12}}, config)
      if (active) onError(null)
    } finally {
      // A pending render may finish after unmount. Do not purge a newer mount.
      if (!active && owners.get(el) === owner) Plotly.purge(el)
    }
  }).catch(() => { if (active) onError('Grafik yüklenemedi; sayfayı yenileyip yeniden deneyin.') })
  return () => {
    active = false
    if (owners.get(el) === owner) runtime?.purge(el)
  }
}

import { useEffect, useState } from 'react'

type Metric = {
  method: string
  k: number
  feasible: number
  hits: number
  empty: number
  mean_loss_J_per_m: number | null
  max_loss_J_per_m: number | null
}

type Candidate = {
  geometry_id: string
  water_id: number
  speed_target_mps: number
  u_final_mps: number
  specific_energy_J_per_m: number
  hybrid: number
  energy: number
  passed: number
}

type Selection = {
  water_id: number
  speed_target_mps: number
  method: string
  chosen_id: string | null
  oracle_J_per_m: number | null
}

type DecisionEvidenceData = {
  label_source: string
  speed_tolerance_mps: number
  snapshot_hash_verified: boolean
  v11: { list_count: number; metrics: Metric[] }
  v14: {
    list_count: number
    metrics: Metric[]
    energy_mae_J_per_m: Record<string, number>
    paired_gain_interval_J_per_m: [number, number]
  }
  exercise: { group: number; rows: Candidate[]; answers: Selection[] }
}

const methodNames: Record<string, string> = {
  denge: 'Denge hesabı', ML: 'Bağımsız ML', boyuna: 'Boyuna fizik', duzeltilmis: 'Boyuna fizik + ML düzeltmesi',
}
const fmt = (n: number | null) => n === null ? '—' : n.toLocaleString('tr-TR', { maximumFractionDigits: 6 })

function DecisionTable({ metrics, caption }: { metrics: Metric[]; caption: string }) {
  return <div className="ml-table-wrap"><table className="ml-score-table">
    <caption>{caption}</caption>
    <thead><tr><th scope="col">Yöntem</th><th scope="col">İlk aday</th><th scope="col">İlk üç</th>
      <th scope="col">İlk aday: boş</th><th scope="col">Ort. ek enerji [J/m]</th><th scope="col">En çok ek enerji [J/m]</th></tr></thead>
    <tbody>{metrics.filter((row) => row.k === 1).map((row) => {
      const topThree = metrics.find((metric) => metric.method === row.method && metric.k === 3)
      return <tr key={row.method}><th scope="row">{methodNames[row.method]}</th>
        <td>{row.hits}/{row.feasible}</td><td>{topThree ? `${topThree.hits}/${topThree.feasible}` : '—'}</td>
        <td>{row.empty}</td><td>{fmt(row.mean_loss_J_per_m)}</td><td>{fmt(row.max_loss_J_per_m)}</td></tr>
    })}</tbody>
  </table></div>
}

function DecisionReplay({ exercise, speed_tolerance_mps: tolerance }: DecisionEvidenceData) {
  const [water, setWater] = useState(0)
  const [speed, setSpeed] = useState(.6)
  const [showTruth, setShowTruth] = useState(false)
  const filterCase = (row: { water_id: number; speed_target_mps: number }) => row.water_id === water && row.speed_target_mps === speed
  const rows = exercise.rows.filter(filterCase).sort((a, b) => a.geometry_id.localeCompare(b.geometry_id))
  const answers = exercise.answers.filter(filterCase)
  return <details>
    <summary>On adaylı örneği kendin incele</summary>
    <p>Grup {exercise.group + 1} · Önce hedef hızdan en fazla {fmt(tolerance)} m/s sapan adayları tut.
      Ardından iki tahmin sütununda da kalan en düşük enerjiyi bul.</p>
    <p>
      <label>Su ortamı <select value={water} onChange={(event) => { setWater(Number(event.target.value)); setShowTruth(false) }}>
        <option value={0}>Tatlı su</option><option value={1}>Deniz suyu</option>
      </select></label>{' '}
      <label>Hedef hız <select value={speed} onChange={(event) => { setSpeed(Number(event.target.value)); setShowTruth(false) }}>
        {[.3, .6, .9, 1.2].map((value) => <option key={value} value={value}>{fmt(value)} m/s</option>)}
      </select></label>{' '}
      <button type="button" aria-pressed={showTruth} onClick={() => setShowTruth((value) => !value)}>
        {showTruth ? 'Benzetim sonucunu gizle' : 'Benzetim sonucunu göster'}
      </button>
    </p>
    <div className="ml-table-wrap"><table className="ml-score-table">
      <caption>{rows.length} gövde · dondurulmuş 12 s seyir tahminleri</caption>
      <thead><tr><th scope="col">Gövde kimliği</th><th scope="col">Tahmini hız [m/s]</th><th scope="col">Hız elemesi</th>
        <th scope="col">Fizik [J/m]</th><th scope="col">Düzeltmeli [J/m]</th>
        {showTruth && <><th scope="col">6-DOF enerji [J/m]</th><th scope="col">6-DOF görev</th></>}</tr></thead>
      <tbody>{rows.map((row) => <tr key={row.geometry_id}>
        <th scope="row">{row.geometry_id.replace('ssg01_p80_', '')}</th><td>{fmt(row.u_final_mps)}</td>
        <td>{Math.abs(row.u_final_mps - speed) <= tolerance ? 'Geçti' : 'Elendi'}</td>
        <td>{fmt(row.specific_energy_J_per_m)}</td><td>{fmt(row.hybrid)}</td>
        {showTruth && <><td>{fmt(row.energy)}</td><td>{row.passed ? 'Geçti' : 'Geçmedi'}</td></>}
      </tr>)}</tbody>
    </table></div>
    {showTruth && <ul>{answers.map((answer) => <li key={answer.method}>
      <b>{methodNames[answer.method]}:</b> {answer.chosen_id?.replace('ssg01_p80_', '') ?? 'Geçen ilk aday yok'}.{' '}
      Listede erişilebilen en düşük enerji: {fmt(answer.oracle_J_per_m)} J/m.
    </li>)}</ul>}
  </details>
}

export default function DecisionEvidence() {
  const [data, setData] = useState<DecisionEvidenceData | null>(null)
  const [error, setError] = useState(false)
  useEffect(() => {
    const abort = new AbortController()
    fetch('/api/evidence/decisions', { signal: abort.signal }).then(async (response) => {
      if (!response.ok) throw new Error('Evidence unavailable')
      const payload = await response.json() as DecisionEvidenceData
      if (!abort.signal.aborted) setData(payload)
    }).catch(() => { if (!abort.signal.aborted) setError(true) })
    return () => abort.abort()
  }, [])
  return <section className="ml-eval-card" aria-labelledby="decision-evidence-heading">
    <div className="ml-card-heading"><div>
      <h2 id="decision-evidence-heading">Tasarım seçimi · ayrılmış gövde listeleri</h2>
      <p>Bir tahminin daha az hata yapması ile seçilen adayın iyileşmesi ayrı ölçülür.</p>
    </div></div>
    {error && <p role="alert">Dondurulmuş seçim sonuçları okunamadı veya kaynak kimliği uyuşmadı.</p>}
    {!data && !error && <p role="status">Seçim sonuçları yükleniyor…</p>}
    {data && <>
      <p>Etiket: {data.label_source}. {data.snapshot_hash_verified && 'Sonuç dosyası SHA-256 ile doğrulandı.'}</p>
      <DecisionTable metrics={data.v11.metrics} caption={`${data.v11.list_count} liste · denge, ML ve boyuna model`} />
      <DecisionTable metrics={data.v14.metrics} caption={`${data.v14.list_count} ayrı liste · öğrenilmiş enerji düzeltmesi`} />
      <p>Enerji tahmini ortalama mutlak hatası: {fmt(data.v14.energy_mae_J_per_m.boyuna)} → {fmt(data.v14.energy_mae_J_per_m.duzeltilmis)} J/m.
        Eşleştirilmiş %95 aralık: {data.v14.paired_gain_interval_J_per_m.map(fmt).join('–')} J/m azalma.</p>
      <p>Ek enerji, geçen adayın listedeki en iyi geçen adaya göre farkıdır. Boş seçimler ayrıca sayılır.
        Sonuçlar belirtilen benzetim senaryolarına aittir; fiziksel ölçüm veya CFD etiketi kullanılmadı.</p>
      <DecisionReplay {...data} />
    </>}
  </section>
}

import { useEffect, useState } from 'react'

type Evidence = {
  source_hashes_verified: boolean
  ml: { rows: number; geometries: number; scores: Record<string, { mae_m: number; rmse_m: number; r2: number }> }
  historical_cfd: { water: string; total_drag_N: number; cd: number; speed_mps: number; saved_numerical_gates_pass: boolean }[]
}

type HardwareEvidence = {
  main_preserved_candidate: string
  short_route_candidate: string
  open_engineering_gates: string[]
  unallocated_600mm_lengths_mm: Record<string, number>
  final_vehicle_release: boolean
  energization_release: boolean
}

type EngineeringEvidence = {
  candidate: string
  source_hashes_verified: boolean
  visible_envelope_mm: number[]
  native_body_count: number
  joint_count: number
  user_parameter_count: number
  dependent_references: { nose_start_mm: number; assembly_length_mm: number }
  rotor: { candidate_swept_diameter_mm: number }
  missing_actual_mass_components: string[]
  open_engineering_gates: string[]
}

const LABELS: Record<string, string> = {
  conditional_median: 'Su ve hıza özel medyan',
  conditions_cad__extra_trees: 'ExtraTrees · koşul + CAD',
  conditions_cad_physics__extra_trees: 'ExtraTrees · koşul + CAD + fizik',
}
const format = (n: number) => n.toLocaleString('tr-TR', { maximumFractionDigits: 6 })

export default function DeliveryEvidence() {
  const [evidence, setEvidence] = useState<Evidence | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [hardware, setHardware] = useState<HardwareEvidence | null>(null)
  const [hardwareError, setHardwareError] = useState<string | null>(null)
  const [engineering, setEngineering] = useState<EngineeringEvidence | null>(null)
  const [engineeringError, setEngineeringError] = useState<string | null>(null)
  useEffect(() => {
    const abort = new AbortController()
    fetch('/api/evidence/delivery', { signal: abort.signal }).then(async (r) => {
      if (!r.ok) throw new Error('Donmuş sonuçlar okunamadı veya kaynak hash denetimi geçmedi.')
      return r.json() as Promise<Evidence>
    }).then(setEvidence).catch((e: unknown) => {
      if (!abort.signal.aborted) setError(e instanceof Error ? e.message : String(e))
    })
    fetch('/api/evidence/hardware', { signal: abort.signal }).then(async (r) => {
      if (!r.ok) throw new Error('H01 kaynak denetimi geçmedi; donanım kabul durumu gösterilemiyor.')
      return r.json() as Promise<HardwareEvidence>
    }).then(setHardware).catch((e: unknown) => {
      if (!abort.signal.aborted) setHardwareError(e instanceof Error ? e.message : String(e))
    })
    fetch('/api/evidence/engineering', { signal: abort.signal }).then(async (r) => {
      if (!r.ok) throw new Error('Güncel CAD kanıtı doğrulanamadı; önceki donanım kaydı güncel kabul edilemez.')
      return r.json() as Promise<EngineeringEvidence>
    }).then((value) => {
      if (!abort.signal.aborted) setEngineering(value)
    }).catch((e: unknown) => {
      if (!abort.signal.aborted) setEngineeringError(e instanceof Error ? e.message : String(e))
    })
    return () => abort.abort()
  }, [])
  return <section className="ml-eval-card" aria-labelledby="delivery-evidence-heading">
    <div className="ml-card-heading"><div>
      <h2 id="delivery-evidence-heading">18 Kasım · bağımsız denetlenen sonuçlar</h2>
      <p>Eski pilot tablosundan ayrı, dalışa özgü keşif değerlendirmesi ve tarihsel CFD kanıtı.</p>
    </div></div>
    {error && <p role="alert">{error}</p>}
    {!evidence && !error && <p>Kaynak hashleri denetleniyor…</p>}
    {evidence && <>
      <p>{evidence.ml.geometries} geometri, {evidence.ml.rows} dalış kaydı; her geometri tüm koşullarıyla dışarıda tutuldu. Kaynak dosya hashleri {evidence.source_hashes_verified ? 'doğrulandı' : 'doğrulanmadı'}.</p>
      <div className="ml-table-wrap"><table className="ml-score-table">
        <caption>Python 6-DOF arşivi · 12. saniye son derinlik hatası tahmini</caption>
        <thead><tr><th>Yöntem</th><th>MAE [m]</th><th>RMSE [m]</th><th>R²</th></tr></thead>
        <tbody>{Object.entries(LABELS).map(([key, label]) => {
          const score = evidence.ml.scores[key]
          return score && <tr key={key}><td>{label}</td><td>{format(score.mae_m)}</td><td>{format(score.rmse_m)}</td><td>{format(score.r2)}</td></tr>
        })}</tbody>
      </table></div>
      <p><b>Sonuç:</b> ExtraTrees'in koşullu medyana MAE üstünlüğü gösterilmedi. Arşiv üretici sürümleri farklıdır; bu tablo yeni kör test veya gerçek araç doğrulaması değildir. Model otomatik değiştirilmedi.</p>
      <div className="ml-table-wrap"><table className="ml-score-table">
        <caption>Tarihsel L15 · tek ağ · 0,60 m/s · yeni aday geometrinin sonucu değildir</caption>
        <thead><tr><th>Su</th><th>Sürükleme [N]</th><th>Cᴅ</th><th>Kayıtlı sayısal kapılar</th></tr></thead>
        <tbody>{evidence.historical_cfd.map((r) => <tr key={r.water}>
          <td>{r.water === 'seawater' ? 'Deniz suyu' : 'Tatlı su · 20 °C'}</td>
          <td>{format(r.total_drag_N)}</td><td>{format(r.cd)}</td><td>{r.saved_numerical_gates_pass ? '5/5 geçti' : 'Geçmedi'}</td>
        </tr>)}</tbody>
      </table></div>
      <p>Yeni katmanlı ağ kabul edilmedi; CFD tabanlı ML etiketi 0. Bu sayılar ağ bağımsızlığı, dönen pervane verimi veya fiziksel deney kanıtı değildir.</p>
    </>}
    <h3>20 Kasım · güncel CAD inceleme adayı</h3>
    {engineeringError && <p role="alert">{engineeringError}</p>}
    {!engineering && !engineeringError && <p>Güncel CAD arşivi ve bağımsız yeniden açma kaydı denetleniyor…</p>}
    {engineering && <>
      <p>{engineering.candidate}: {engineering.native_body_count} gövde, {engineering.joint_count} eklem, {engineering.user_parameter_count} kullanıcı parametresi. Kaynak kimlikleri {engineering.source_hashes_verified ? 'doğrulandı' : 'doğrulanmadı'}; bu canlı CAD bağlantısı veya fiziksel montaj kabulü değildir.</p>
      <p>Görünür montaj zarfı: {engineering.visible_envelope_mm.map(format).join(' × ')} mm. Boy referansı {format(engineering.dependent_references.assembly_length_mm)} mm, burun başlangıcı {format(engineering.dependent_references.nose_start_mm)} mm; burun sürücüsüne bağımlı olarak düzeltildi. Tam parametrik tasarım değildir.</p>
      <p>Pervane adayı örneklenmiş süpürme çapı {format(engineering.rotor.candidate_swept_diameter_mm)} mm; sürekli en büyük çap veya montaj açıklığı kabulü değildir. Varsayılan CAD malzemesi gerçek parça kütlesi sayılamaz: {engineering.missing_actual_mass_components.length} görünür bileşen grubu için doğrulanmış kütle girdisi eksik.</p>
      <p><b>{engineering.open_engineering_gates.length} mühendislik kapısı açık.</b> Gerçek kütle/CG/atalet ve kapalı deplasman bilinmiyor. Enerjilendirme, yeni CFD çözücüsü ve üretim ML izni verilmedi. Eski CFD/ML sonuçları bu adaya aktarılmadı.</p>
    </>}
    <h3>19 Kasım · tarihsel v21 kablo kaydı — güncel montaj değil</h3>
    {hardwareError && <p role="alert">{hardwareError}</p>}
    {!hardware && !hardwareError && <p>H01 kaynak hashleri denetleniyor…</p>}
    {hardware && <>
      <p>Korunan ana aday {hardware.main_preserved_candidate}; {hardware.short_route_candidate} yalnız dört kısa kablo senaryosudur. Kaynak makbuzu ve beş birincil JSON doğrulandı; bu yeni CAD veya fiziksel denetim değildir.</p>
      <p><b>{hardware.open_engineering_gates.length} mühendislik kapısı açık.</b> Araç kabulü: {hardware.final_vehicle_release ? 'verilmiş' : 'verilmedi'}; enerjilendirme izni: {hardware.energization_release ? 'verilmiş' : 'verilmedi'}. Tam gerçek kütle/CG/atalet ve kabul edilmiş CB yok; bu adayın CFD/ML etiketi yok.</p>
      <p>600 mm kabloda yerleşmemiş uzunluklar: {Object.entries(hardware.unallocated_600mm_lengths_mm).map(([key, value]) => `${key}: ${format(value)} mm`).join('; ')}. Üretici büküm yarıçapı ve uzunluk datumu teyitsizdir. Kısa rota temizliği tam harness kabulü değildir.</p>
    </>}
  </section>
}

import { useEffect, useState } from 'react'
import DeliveryEvidence from './DeliveryEvidence'
import DecisionEvidence from './DecisionEvidence'

type Score = { mae: number; rmse: number; r2: number | null }
type DiveStudy = {
  training: { rows: number; geometries: number }
  holdout: { rows: number; geometries: number }
  logo_dive: { rows: number; models: Record<string, { mae_m: number }> }
  holdout_dive: { rows: number; models: Record<string, { mae_m: number }> }
}
type Pilot = {
  status: string
  dataset_version: string
  rows: number
  geometry_groups: number
  validation: string
  label_scope: string
  dataset_sha256: string
  feature_count: number
  targets: string[]
  models: Record<string, Record<string, Score>>
  limits: string[]
  excluded_claims: string[]
  dive_study?: DiveStudy | null
}

const TARGETS: Record<string, { label: string; unit: string }> = {
  horizontal_path_length_m: { label: 'Yatay ilerleme mesafesi', unit: 'm' },
  u_final_mps: { label: 'Son ileri hız', unit: 'm/s' },
  theta_max_abs_deg: { label: 'En büyük mutlak yunuslama', unit: '°' },
  heading_error_deg: { label: 'Dönüş sonu başlık hatası', unit: '°' },
  depth_error_m: { label: 'Son derinlik hatası', unit: 'm' },
  yaw_excursion_deg: { label: 'En büyük yaw sapması', unit: '°' },
  yaw_overshoot_deg: { label: 'Yaw hedef aşımı', unit: '°' },
  body_yaw_rate_max_deg_s: { label: 'En büyük gövde yaw hızı', unit: '°/s' },
  yaw_fin_saturation_fraction: { label: 'Sapma kanatçığı doyum oranı', unit: 'yüzde puan' },
  pitch_fin_saturation_fraction: { label: 'Yunuslama kanatçığı doyum oranı', unit: 'yüzde puan' },
}
const MODELS: Record<string, string> = {
  median_baseline: 'Medyan tabanı', ridge: 'Ridge doğrusal model',
  extra_trees: 'ExtraTrees',
}

function number(value: number, unit: string): string {
  const digits = Math.abs(value) < 0.1 ? 4 : 3
  return `${value.toFixed(digits).replace('.', ',')} ${unit}`
}

function scoreValue(target: string, score: number, unit: string): string {
  const fractionTargets = new Set([
    'yaw_fin_saturation_fraction', 'pitch_fin_saturation_fraction',
  ])
  return fractionTargets.has(target)
    ? `${(score * 100).toFixed(2).replace('.', ',')} ${unit}`
    : number(score, unit)
}

function bestModelForTarget(
  models: Pilot['models'], target: string,
): string | null {
  return Object.entries(models)
    .filter(([, metrics]) => Number.isFinite(metrics[target]?.mae))
    .sort((a, b) => a[1][target].mae - b[1][target].mae)[0]?.[0] ?? null
}

export default function MlPilotStage() {
  const [blind,setBlind] = useState<{fit_geometries:number;cal_geometries:number;locked_holdout_geometries:number;mean_v3_vs_v2_pct:number;targets_v3_beats_v2:number;receipt_path:string;receipt_sha256:string} | null>(null)
  const [blindError,setBlindError] = useState(false)
  useEffect(() => {
    const ctrl = new AbortController()
    fetch('/api/ml/holdout-v3', {signal:ctrl.signal}).then(async r => {
      if (!r.ok) throw new Error('Historical test unavailable')
      const result = await r.json()
      if (!ctrl.signal.aborted) setBlind(result)
    }).catch(() => { if (!ctrl.signal.aborted) setBlindError(true) })
    return () => ctrl.abort()
  }, [])
  const [pilot, setPilot] = useState<Pilot | null>(null)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => {
    let live = true
    fetch('/api/ml/pilot').then(async (response) => {
      if (!response.ok) throw new Error(await response.text())
      return response.json() as Promise<Pilot>
    }).then((result) => { if (live) setPilot(result) })
      .catch((reason: unknown) => {
        if (live) setError(reason instanceof Error ? reason.message : String(reason))
      })
    return () => { live = false }
  }, [])

  const targets = pilot?.targets ?? []
  return (
    <section className="ml-study-stage" aria-labelledby="ml-study-title">
      <header className="ml-study-heading">
        <div>
          <span className="eyebrow">FİZİK + MAKİNE ÖĞRENMESİ</span>
          <h1 id="ml-study-title">Yeni geometride tahmin hatası</h1>
          <p>Hedefler Python 6-DOF <TermHelp term="6-DOF"/> hareket simülasyonundan gelir. Tahmin hatası ve tasarım seçimi ayrı değerlendirilir.</p>
        </div>
      </header>

      <section className="ml-eval-card"><h2>V3 · Tarihsel dış geometri testi</h2>
        {blind ? <><p><strong>{blind.locked_holdout_geometries} dış geometride</strong> V3, {blind.targets_v3_beats_v2} hedefte V2’den daha düşük ortalama mutlak hata verdi. Hedef başına MAE azalışlarının ortalaması %{blind.mean_v3_vs_v2_pct.toFixed(2).replace('.',',')}.</p>
        <p>Eğitim: {blind.fit_geometries} geometri · kalibrasyon: {blind.cal_geometries} · tarihsel dış test: {blind.locked_holdout_geometries}. Bu geometri grubu önceki çalışmalarda kullanıldı; yeni ve daha önce görülmemiş bir test olarak sayılmaz.</p>
        <details><summary>Sonucun kaynağı <TermHelp term="SHA-256"/></summary><p style={{overflowWrap:'anywhere'}}>{blind.receipt_path}<br />SHA-256: {blind.receipt_sha256}</p></details></> : <p role="status">{blindError ? 'Dış test makbuzu okunamadı.' : 'Dış test makbuzu yükleniyor…'}</p>}
      </section>
      <DecisionEvidence />
      <DeliveryEvidence />

      {error && <div className="error-bar">ML pilotu yüklenemedi: {error}</div>}
      {!pilot && !error && <div className="ml-loading">Pilot raporu yükleniyor…</div>}
      {pilot && <>
        <h2>Önceki keşif pilotu · {pilot.dataset_version}</h2>
        <div className="ml-facts-grid">
          <article><span>Simülasyon kaydı</span><b>{pilot.rows}</b><small>etiket satırı</small></article>
          <article><span>Farklı gövde</span><b>{pilot.geometry_groups}</b><small>LOGO grubu</small></article>
          <article><span>Model girdisi</span><b>{pilot.feature_count}</b><small>özellik</small></article>
          <article><span>Tahmin hedefi</span><b>{targets.length}</b><small>hareket özeti</small></article>
        </div>

        <div className="ml-eval-card">
          <div className="ml-card-heading">
            <div><h2>Geometri dışarıda bırakılarak değerlendirme <TermHelp term="LOGO"/></h2>
              <p>Her turda bir gövdenin tüm koşulları testte tutuldu. Aynı geometri eğitim ve test tarafına bölünmedi.</p></div>
            <span>LOGO · en düşük MAE vurgulu</span>
          </div>
          <div className="ml-table-wrap">
            <table className="ml-score-table">
              <thead><tr><th>Tahmin hedefi</th><th>Model <TermHelp term="ExtraTrees"/></th>{['R²','MAE','RMSE'].map(k=><th key={k}>{k} <TermHelp term={k}/></th>)}</tr></thead>
              <tbody>{targets.flatMap((target) => {
                const label = TARGETS[target] ?? { label: target, unit: '' }
                const best = bestModelForTarget(pilot.models, target)
                return Object.entries(MODELS).map(([key, name]) => {
                  const score = pilot.models[key]?.[target]
                  if (!score) return null
                  return <tr key={`${target}-${key}`} className={key === best ? 'ml-best-row' : ''}>
                    <td>{label.label}</td><td>{name}</td>
                    <td>{score.r2 == null ? '—' : score.r2.toFixed(3).replace('.', ',')}</td>
                    <td>{scoreValue(target, score.mae, label.unit)}</td>
                    <td>{scoreValue(target, score.rmse, label.unit)}</td>
                  </tr>
                })
              })}</tbody>
            </table>
          </div>
          <div className="ml-explain-grid">
            <p><b>R²</b> test çıktılarındaki değişkenliğin ne kadarının tahminle açıklandığını gösterir. Tek başına yeterli değildir; hata büyüklüğü MAE ve RMSE ile birlikte okunmalıdır.</p>
            <p><b>MAE</b> ortalama mutlak hatadır; <b>RMSE</b> büyük hataları daha fazla cezalandırır. Birimleri hedef değişkenle aynıdır.</p>
          </div>
        </div>

        <div className="ml-warning-card">
          <h2>Bu sonuç neyi gösteriyor?</h2>
          <p><b>Şimdilik:</b> 10 geometriye ait 240 adet 12 saniyelik Python 6-DOF kaydı, geometri bazlı LOGO ile değerlendiriliyor. Satır vurgusu her hedefte en düşük ortalama mutlak hatayı veren modeli gösterir; tek bir model tüm hedeflerde en iyi değildir.</p>
          <p>Bu tablo 240 kayıtlı pilotun geometri bazlı çapraz doğrulamasını gösterir. Etiketler hareket simülasyonundan gelir. Dairesel başlık hatasında doğrusal R² raporlanmaz.</p>
          <details><summary>Modelin geçerlilik sınırları</summary>
            <ul>{pilot.limits.map((item) => <li key={item}>{item}</li>)}</ul>
          </details>
        </div>

        {pilot.dive_study && <DiveDepthEvidence study={pilot.dive_study} />}

        <footer className="ml-provenance">Sürüm: <code>{pilot.dataset_version}</code>. Veri özeti: SHA-256 <code>{pilot.dataset_sha256}</code>. Eğitim/analiz tekrarı: <code>scripts/train_ssg01_pilot_model.py</code>. Etiket kapsamı: {pilot.label_scope}.</footer>
      </>}
    </section>
  )
}

function DiveDepthEvidence({ study }: { study: DiveStudy }) {
  const evaluations = [
    { label: 'Geometri bazlı LOGO', ...study.logo_dive },
    { label: 'Önceden incelenmiş dış geometri değerlendirmesi', ...study.holdout_dive },
  ]
  return <div className="ml-eval-card">
    <div className="ml-card-heading">
      <div><h2>Dalışta son derinlik hatası</h2>
        <p>Ayrı çalışma, {study.training.geometries} geometriden {study.training.rows} simülasyonla eğitildi. Dış testte eğitimde kullanılmayan {study.holdout.geometries} geometrinin {study.holdout.rows} simülasyonu yer aldı.</p></div>
    </div>
    <div className="ml-table-wrap">
      <table className="ml-score-table">
        <thead><tr><th>Dalış kayıtları</th><th>Medyan MAE</th><th>Ridge MAE</th><th>ExtraTrees MAE</th></tr></thead>
        <tbody>{evaluations.map(({ label, rows, models }) => (
          <tr key={label}><td>{label} · {rows} koşu</td>
            {Object.keys(MODELS).map((model) => <td key={model}>
              {models[model] ? number(models[model].mae_m, 'm') : '—'}
            </td>)}
          </tr>
        ))}</tbody>
      </table>
    </div>
    <p>Hedef, 12. saniyedeki simülasyon derinliği ile hedef derinlik arasındaki işaretli farktır. Modeller tüm görevlerle eğitildi. Buradaki hatalar yalnız dalış kayıtlarından hesaplandı.</p>
    <p>Bu dış geometri sonuçları daha önce incelendi; sonraki model seçimi için açılmamış kör test sayılmaz. Yukarıdaki güncel koşullu medyan karşılaştırmasından ayrıdır.</p>
  </div>
}
import { TermHelp } from './TermHelp'

// Görev senaryoları (jüri sunumu): openhydro/core/scenarios.py ile
// anahtarlar ve değerler BİREBİR senkron tutulur. Backend `scenario`
// alanını görünce kendi overrides + kontrolörünü uygular; buradaki
// overrides yalnızca slider'ları senaryo değerleriyle güncellemek için.
//
// Koordinat (NED): z aşağı pozitif, euler0 içindeki θ>0 burun yukarı.
import type { SimCfg } from './types'

export interface Scenario {
  key: string
  label: string
  description: string
  /** Slider denklemleri: seçilince ilgili tüm alanlar güncellenir. */
  overrides: Partial<SimCfg>
  /** Backend kontrolör rozeti (Türkçe). */
  badge: string
  /** Rozet stili: 'pid' | 'open' */
  kind: 'pid' | 'open'
}

export const SCENARIOS: Scenario[] = [
  {
    key: 'depth_hold',
    label: 'Sabit derinlik görevi',
    description:
      'Araç 1 m derinlikte PID derinlik korumasıyla 1.0 m/s suya-göre hız hedefinde düz ilerler.',
    overrides: {
      duration: 30,
      p0: [0, 0, 1.0],
      euler0: [0, 0, 0],
      nu0: [0, 0, 0, 0, 0, 0],
      current: [0, 0, 0],
      thrust_n: 0,
      thrust_profile: null,
      stop_on_event: false,
      drag_on: true,
    },
    badge: 'Kontrol: derinlik koruma (PID)',
    kind: 'pid',
  },
  {
    key: 'depth_profile',
    label: 'Dalış-yükseliş profili',
    description:
      'Hedef derinlik 8 saniyede 3 m’ye iner, sonra 1 m’ye döner; yumuşak bir dalış-yükseliş izi çizer.',
    overrides: {
      duration: 30,
      p0: [0, 0, 1.0],
      euler0: [0, 0, 0],
      nu0: [0, 0, 0, 0, 0, 0],
      current: [0, 0, 0],
      thrust_n: 0,
      thrust_profile: null,
      stop_on_event: false,
      drag_on: true,
    },
    badge: 'Kontrol: derinlik profili (PID)',
    kind: 'pid',
  },
  {
    key: 'surface_ascent',
    label: 'Yüzeye çıkış',
    description:
      'İtki yok: pozitif denge payı (B > W) aracı 0,3 m derinlikten yüzeye taşır; ilk yüzey olayında sonuç kesilir.',
    overrides: {
      duration: 30,
      p0: [0, 0, 0.3],
      euler0: [0, 0, 0],
      nu0: [0, 0, 0, 0, 0, 0],
      current: [0, 0, 0],
      thrust_n: 0,
      thrust_profile: null,
      stop_on_event: true,
      drag_on: true,
    },
    badge: 'Açık döngü — yüzdürme ile çıkış',
    kind: 'open',
  },
  {
    key: 'against_current',
    label: 'Akıntıya karşı',
    description:
      '0.3 m/s ters akıntıda 1.2 m/s suya-göre hız hedefini korur; yaklaşık 0.9 m/s yer hızı beklenir.',
    overrides: {
      duration: 30,
      p0: [0, 0, 1.0],
      euler0: [0, 0, 0],
      nu0: [0, 0, 0, 0, 0, 0],
      current: [-0.3, 0, 0],
      thrust_n: 0,
      thrust_profile: null,
      stop_on_event: false,
      drag_on: true,
    },
    badge: 'Kontrol: derinlik koruma (PID)',
    kind: 'pid',
  },
  {
    key: 'controlled_turn',
    label: 'Kontrollü dönüş',
    description:
      'Araç 0,60 m/s hedef hızda 30° baş açısına yönelir; dikey fin sapması sınırlandırılarak derinlik ve yönelim birlikte korunur.',
    overrides: {
      duration: 18,
      p0: [0, 0, 1.0],
      euler0: [0, 0, 0],
      nu0: [0, 0, 0, 0, 0, 0],
      current: [0, 0, 0],
      thrust_n: 0,
      thrust_profile: null,
      stop_on_event: false,
      drag_on: true,
    },
    badge: 'Kontrol: yönelim + derinlik',
    kind: 'pid',
  },
  {
    key: 'stability_test',
    label: 'Kararlılık testi',
    description:
      '15° yunuslama sapmasına verilen yanıt incelenir. GM > 0 hidrostatik doğrultma eğilimini gösterir; dinamik kararlılık ayrıca değerlendirilir.',
    overrides: {
      duration: 12,
      p0: [0, 0, 1.0],
      euler0: [0, (15 * Math.PI) / 180, 0],
      nu0: [0, 0, 0, 0, 0, 0],
      current: [0, 0, 0],
      thrust_n: 0,
      thrust_profile: null,
      stop_on_event: false,
      drag_on: true,
    },
    badge: 'Açık döngü — pasif denge testi',
    kind: 'open',
  },
]

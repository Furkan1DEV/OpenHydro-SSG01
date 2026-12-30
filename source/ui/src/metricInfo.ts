/** Analiz sekmesindeki metriklerin ve tarama parametrelerinin sözlüğü.
 *
 *  Amaç: jüri/öğrenci ekranındaki her sayının ne olduğunu, birimini ve
 *  hangi yönde iyileştiğini tek yerde tutmak. Anahtarlar backend'deki
 *  sweep kolon adlarıyla birebir aynıdır (openhydro/api/sweep.py).
 */

export interface MetricInfo {
  key: string
  label: string
  unit: string
  formula: string
  meaning: string
  jury: string
  goodDirection: 'high' | 'low' | 'target' | 'none'
}

/** Tablo/eksen başlıklarında gösterilecek iyileşme yönü etiketi. */
export const GOOD_DIRECTION_LABEL: Record<MetricInfo['goodDirection'], string> = {
  high: 'Yüksek daha iyi',
  low: 'Düşük daha iyi',
  target: 'Hedefe yakın daha iyi',
  none: 'Tek başına iyi/kötü değil',
}

/** Boyutsuz birimler için görünen kısa gösterim. */
export function displayUnit(unit: string): string {
  if (!unit || unit === '–' || unit === '-') return 'boyutsuz (–)'
  return unit
}

export const METRIC_INFO: Record<string, MetricInfo> = {
  mass_kg: {
    key: 'mass_kg',
    label: 'Kütle',
    unit: 'kg',
    formula: 'm = m_kabuk + Σ m_bileşen',
    meaning:
      'Kabuk ve iç bileşenlerin (batarya, kart, denge ağırlığı…) toplam kütlesi. ' +
      'Kaldırma kuvveti hacimle, ağırlık ise bu kütleyle hesaplanır.',
    jury:
      'Kütle arttıkça araç daha fazla batar ve denge payı değişir; bu yüzden ' +
      'kütleyi sabit tutup şekli tarayarak etkisini ayrı görüyoruz.',
    goodDirection: 'none',
  },

  ld_ratio: {
    key: 'ld_ratio',
    label: 'L/D',
    unit: '–',
    formula: 'L/D = L / D_max',
    meaning:
      'Gövde boyunun en büyük çapa oranı (boyutsuz). Yüksek L/D daha ince ve ' +
      'uzun bir gövde demektir; sürtünme direnci azalır, verim artar.',
    jury:
      'L/D boy/çap oranıdır; ince ve uzun gövde suda daha az dirençle gider, ' +
      'ama yapısal olarak daha narin olur.',
    goodDirection: 'high',
  },

  net_force_n: {
    key: 'net_force_n',
    label: 'B−W',
    unit: 'N',
    formula: 'B − W = ρ·g·V − m·g',
    meaning:
      'Kaldırma kuvveti (B) eksi ağırlık (W). Pozitif = net kuvvet yukarı ' +
      '(yüzeye çıkar), negatif = batmaya eğilimli, sıfır = nötr denge.',
    jury:
      'B kaldırma, W ağırlıktır; fark sıfıra yakınsa araç nötr dengede kalır, ' +
      'pozitifse kendiliğinden yükselir, negatifse dibe gider.',
    goodDirection: 'target',
  },

  equilibrium_margin: {
    key: 'equilibrium_margin',
    label: 'Denge payı',
    unit: '–',
    formula: '|B − W| / W',
    meaning:
      'Net kuvvetin ağırlığa oranı (boyutsuz). 0 ideal nötr dengedir; ' +
      'pratikte |değer| ≤ 0,02 (yani %2) Dengeli kabul edilir.',
    jury:
      'Denge payı, kaldırma ile ağırlık arasındaki farkın ağırlığa oranıdır; ' +
      '%2’nin altındaysa araç nötr dengede sayılır.',
    goodDirection: 'target',
  },

  gm_submerged_m: {
    key: 'gm_submerged_m',
    label: 'GM',
    unit: 'm',
    formula: 'Tam batık: GM = KB − KG (BM = 0; KG, CB’den yukarı)',
    meaning:
      'Tam batık hâlde su yüzeyi alanı yoktur; BM = 0 olduğu için GM = KB − KG. ' +
      'GM > 0 başlangıç kararlılığı demektir; büyük GM sert/az salınımlı, ' +
      'küçük GM yumuşak/çok salınımlı olur.',
    jury:
      'Tam batık cisimde metasentr CB’dir; GM, CB ile CG arasındaki dikey ' +
      'mesafedir. Pozitifse araç devrilmeden doğrulur, çok büyükse gereksiz ' +
      'sert ve savurgan olur.',
    goodDirection: 'high',
  },

  wetted_area_m2: {
    key: 'wetted_area_m2',
    label: 'Islak alan',
    unit: 'm²',
    formula: 'A_ıslak = ∮ dA (suyla temas eden gövde yüzeyi)',
    meaning:
      'Suyla temas eden toplam gövde yüzeyi. Sürtünme direnci bu alanla ' +
      'büyür; aynı hacimde daha küçük ıslak alan daha verimlidir.',
    jury:
      'Islak alan suya değen yüzeyin toplamıdır; sürtünme direnci bununla ' +
      'artar, bu yüzden mümkün olduğunca küçük tutmaya çalışıyoruz.',
    goodDirection: 'low',
  },

  munk_kg: {
    key: 'munk_kg',
    label: 'Munk',
    unit: 'kg',
    formula: 'M = ½·(A33 − A11)·U²  →  N·m; taranan değer A33−A11 (kg)',
    meaning:
      'Eklenik kütle farkı A33−A11. Akan su, ince ve uzun gövdeyi burnunu ' +
      'çevirmeye zorlar (Munk momenti); büyüklük ve işaret kararlılık için ' +
      'kritiktir. Basınç merkezi (CP) ağırlık merkezinin (CG) arkasında kalmalıdır.',
    jury:
      'Munk etkisi, akan suyun uzun gövdeyi döndürme eğilimidir; burada ' +
      'A33−A11 farkını kg olarak görüyoruz, hızın karesiyle momente dönüşür ' +
      've kararlılığı bozabilir.',
    goodDirection: 'low',
  },

  // ---- simülasyon modu kolonları ----
  x_final_m: {
    key: 'x_final_m',
    label: 'İleri konum x',
    unit: 'm',
    formula: 'x_son = x(t_süre)',
    meaning:
      'Simülasyon süresi sonunda aracın ileri yönde aldığı yol. İtiş ile ' +
      'sürükleme dengesinin sonucudur.',
    jury:
      'Bu, seçilen süre sonunda aracın ne kadar ilerlediğidir; aynı itişte ' +
      'daha çok yol, daha düşük direnç demektir.',
    goodDirection: 'high',
  },

  dz_final_m: {
    key: 'dz_final_m',
    label: 'Derinlik Δz',
    unit: 'm',
    formula: 'Δz = z_son − z_başlangıç',
    meaning:
      'Dikey konum değişimi (aşağı pozitif). Pozitif değer batmayı, negatif ' +
      'değer yüzeye doğru yükselmeyi gösterir.',
    jury:
      'Bu, aracın dikey olarak ne kadar battığını veya yükseldiğini gösterir; ' +
      'sıfıra yakın değer düz seyir demektir.',
    goodDirection: 'none',
  },

  u_final_mps: {
    key: 'u_final_mps',
    label: 'Son hız u',
    unit: 'm/s',
    formula: 'u_son = u(t_süre)',
    meaning:
      'Simülasyon sonundaki ileri hız. İtiş kuvveti ile sürükleme kuvveti ' +
      'dengelendiğinde terminal hıza yaklaşır.',
    jury:
      'Bu, motor itişiyle ulaşılan son hızdır; aynı itişte hız ne kadar ' +
      'yüksekse gövdenin direnci o kadar düşüktür.',
    goodDirection: 'high',
  },

  theta_max_deg: {
    key: 'theta_max_deg',
    label: 'En büyük |θ|',
    unit: '°',
    formula: 'θ_max = max_t |θ(t)|',
    meaning:
      'Simülasyon boyunca yunuslama (pitch) açısının en büyük mutlak değeri. ' +
      'Küçük değer düz ve kararlı seyir demektir.',
    jury:
      'Bu, aracın burnunun yukarı-aşağı en fazla kaç derece sapıtığını ' +
      'gösterir; küçükse araç düz gider, büyükse dalgalanır veya dalar.',
    goodDirection: 'low',
  },
}

/** Tarama parametrelerinin kısa sözlüğü (SWEEP_PARAMS anahtarlarıyla aynı). */
export const PARAM_INFO: Record<string, { label: string; unit: string; meaning: string }> = {
  L: {
    label: 'Boy (L)',
    unit: 'm',
    meaning:
      'Burundan kuyruğa toplam gövde uzunluğu. L/D oranını, ıslak alanı ve ' +
      'kaldırma hacmini doğrudan etkiler.',
  },
  D_max: {
    label: 'Çap (D_max)',
    unit: 'm',
    meaning:
      'Gövdenin en büyük çapı. Hacim ve kaldırma kuvveti çapla hızla artar; ' +
      'L/D oranını da değiştirir.',
  },
  nose_ratio: {
    label: 'Burun oranı',
    unit: 'boyutsuz',
    meaning:
      'Burun şekillendirme bölgesinin gövde boyuna oranı (0–0,6). Büyük değer ' +
      'daha uzun ve sivri burun, küçük değer daha küt burun demektir.',
  },
  tail_ratio: {
    label: 'Kuyruk oranı',
    unit: 'boyutsuz',
    meaning:
      'Kuyruk daralma bölgesinin gövde boyuna oranı (0–0,5). Büyük değer ' +
      'daha uzun bir kuyruk konisi verir.',
  },
  base_radius: {
    label: 'Kuyruk yarıçapı',
    unit: 'm',
    meaning:
      'Kuyruk ucundaki düz tabanın yarıçapı. 0 = sivri kuyruk, büyük değer ' +
      'kesik (küt) kuyruk; taban direncini ve Munk davranışını etkiler.',
  },
  nose_shape: {
    label: 'Burun formu (n)',
    unit: 'boyutsuz',
    meaning:
      'Burun profilinin form üsteli (1 = konik). Büyüdükçe profil yuvarlaklaşır ' +
      've akış daha yumuşak buruna girer.',
  },
  tail_shape: {
    label: 'Kuyruk formu (m)',
    unit: 'boyutsuz',
    meaning:
      'Kuyruk profilinin form üsteli (1 = konik). Kuyruk daralmasının eğrisini ' +
      've akış ayrılmasını belirler.',
  },
  wall_thickness_m: {
    label: 'Et kalınlığı',
    unit: 'm',
    meaning:
      'Kabuk et kalınlığı (tipik 1–12 mm). Kabuk kütlesini ve mukavemeti ' +
      'belirler; kütle üzerinden dengeye yansır.',
  },
  shell_density_kg_m3: {
    label: 'Kabuk yoğunluğu',
    unit: 'kg/m³',
    meaning:
      'Kabuk malzemesinin yoğunluğu. Kabuk kütlesi ≈ kabuk hacmi × yoğunluk; ' +
      'malzeme seçiminin dengeye etkisini gösterir.',
  },
  cd_x: {
    label: 'Cd eksenel',
    unit: 'boyutsuz',
    meaning:
      'Eksenel (ileri yön) sürükleme katsayısı — boyutsuz. ' +
      'Cd = Fd / (0,5·ρ·A·v²); küçük değer az direnç, yüksek hız demektir.',
  },
  cd_n: {
    label: 'Cd çapraz akış',
    unit: 'boyutsuz',
    meaning:
      'Çapraz/yanal akıştaki sürükleme katsayısı — boyutsuz. Yalpa ve ' +
      'yunuslama sönümünü, dolayısıyla salınım söndürme hızını etkiler.',
  },
  rho: {
    label: 'Su yoğunluğu',
    unit: 'kg/m³',
    meaning:
      'Suyun yoğunluğu (tatlı su ≈ 1000, deniz suyu ≈ 1025 kg/m³). Kaldırma ' +
      'kuvvetini ve eklenik kütleyi ölçekler.',
  },
}

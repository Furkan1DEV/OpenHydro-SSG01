# OpenHydro SSG-01

**Sığ su gözlem aracı (SSG-01) için açık kaynak mühendislik tasarım stüdyosu, 6-DOF hareket simülatörü ve gövde seçimi araştırması.**

[![Canlı arayüz](https://img.shields.io/badge/canl%C4%B1%20aray%C3%BCz-openhydropublic.vercel.app-0f766e?style=for-the-badge)](https://openhydropublic.vercel.app)
[![Rapor](https://img.shields.io/badge/rapor-PDF-1d4ed8?style=flat-square)](report/SSG01_Rapor.pdf)
[![Ekler](https://img.shields.io/badge/ekler-PDF-6d28d9?style=flat-square)](report/SSG01_Ekler.pdf)

> **Canlı demo:** <https://openhydropublic.vercel.app>
> Tasarım, 6-DOF simülasyon, deney karşılaştırma/güncelleme, parametre analizi, OpenHydro-FV CFD, makine öğrenmesi ve kanıt panelleri tarayıcıdan denenebilir.

![OpenHydro tasarım arayüzü](assets/design.png)

## Bu depo ne içeriyor?

Bu çalışma, TÜBİTAK 2204-A 2026–2027 dönemi için hazırlanan **SSG-01** araştırma projesinin mühendislik yazılımını, açık erişimli tanıtım uygulamasını, nihai raporunu ve yeniden üretilebilir kanıtlarını bir araya getirir.

- **Araştırma sorusu:** Su altı aracı gövde seçiminde, duruştan kalkış (0 → hedef hız) dinamiğini hesaba katmak, sabit hız varsayımına göre seçim kaybını ve kuyruk riskini azaltır mı?
- **Aday havuzu:** 1.000 parametrik gövde; 100 liste × 4 hız (0,30–1,20 m/s) × 2 su ortamı = **800 karar**, **8.000 seyir**.
- **Yöntemler:** Sabit hız, K12 tabanı, F1 kinetik tabanı, kalkışlı 1-DOF fizik modeli ve gövdeli/öbekli ML düzeltmesi; referans, aynı hidrodinamik varsayımları paylaşan 120 s tam 6-DOF çözümü.
- **Ana bulgu:** Doğru ilk seçim **712/800 → 794/800** (%89,0 → %99,25); **82 kararda düzeltme, 0 kararda kötüleşme**; **0,01 J/m üstü riskli karar 64 → 0**; en büyük kayıp **0,2941 → 0,00756 J/m (~39 kat)**.
- **Ölçülebilir ek kanıtlar:** Eşleşmiş laminer dirençte (S7) **786/800**, eşleşmiş ortalama dirençte (S8) **793/800**, rampa-tutarlı seçiciyle 5 s'de **799/800**, ×3,707 itki ölçeklemesinde **791/800**; düzeltilmiş K12 **799/800**; düşük ve yüksek Re rejimlerinin ikisinde de lehte.
- **Fiziksel deney:** 1:5 ölçekli A/B baskı gövdelerde 5+5 ana hidrostatik tartım **+5,20 g** (bağımsız t testi; %95 GA **[4,07; 6,33] g**, t(8)=10,61, p=5,4×10⁻⁶); CAD beklentisi +6,59 g, belirsizlik bandı U(k=2)=±2,14 g içinde.

## Neden farklı?

Mevcut su altı aracı direnç çalışmaları genellikle tek gövdeyi, sabit seyir hızında veya tek bir akış koşulunda inceler. Bu projede:

1. **Kalkış ek enerjisi üç terime ayrılır:** atalet + ek kütle, düşük hızda direnç azalışı (negatif) ve düşük ilerleme oranında itici verim kaybı. 8.000 seyirlik hesapta medyan kalkış ek enerjisi 54,86 J'dir; bunun **%80,0'ı itici verim kaybından** gelir.
2. **Karar kalitesi ölçülür:** yalnız ortalama enerji değil; ilk seçim isabeti, koşullu seçim kaybı, 0,01 J/m üstü riskli karar sayısı ve en büyük kayıp birlikte raporlanır.
3. **Kritik yol uzunluğu x\*:** iki gövde çifti için kalkışlı değerlendirmenin sabit hıza göre ne zaman kazanmaya başladığını veren tanısal eşik türetilir.
4. **Açık ve dürüst sınırlar:** İtki modeli T200/ESC ölçümüyle kalibre edilmedi; kabul edilmiş CFD sayısı 0'dır; P005/FA01 bir ön çözümdür. Bu sınırlar raporda ve arayüzde açıkça yazılır.

## Canlı arayüzde neler yapılabilir?

| Sekme | Ne yapar? | Genel sunucu notu |
|---|---|---|
| **Tasarım** | Parametrik gövde, kabuk, iç elemanlar, kanatçıklar ve itki sistemi; canlı 3B gövde; hidrostatik, kütle, hidrodinamik ve stabilite çıktıları; dengeleme; STL/proje indirme; tasarım optimizasyonu | Tam çalışır |
| **Simülasyon** | 6-DOF hareket simülasyonu, yörünge/enerji grafikleri, senaryolar | REST üzerinden çalışır (genel demoda ≤30 s) |
| **Karşılaştırma** | Sentetik örnek deney CSV'si veya kendi CSV'nizle simülasyon–deney karşılaştırması; parametre kestirimi (Cd, kabuk) | Çalışır; sunucusuz hız sınırı: dt ≥ 10 ms, güncellemede ≤8 s / az değerlendirme |
| **Analiz** | Parametre taraması (ör. boy L); özellik veya simülasyon modu; eğriler ve tablo | Çalışır; simülasyon modunda nokta sayısı ≤6 |
| **CFD** | **OpenHydro-FV**: panel dış akışı + sınır tabakası momentum-integral çözücüsü; Cp/Cf/Cd, alan ağı önizlemesi, SU2 mesh dışa aktarma | OpenHydro-FV çalışır; SU2 ikilisi genel sunucuda yoktur |
| **Makine Öğrenmesi** | 10 geometri / 240 kayıtlık LOGO pilotu, V3 dış geometri testi, dalış çalışması, donmuş seçim kanıtları | Çalışır |

![Makine öğrenmesi paneli](assets/ml.png)

### Genel demo neden bazı yerlerde sınırlı?

Canlı site Vercel'in sunucusuz Python ortamında çalışır. Uzun süren Monte-Carlo, 120 s tam simülasyon, büyük taramalar ve yerel SU2 çözücüsü bu ortamda çalıştırılmaz; kısa/ kontrollü örnekler sunulur. Tam araştırma sürümü yerel ortamda `openhydro` paketiyle çalışır. Genel demoda yapılan sınırlamalar yanıtlarda ve arayüz mesajlarında açıktır.

## Hızlı başlangıç

### 1) Kendi bilgisayarınızda tam sürüm

Gereksinimler: Python 3.11+, Node.js 20+.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# API (http://127.0.0.1:8000)
python -m uvicorn openhydro.api.app:app --reload --host 127.0.0.1 --port 8000

# Ikinci terminal: arayuz (http://127.0.0.1:5173)
cd openhydro/ui
npm ci
npm run dev -- --host 127.0.0.1
```

Arayüz `/api` ve `/ws` isteklerini `127.0.0.1:8000` adresine yönlendirir. API belgeleri: <http://127.0.0.1:8000/docs>.

> Not: Tam `openhydro/api/app.py` yerel loopback kullanımı için tasarlanmıştır; internete doğrudan açmayın. Genel yayın için bu depodaki `app/` klasörü kullanılır.

### 2) Genel demo uygulamasını yerelde çalıştırma

```powershell
cd app
pip install -r requirements.txt
$env:OPENHYDRO_LOCAL_STATIC="1"
python -m uvicorn main:app --host 127.0.0.1 --port 8899
# http://127.0.0.1:8899
```

### 3) Yeniden yayınlama

```powershell
cd app
npx vercel --prod
```

`app/main.py` FastAPI uygulaması, `app/public/` Vite üretimi statik arayüzü, `app/baked/` ise donmuş kanıt/ML özetlerini içerir.

## Depo yapısı

```text
OpenHydro-SSG01/
├─ README.md
├─ assets/                    # Arayüz ekran görüntüleri
├─ app/                       # Vercel'de çalışan genel erişim API + statik arayüz
│  ├─ main.py                 # FastAPI: tasarım, simülasyon, karşılaştırma, analiz, CFD, kanıt
│  ├─ openhydro/              # API için ayrılmış minimal çekirdek (core, design, api, cfd, surrogate)
│  ├─ public/                 # Derlenmiş React/TypeScript arayüzü
│  ├─ baked/                  # Donmuş ML/kanıt JSON özetleri
│  ├─ requirements.txt
│  └─ vercel.json
├─ source/
│  ├─ openhydro/              # Tam Python kaynak kodu (core, design, api, cfd, surrogate, data)
│  ├─ ui/                     # React + TypeScript + Vite arayüz kaynakları
│  └─ requirements.txt
├─ report/
│  ├─ SSG01_Rapor.pdf         # 17 sayfa, 7 tablo, 10 görsel
│  └─ SSG01_Ekler.pdf         # 76 sayfa, 22 ek, 88 tablo, 26 görsel
└─ .gitignore
```

## Mimari ve önemli teknik kararlar

### Fizik ve tasarım

- **6-DOF hareket:** Fossen (2021) yapısında `M ν̇ + C(ν)ν + D(ν)ν + g(η) = τ`; ek kütle, gövde–akış etkileşimi, hidrostatik doğrultma, kanatçık ve itki modeli.
- **Direnç:** ITTC-57 sürtünme + Hoerner (1965) biçim çarpanı; hedef hızdaki Reynolds sayısı.
- **İtki:** `T = ρn²D_p⁴K_t`, `Q = ρn²D_p⁵K_q`, `P_e = 2πnQ/η_m`; T200/ESC ölçümüyle **kalibre edilmedi**.
- **1-DOF kalkış modeli:** sabit itki altında kapalı çözüm `u(t)=u∞ tanh(t/τ)`, `s(t)=(m_e/k) ln cosh(t/τ)` ve üç terimli enerji ayrıştırması.
- **Parametrik gövde:** 14 sürekli + 2 ayrık değişken; LHS aday üretimi; F1–F4 gövde aileleri.

### Makine öğrenmesi ve değerlendirme

- ExtraTrees ve HistGradientBoosting ile 79 özellikten hız ve enerji artığı tahmini.
- **Gövde gruplu 5 katlı çapraz doğrulama:** aynı gövde eğitim ve testte yer almaz.
- 800 karar yalnızca kilitli dış ölçümde kullanılır; sonuçlar eşli liste bootstrap (%95 GA) ile raporlanır.
- ML yalnızca ikincil tanıdır; F3 içeren ek kümede fizik tabanına göre ek katkı en çok %1,25'tir ve pratik enerji katkısı yoktur.

### OpenHydro-FV CFD

- Eksenel simetrik panel çözümü (kaynak yoğunluğu) + sınır tabakası momentum-integral denklemi.
- Laminer bölgede Thwaites–Mangler, türbülanslı bölgede Head/Buri benzeri kapanış; ters basınç gradyanında ayrılma ekranı.
- Bu bir **araştırma/ön tasarım çözücüsüdür**, RANS/OpenFOAM/Fluent doğrulaması değildir; raporun CFD sınırları ayrıca belgelidir.

### Genel sunucu güvenliği ve sınırları

- Sunucu dosya sistemi yazmaz, dış komut çalıştırmaz, kullanıcı dosyası saklamaz.
- Tasarım simülasyonu 30 s ile; karşılaştırma 20 s / dt ≥ 10 ms ile; güncelleme 8 s ve sınırlı değerlendirme ile; analiz simülasyon modu ≤6 nokta ile; dağılım ≤4 koşu ile sınırlıdır.
- Kanıt ve ML panelleri sabit, hash doğrulamalı kayıtlardan üretilmiş JSON'ları sunar; yeni eğitim/çözüm başlatmaz.
- Gerçek kişisel veri, e-posta veya yerel dosya yolu içermez.

## Bilimsel kapsam ve dürüstlük sınırı

Bu depo bir **mühendislik değerlendirmesi** ve tekrarlanabilir araştırma paketidir. Aşağıdaki sınırlar geçerlidir:

- İtki–güç haritası (Deney 1), çekme direnci, serbest seyir ve dikey bırakma ölçümü **yapılmadı**.
- **Kabul edilmiş CFD sayısı 0'dır**; CFD tabanlı ML etiketi üretilmedi. Ek 7/Ek 22'deki Fluent P005 görselleri, kütle/kuvvet ölçütleri sağlanmış bir **ön çözümdür**; üç ağlı GCI, 100 vaka ve deneysel çekme doğrulaması tamamlanmadı.
- 1:5 hidrostatik deney yalnızca iki baskı gövdelerin geometrik hacim/kaldırma kuvveti farkını sınar; enerji sıralamasını doğrulamaz.
- Enerji karşılaştırması, aynı direnç/itki varsayımlarını paylaşan 6-DOF ve 1-DOF sayısal modeller arasındadır; dış fiziksel doğrulama veya saha kazancı iddiası yoktur.
- “Dijital ikiz”, “gerçek araçta kanıtlandı”, “dünyada ilk” veya “genel üstünlük” iddiaları **yoktur**.

## Rapor, kanıt ve şeffaflık

- [SSG01_Rapor.pdf](report/SSG01_Rapor.pdf): 17 sayfa, 7 tablo, 10 görsel; 12 pt Times New Roman, A4, 2,5 cm kenar; İÇİNDEKİLER/başlık sayfası yok; ilk sayfa proje alanları ve YZ beyanı ile başlar.
- [SSG01_Ekler.pdf](report/SSG01_Ekler.pdf): 76 sayfa, 22 ek, 88 tablo, 26 görsel; tüm ek başlıkları ≤25 kelime.
- Raporda **Yapay Zekâ Araçları Kullanım Beyanı** dört başlıkla (kullanılan araçlar, amaç, kapsam, insan müdahalesi) yer alır; YZ'nin hangi işlerde kullanıldığı örneklerle açıklanır. Literatür taraması ve kaynak seçimi öğrenci tarafından yapılmıştır; YZ kaynak taraması yapmamıştır.
- Literatür ve benzer projeler: 36 künyenin ana metinde atıf alan 21'i Kaynaklar'da, atıf almayan 15'i Ek 13'te tam listeyle verilir. Giriş'te benzer projelerin ortak eksiklikleri, bilimsel boşluk, bu çalışmanın farkı ve ölçülebilir gelişim ayrıca tartışılır.
- Sayılar, testler, denklem denetimleri, ham ölçümler ve seçim kayıtları rapor eklerinde ve proje kanıt klasörlerinde izlenebilir.

## Yol haritası

- [ ] T200/ESC/itici düzeneğinin statik itki–güç haritası (Deney 1)
- [ ] İki gövdeyle çekme direnci ve serbest seyir deneyleri
- [ ] Kabul edilmiş CFD: en az üç ağ, GCI, artık/kütle dengesi, duvar y⁺ doğrulaması, deneysel çekme karşılaştırması
- [ ] F3 içeren bağımsız dış doğrulama kümesi ve farklı su sıcaklıkları
- [ ] 0,01 g terazi, termometre ve kumpasla hidrostatik ölçümlerin yinelenmesi

## Katkı ve geri bildirim

Hata bildirimi, yöntem sorusu veya yeniden üretme talebi için GitHub Issues kullanılabilir. Bilimsel sınırları koruyan, sayı ve kaynakları doğrulanabilir katkılar memnuniyetle karşılanır.

## Lisans ve atıf

Bu depo bir öğrenci araştırma projesinin tanıtım ve kanıt paketidir; açık kaynak lisansı verilmemiştir. Kod ve metinlerin yeniden kullanımı için proje sahibinden izin alınması gerekir. Atıf yapılacaksa depo adı (**OpenHydro-SSG01**), canlı arayüz bağlantısı ve rapor başlığı kullanılabilir:

> *Su Altı Aracı Gövde Seçiminde Kalkış Dinamiği ile Sabit Hızın Karşılaştırılması*, SSG-01, TÜBİTAK 2204-A 2026–2027.

---

### English summary

**OpenHydro SSG-01** is an engineering workbench and research package for a shallow-water observation vehicle. It couples parametric hull design, hydrostatics, a 6-DOF motion simulator, an OpenHydro finite-volume boundary-layer solver, and a hull-selection study comparing steady-cruise assumptions against launch-dynamics models over 800 decisions. The live demo runs the design, simulation, comparison, sweep, CFD, ML and evidence panels in the browser. All results are simulation-based; thruster calibration and accepted CFD are explicitly out of scope.

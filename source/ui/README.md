# OpenHydro SSG-01 arayüzü

React + TypeScript + Vite arayüzü, Python/FastAPI tasarım ve simülasyon API’sine bağlanır. Geliştirme sunucusu `/api` ve `/ws` isteklerini `127.0.0.1:8000` adresindeki API’ye yönlendirir.

## Yerel çalıştırma

Proje kök klasöründe iki PowerShell penceresi aç.

1. API:

   ```powershell
   python -m uvicorn openhydro.api.app:app --reload --host 127.0.0.1 --port 8000
   ```

2. Arayüz:

   ```powershell
   cd openhydro/ui
   npm ci
   npm run dev -- --host 127.0.0.1
   ```

3. Tarayıcıda `http://127.0.0.1:5173` adresini aç. API durumu için `http://127.0.0.1:8000/api/health`, API belgeleri için `http://127.0.0.1:8000/docs` kullanılabilir.

## Ekranlar

- **Tasarım:** parametrik gövde, kontrol yüzeyleri, malzeme ve itki sistemi girdileri; geometri/denge özetleri.
- **Simülasyon:** Python 6-DOF senaryosu, hareket grafikleri ve ölçütler.
- **Analiz:** tasarım girdisi taraması ve metrik eğrileri.
- **CFD:** OpenHydro’nun sonlu hacim ön aracı ve mevcut solver seçeneklerinin kapsamı. Hızlı ön araç veya simülatör çıktısı, doğrulanmış OpenFOAM/Fluent/SU2 sonucu değildir.
- **Makine Öğrenmesi:** 10 geometriye ait 240 adet 12 saniyelik Python 6-DOF kaydının LOGO değerlendirmesi. Dalış tablosu, ayrı 360 koşuluk eğitim çalışmasının ve 120 koşuluk dış geometri testinin yalnız dalış kayıtlarını gösterir. Tüm skorların etiket kaynağı Python hareket simülasyonudur.

## Geliştirme kontrolü

```powershell
npm test
npm run build
npm run lint
```

ML pilot metriklerinin API’den geldiği kaynak ve veri özeti `data/surrogate/SSG01_PILOT_LOGO_20261028/pilot_model_metrics.json` dosyasında kayıtlıdır. Üretim arayüzü derlemesi için `npm run build` kullanılır.

## 19 Kasım yazılım sözleşmesi

- REST ve WebSocket aynı simülasyon doğrulamasını kullanır. Tek koşu 120.000 adım, toplu dağılım/tarama 240.000, parametre kestirimi 1.000.000 muhafazakâr adım bütçesindedir. Çıktı nokta sayısını azaltmak integrasyon işini azaltmaz.
- Aynı Python sürecinde iki hesap yuvası vardır; doluyken 429/hata döner. İptal tarayıcı taşımasını kapatır; başlamış sunucu thread'inin durduğu iddia edilmez. Hesap başladıktan sonraki kopuşta otomatik yinelenen REST koşusu yoktur.
- Dağılım ucunda desteklenmeyen senaryo/itki profili/olayda durma seçenekleri açıkça reddedilir. Ham STL yüklemesi 20 MiB ile sınırlıdır.
- ML sayfasındaki H01 bölümü `/api/evidence/hardware` üzerinden ayrı, sabit hash denetimli 19 Kasım anlık görüntüsüdür. H01_v21 kısa yolları tam 600 mm harness veya enerji/araç kabulü değildir.
- `npm test`, gerçek TypeScript kaynakları üzerinde 38 taşıma/protokol, dosya/ayar yarışı, dağılım, unmount ve lazy grafik regresyonu çalıştırır; ek test bağımlılığı kurmaz. Hook yaşam döngüsü double'ı tam React DOM kabulü değildir.
- Tasarım/simülasyon girdisi veya karşılaştırma CSV'si değişince ilişkili eski sonuçlar geçersizleşir. CSV üst sınırı 4 MB'dır. Tam simülasyon çıktısı 2…5.001 artan zaman örneği ve 6/4/6 vektör boyutu gerektirir.
- Plotly yalnız grafik gerektiğinde, CFD sekmesi yalnız açılınca yüklenir. Contour/surface desteği korunur. Büyük Three/Plotly chunk uyarısı sürer; uyarı eşiği yükseltilmez.

Ayrıntılı kabul/sınırlar: [yazılım kapanışı](../../docs/FINAL_SSG01/SSG01_YAZILIM_KAPANISI_20261119.md). Yalnız yerel loopback kullanım içindir; internet yayını güvenlik kabulü verilmemiştir.

Güncel kaynak kabulü: [sıralı teknik devam](../../docs/FINAL_SSG01/SSG01_SIRALI_TEKNIK_DEVAM_20261119.md): genel803/1, UI38/38, gerçekEdge31/31. İlk/ikinci tur makbuzları tarihsel olarak korunur. `e2e_acceptance.mjs` mevcut `playwright-core` ve kurulu Edge kullanır; API127.0.0.1:8011'deyken `SSG01_E2E_OUT` ile yeni çıktı dizini seçilmelidir. Dış/özel CFDsolver istekleri testte engellenir. Sentetikcontour/surface gerçekCFDalanı değildir; görsel inceleme tamerişilebilirlik kabulü değildir.

Three/BodyViewer/STLLoader yalnız gerektikçe yüklenir. Host/Origin HTTP/WS sınırı yalnız yerel tarayıcı kullanımını daraltır; kimlik doğrulaması veya internet güvenlik kabulü değildir. `0.0.0.0` üzerinde yayınlamayın.

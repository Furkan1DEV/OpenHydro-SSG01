"""Malzeme kutuphanesi: ic eleman / kanatcik / kabuk malzeme adlari ve yogunluklari.

Fizik cekirdegi kutleyi sayidan alir; malzeme etikettir (kutle butcesi,
rapor, 3B gorsellestirme icin). `density_of` ileride geometrik kutle
kestiriminde (hacim x yogunluk) kullanilacak tek kaynaktir.
Birimler SI: yogunluk [kg/m^3].
"""
from __future__ import annotations

MATERIAL_LIBRARY: dict[str, dict] = {
    "generic": {"density_kg_m3": None,
                "note": "jenerik / olculmus kutle (yogunluk bilinmiyor)"},
    "PLA": {"density_kg_m3": 1240.0, "note": "3B baski PLA"},
    "PETG": {"density_kg_m3": 1270.0, "note": "3B baski PETG"},
    "ABS": {"density_kg_m3": 1050.0, "note": "3B baski ABS"},
    "nylon": {"density_kg_m3": 1140.0, "note": "3B baski naylon (PA12)"},
    "epoxy": {"density_kg_m3": 1200.0, "note": "epoksi / recine"},
    "pvc-foam": {"density_kg_m3": 200.0, "note": "yuzdurucu kopuk (Divinycell sinifi)"},
    "aluminum-6061": {"density_kg_m3": 2700.0, "note": "aluminyum 6061"},
    "aluminum-6082": {"density_kg_m3": 2700.0, "note": "aluminyum 6082-T6; basinc muhafazasi icin on tarama"},
    "steel-316": {"density_kg_m3": 8000.0, "note": "paslanmaz 316L"},
    "titanium-ti64": {"density_kg_m3": 4430.0, "note": "Ti-6Al-4V titanyum; yapisal on tarama"},
    "hdpe": {"density_kg_m3": 950.0, "note": "HDPE dis kaplama / dusuk yuk parcasi"},
    "pvc": {"density_kg_m3": 1380.0, "note": "PVC dis kaplama"},
    "gfrp": {"density_kg_m3": 1900.0, "note": "cam elyaf takviyeli polimer; anizotropi kontrolu gerekir"},
    "cfrp": {"density_kg_m3": 1600.0, "note": "karbon elyaf kompozit; basinc ve burkulma analizi gerekir"},
    "brass": {"density_kg_m3": 8500.0, "note": "pirinc (balast)"},
    "lead": {"density_kg_m3": 11340.0, "note": "kursun (balast)"},
    "lipo": {"density_kg_m3": None, "note": "LiPo paket (kutle etiket degeri)"},
    "electronics": {"density_kg_m3": None, "note": "kart/kablo (kutle etiket degeri)"},
}

MATERIAL_NAMES = tuple(MATERIAL_LIBRARY)


def density_of(material: str) -> float | None:
    """Malzemenin yogunlugu; bilinmiyorsa None (kutle etiketten alinir)."""
    entry = MATERIAL_LIBRARY.get(material)
    if entry is None:
        raise ValueError(f"bilinmeyen malzeme: {material} "
                         f"(beklenen: {', '.join(MATERIAL_NAMES)})")
    return entry["density_kg_m3"]

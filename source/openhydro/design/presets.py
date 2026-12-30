"""Hazir tasarim ornekleri (UI preset + API).

Kullanicinin sifirdan slider kurcalamadan baslayabilmesi icin 8 gercekci
AUV konsepti: torpido-form (hizli, ince), gozlem-araci (sisman, kararli),
planor (uzun, verimli), derin dalis (kalin kabuk), hizli kesif, biyonik
balina, uzun menzil gezgin ve kurtarma/ikmal. Degerler DesignSpec sinirlari
icinde; her preset `properties()` ile dogrulanir (notr yakin denge + GM > 0).

PRESET_META, UI galerisinin bekledigi additive alanlari da tasir:
description, category, target_speed_m_s, recommended_thrust_n ve thumbnail.
Mevcut `label`/`hint` alanlari geriye uyumluluk icin aynen korunur.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .spec import DesignSpec

PRESET_NAMES = (
    "torpido",
    "gozlem",
    "planor",
    "derin_dalis",
    "hizli_kesif",
    "biyonik_balina",
    "uzun_menzil",
    "kurtarma_ikmal",
)

#: Thumbnail sozlesmesi: 48 nokta, x_norm burun->kuyruk, r_m gercek yaricap.
THUMBNAIL_POINTS = 48


def _base_spec(**kw) -> dict:
    d = {
        "shell_density_kg_m3": 1240.0,
        "wall_thickness_m": 0.003,
        "shell_mass_kg": None,
        "cd_x": 0.30,
        "cd_n": 0.45,
        "rho": 1025.0,
        "fins": [],
        # itki sistemi (DesignSpec propulziyon alanlari; preset bazli ezilir)
        "motor_tipi": "pervane",
        "itki_max_n": 10.0,
        "motor_guc_w": 50.0,
        "motor_verim": 0.55,
        "batarya_wh": 90.0,
    }
    d.update(kw)
    return d


def _fin_set(chord_m: float, span_m: float, x_m: float,
             h_m: float = 0.03) -> list[dict]:
    """4 kanatcik (90 derece araliklarla); x_m CG'ye gore, kuyruk negatif."""
    return [
        {"chord_m": chord_m, "span_m": span_m, "x_m": x_m,
         "phi_deg": float(p), "h_m": h_m, "cd": 1.1, "cd_axial": 0.02}
        for p in (0.0, 90.0, 180.0, 270.0)
    ]


def preset_torpido() -> dict:
    """Ince hizli torpido: L/D ~ 9, sivri burun, dar kuyruk, 4 kanatcik."""
    return _base_spec(
        L=1.10, D_max=0.12, nose_ratio=0.28, tail_ratio=0.22,
        nose_shape=2.0, tail_shape=1.2, base_radius=0.010,
        itki_max_n=12.0, motor_guc_w=80.0, motor_verim=0.55,
        batarya_wh=120.0,
        components=[
            {"name": "Batarya paketi", "mass_kg": 2.6,
             "x_m": 0.68, "y_m": 0.0, "z_m": 0.005},
            {"name": "Kontrol karti", "mass_kg": 0.25,
             "x_m": 0.45, "y_m": 0.0, "z_m": -0.004},
            {"name": "Motor", "mass_kg": 0.6,
             "x_m": 0.95, "y_m": 0.0, "z_m": 0.0},
            {"name": "Denge agirligi", "mass_kg": 1.8,
             "x_m": 0.20, "y_m": 0.0, "z_m": 0.035},
            {"name": "Balast (notr denge)", "mass_kg": 3.58,
             "x_m": 0.52, "y_m": 0.0, "z_m": 0.04},
        ],
        fins=_fin_set(0.142, 0.095, -0.42),
    )


def preset_gozlem() -> dict:
    """Sisman gozlem araci: L/D ~ 5, dolgun burun, genis kuyruk, yavas kararli."""
    return _base_spec(
        L=0.70, D_max=0.15, nose_ratio=0.35, tail_ratio=0.30,
        nose_shape=2.6, tail_shape=2.2, base_radius=0.020,
        itki_max_n=4.0, motor_guc_w=30.0, motor_verim=0.50,
        batarya_wh=60.0,
        components=[
            {"name": "Batarya paketi", "mass_kg": 2.0,
             "x_m": 0.40, "y_m": 0.0, "z_m": 0.005},
            {"name": "Kamera + kart", "mass_kg": 0.5,
             "x_m": 0.18, "y_m": 0.0, "z_m": -0.01},
            {"name": "Motor", "mass_kg": 0.5,
             "x_m": 0.60, "y_m": 0.0, "z_m": 0.0},
            {"name": "Denge agirligi", "mass_kg": 2.2,
             "x_m": 0.12, "y_m": 0.0, "z_m": 0.045},
            {"name": "Balast (notr denge)", "mass_kg": 4.95,
             "x_m": 0.42, "y_m": 0.0, "z_m": 0.05},
        ],
    )


def preset_planor() -> dict:
    """Uzun menzil planoru: L/D ~ 11, ince, dusuk surukleme, kanatcikli."""
    return _base_spec(
        L=1.30, D_max=0.12, nose_ratio=0.25, tail_ratio=0.28,
        nose_shape=2.2, tail_shape=1.6, base_radius=0.012,
        cd_x=0.25,
        motor_tipi="suzulme", itki_max_n=5.0, motor_guc_w=20.0,
        motor_verim=0.60, batarya_wh=200.0,
        components=[
            {"name": "Batarya paketi", "mass_kg": 3.0,
             "x_m": 0.75, "y_m": 0.0, "z_m": 0.005},
            {"name": "Kontrol karti", "mass_kg": 0.25,
             "x_m": 0.50, "y_m": 0.0, "z_m": -0.004},
            {"name": "Motor", "mass_kg": 0.55,
             "x_m": 1.12, "y_m": 0.0, "z_m": 0.0},
            {"name": "Denge agirligi", "mass_kg": 2.0,
             "x_m": 0.22, "y_m": 0.0, "z_m": 0.04},
            {"name": "Balast (notr denge)", "mass_kg": 5.68,
             "x_m": 0.72, "y_m": 0.0, "z_m": 0.04},
        ],
        fins=_fin_set(0.15, 0.112, -0.50),
    )


def preset_derin_dalis() -> dict:
    """Derin dalis: kalin kabuk (8 mm), kompakt L/D ~ 6, 100 m+ hedefi."""
    return _base_spec(
        L=0.95, D_max=0.16, nose_ratio=0.30, tail_ratio=0.20,
        nose_shape=2.8, tail_shape=1.8, base_radius=0.024,
        shell_density_kg_m3=1500.0, wall_thickness_m=0.008,
        cd_x=0.35, cd_n=0.55,
        itki_max_n=8.0, motor_guc_w=60.0, motor_verim=0.55,
        batarya_wh=150.0,
        components=[
            {"name": "Basınca dayanıklı batarya", "mass_kg": 3.8,
             "x_m": 0.56, "y_m": 0.0, "z_m": 0.02},
            {"name": "Kontrol karti", "mass_kg": 0.30,
             "x_m": 0.34, "y_m": 0.0, "z_m": -0.01},
            {"name": "Motor", "mass_kg": 0.70,
             "x_m": 0.82, "y_m": 0.0, "z_m": 0.01},
            {"name": "Derinlik sensörü", "mass_kg": 0.40,
             "x_m": 0.18, "y_m": 0.0, "z_m": -0.02},
            {"name": "Denge agirligi", "mass_kg": 1.20,
             "x_m": 0.22, "y_m": 0.0, "z_m": 0.05},
            {"name": "Balast (notr denge)", "mass_kg": 1.90,
             "x_m": 0.47, "y_m": 0.0, "z_m": 0.06},
        ],
        fins=_fin_set(0.12, 0.070, -0.38, h_m=0.035),
    )


def preset_hizli_kesif() -> dict:
    """Hizli kesif: L/D ~ 10, ince sivri burun, 2.5+ m/s icin yuksek itki."""
    return _base_spec(
        L=1.20, D_max=0.12, nose_ratio=0.30, tail_ratio=0.20,
        nose_shape=1.8, tail_shape=1.4, base_radius=0.012,
        cd_x=0.22, cd_n=0.48,
        itki_max_n=18.0, motor_guc_w=120.0, motor_verim=0.60,
        batarya_wh=180.0,
        components=[
            {"name": "Yüksek akım bataryası", "mass_kg": 3.2,
             "x_m": 0.70, "y_m": 0.0, "z_m": 0.02},
            {"name": "Kontrol karti", "mass_kg": 0.25,
             "x_m": 0.45, "y_m": 0.0, "z_m": -0.005},
            {"name": "Motor", "mass_kg": 0.65,
             "x_m": 1.02, "y_m": 0.0, "z_m": 0.0},
            {"name": "Denge agirligi", "mass_kg": 0.80,
             "x_m": 0.25, "y_m": 0.0, "z_m": 0.03},
            {"name": "Balast (notr denge)", "mass_kg": 2.00,
             "x_m": 0.60, "y_m": 0.0, "z_m": 0.05},
        ],
        fins=_fin_set(0.13, 0.080, -0.45),
    )


def preset_biyonik_balina() -> dict:
    """Biyonik balina: yumusak burun n=0.65, kuyruk m=0.8, genis govde."""
    return _base_spec(
        L=1.35, D_max=0.18, nose_ratio=0.34, tail_ratio=0.26,
        nose_shape=0.65, tail_shape=0.80, base_radius=0.018,
        shell_density_kg_m3=1150.0, wall_thickness_m=0.004,
        cd_x=0.28, cd_n=0.42,
        motor_tipi="kuyruk (biyomimetik)", itki_max_n=15.0, motor_guc_w=70.0,
        motor_verim=0.50, batarya_wh=160.0,
        components=[
            {"name": "Batarya paketi", "mass_kg": 5.5,
             "x_m": 0.78, "y_m": 0.0, "z_m": 0.02},
            {"name": "Kontrol karti", "mass_kg": 0.30,
             "x_m": 0.52, "y_m": 0.0, "z_m": -0.01},
            {"name": "Motor", "mass_kg": 0.80,
             "x_m": 1.10, "y_m": 0.0, "z_m": 0.0},
            {"name": "Kuyruk servo", "mass_kg": 0.80,
             "x_m": 1.20, "y_m": 0.0, "z_m": 0.0},
            {"name": "Denge agirligi", "mass_kg": 1.00,
             "x_m": 0.30, "y_m": 0.0, "z_m": 0.04},
            {"name": "Balast (notr denge)", "mass_kg": 8.00,
             "x_m": 0.70, "y_m": 0.0, "z_m": 0.06},
        ],
        fins=_fin_set(0.16, 0.075, -0.52, h_m=0.04),
    )


def preset_uzun_menzil() -> dict:
    """Uzun menzil gezgin: cok uzun ince govde, L/D = 12, minimum enerji."""
    return _base_spec(
        L=1.50, D_max=0.125, nose_ratio=0.24, tail_ratio=0.22,
        nose_shape=2.1, tail_shape=1.5, base_radius=0.012,
        shell_density_kg_m3=1180.0, wall_thickness_m=0.003,
        cd_x=0.22, cd_n=0.46,
        motor_tipi="suzulme", itki_max_n=4.0, motor_guc_w=18.0,
        motor_verim=0.60, batarya_wh=300.0,
        components=[
            {"name": "Yüksek enerji bataryası", "mass_kg": 5.0,
             "x_m": 0.88, "y_m": 0.0, "z_m": 0.02},
            {"name": "Kontrol karti", "mass_kg": 0.30,
             "x_m": 0.55, "y_m": 0.0, "z_m": -0.005},
            {"name": "Motor", "mass_kg": 0.60,
             "x_m": 1.30, "y_m": 0.0, "z_m": 0.0},
            {"name": "Denge agirligi", "mass_kg": 0.80,
             "x_m": 0.28, "y_m": 0.0, "z_m": 0.035},
            {"name": "Balast (notr denge)", "mass_kg": 2.50,
             "x_m": 0.80, "y_m": 0.0, "z_m": 0.05},
        ],
        fins=_fin_set(0.17, 0.090, -0.60),
    )


def preset_kurtarma_ikmal() -> dict:
    """Kurtarma/ikmal: genis govde D=0.18, yuksek hacim, dusuk hiz."""
    return _base_spec(
        L=0.85, D_max=0.18, nose_ratio=0.32, tail_ratio=0.24,
        nose_shape=2.4, tail_shape=2.0, base_radius=0.030,
        shell_density_kg_m3=1350.0, wall_thickness_m=0.006,
        cd_x=0.45, cd_n=0.60,
        itki_max_n=6.0, motor_guc_w=50.0, motor_verim=0.50,
        batarya_wh=110.0,
        components=[
            {"name": "Batarya paketi", "mass_kg": 3.6,
             "x_m": 0.50, "y_m": 0.0, "z_m": 0.02},
            {"name": "Kontrol karti", "mass_kg": 0.30,
             "x_m": 0.30, "y_m": 0.0, "z_m": -0.01},
            {"name": "Motor", "mass_kg": 0.70,
             "x_m": 0.72, "y_m": 0.0, "z_m": 0.0},
            {"name": "Ikmal yükü", "mass_kg": 2.00,
             "x_m": 0.42, "y_m": 0.0, "z_m": 0.0},
            {"name": "Denge agirligi", "mass_kg": 1.00,
             "x_m": 0.16, "y_m": 0.0, "z_m": 0.05},
            {"name": "Balast (notr denge)", "mass_kg": 2.50,
             "x_m": 0.44, "y_m": 0.0, "z_m": 0.06},
        ],
        fins=_fin_set(0.14, 0.080, -0.40, h_m=0.04),
    )


PRESETS = {
    "torpido": preset_torpido,
    "gozlem": preset_gozlem,
    "planor": preset_planor,
    "derin_dalis": preset_derin_dalis,
    "hizli_kesif": preset_hizli_kesif,
    "biyonik_balina": preset_biyonik_balina,
    "uzun_menzil": preset_uzun_menzil,
    "kurtarma_ikmal": preset_kurtarma_ikmal,
}


# --------------------------------------------------------------------------- #
#  Meta: galeri karti (mevcut label/hint + additive contract alanlari)
# --------------------------------------------------------------------------- #
def _check_name(name: str) -> None:
    if name not in PRESETS:
        raise ValueError(f"bilinmeyen preset: {name} "
                         f"(beklenen: {', '.join(PRESET_NAMES)})")


def _frontal_area_m2(spec: dict) -> float:
    return math.pi * (float(spec["D_max"]) / 2.0) ** 2


def _recommended_thrust_n(spec: dict, target_speed_m_s: float) -> float:
    """Hedef seyir icin itki: 0.5*rho*cd_x*A*v^2 * 1.8 guvenlik katsayisi."""
    drag_n = (0.5 * float(spec["rho"]) * float(spec["cd_x"])
              * _frontal_area_m2(spec) * target_speed_m_s ** 2)
    return round(1.8 * drag_n, 2)


@lru_cache(maxsize=None)
def preset_thumbnail(name: str) -> tuple[tuple[float, float], ...]:
    """Govde profilinden 48 noktalik galeri thumbnail'i (x_norm, r_m).

    Hucre orta noktalari kullanilir: burun/kuyruk uclarindaki r=0 tekil
    noktasi yerine her noktada gercek yaricap > 0 kalir. lru_cache ile
    preset basina bir kez uretilir.
    """
    _check_name(name)
    spec_dict = PRESETS[name]()
    body = DesignSpec.from_dict(spec_dict).body()
    L = float(spec_dict["L"])
    u = (np.arange(THUMBNAIL_POINTS, dtype=float) + 0.5) / THUMBNAIL_POINTS
    r = body.radius(u * L)
    return tuple((round(float(xi), 6), round(float(ri), 6))
                 for xi, ri in zip(u, r))


def _meta(name: str, *, label: str, hint: str, description: str,
          category: str, target_speed_m_s: float) -> dict:
    spec = PRESETS[name]()
    return {
        # --- mevcut alanlar (geriye uyumlu, aynen korunur) ---
        "label": label,
        "hint": hint,
        # --- additive galeri contract alanlari ---
        "description": description,
        "category": category,
        "target_speed_m_s": target_speed_m_s,
        "recommended_thrust_n": _recommended_thrust_n(
            spec, target_speed_m_s),
        "thumbnail": [[x, r] for x, r in preset_thumbnail(name)],
    }


PRESET_META = {
    "torpido": _meta(
        "torpido",
        label="Su-alti Roketi (torpido)",
        hint="Ince + hizli: L/D ~ 9, 4 kanatcik",
        description=("Klasik torpido govdesi; 1.8 m/s seyirde dusuk surukleme "
                     "ve yuksek yon kararliligi saglar. Hiz/enerji odakli "
                     "gorevler icin referans tasarimdir."),
        category="Klasik",
        target_speed_m_s=1.8,
    ),
    "gozlem": _meta(
        "gozlem",
        label="Gozlem Araci (ROV formu)",
        hint="Sisman + kararli: L/D ~ 5",
        description=("Kisa ve dolgun gozlem/ROV formu; kamera ve sensor tasir. "
                     "Dusuk hizda manevra kabiliyeti ve stabilite onceliklidir."),
        category="Gözetleme",
        target_speed_m_s=0.8,
    ),
    "planor": _meta(
        "planor",
        label="Planor (uzun menzil)",
        hint="Uzun + verimli: L/D ~ 11, kanatcikli",
        description=("Uzun ince planor govdesi; dusuk itkiyle uzun sure "
                     "suzulerek genis alan taramasi yapar. Enerji verimliligi "
                     "ve gorev suresi onceliklidir."),
        category="Verimli",
        target_speed_m_s=1.2,
    ),
    "derin_dalis": _meta(
        "derin_dalis",
        label="Derin Dalis Araci",
        hint="Kalin kabuk + kompakt: L/D ~ 6, 100 m+",
        description=("Kalin kabuklu (8 mm) kompakt derin dalis konsepti; 100 m "
                     "sinifi gorevler icin aday geometri olarak sunulur. "
                     "Basinc dayanimi yapisal analiz ve deneyle ayrica "
                     "dogrulanmadan garanti edilmez."),
        category="Derin Dalış",
        target_speed_m_s=1.0,
    ),
    "hizli_kesif": _meta(
        "hizli_kesif",
        label="Hizli Kesif Araci",
        hint="Sivri + guclu: L/D ~ 10, 2.5+ m/s",
        description=("Ince ve sivri burunlu hizli kesif govdesi; 2.5 m/s "
                     "uzerinde yuksek itkiyle hizli alan taramasi yapar. "
                     "Yuksek manevra ve hiz onceliklidir."),
        category="Hızlı",
        target_speed_m_s=2.6,
    ),
    "biyonik_balina": _meta(
        "biyonik_balina",
        label="Biyonik Balina",
        hint="Yumusak burun n=0.65, kuyruk m=0.8",
        description=("Balina benzeri yumusak burun ve kuyruk profili; "
                     "biyomimetik geometriyi incelemek icin konsept ornektir. "
                     "Akis ayrilmasi ve sessiz seyir iddialari deneysel "
                     "dogrulama gerektirir."),
        category="Biyonik",
        target_speed_m_s=1.4,
    ),
    "uzun_menzil": _meta(
        "uzun_menzil",
        label="Uzun Menzil Gezgin",
        hint="Cok uzun ince: L/D = 12, minimum enerji",
        description=("Cok uzun ve ince gezgin govde; L/D = 12 tasarim "
                     "parametresinin enerji ve surukleme etkisini inceleyen "
                     "konsept ornektir. Okyanus alti gorev uygunlugu bu "
                     "raporun kapsaminda dogrulanmamistir."),
        category="Verimli",
        target_speed_m_s=1.1,
    ),
    "kurtarma_ikmal": _meta(
        "kurtarma_ikmal",
        label="Kurtarma / Ikmal Araci",
        hint="Genis govde D=0.18, yuksek hacim, dusuk hiz",
        description=("Genis govdeli kurtarma ve ikmal araci; yuksek hacim ve "
                     "tasima kapasitesi sunar. Dusuk hizda kararli seyir ve "
                     "yuk birakma gorevleri icin tasarlandi."),
        category="İkmal",
        target_speed_m_s=0.7,
    ),
}


def preset_meta(name: str) -> dict:
    """Tek preset icin `name` + tam meta sozlugu (API/UI galeri karti)."""
    _check_name(name)
    return {"name": name, **PRESET_META[name]}


def preset_meta_list() -> list[dict]:
    """Tum presetlerin galeri kartlari (PRESET_NAMES sirasinda)."""
    return [preset_meta(name) for name in PRESET_NAMES]


def preset_spec(name: str) -> DesignSpec:
    """Isimden DesignSpec kurar; bilinmeyen isimde ValueError."""
    _check_name(name)
    return DesignSpec.from_dict(PRESETS[name]())


def preset_spec_trimmed(name: str) -> DesignSpec:
    """Preset + otomatik dengeleme: notr balast + boyuna trim.

    UI tek tikla suya atilabilir stabil tasarim alir: balast kutlesi
    notrlenip tum yerlesim CB hizasina trimlenir (surrogate'deki
    `add_ballast` ile ayni fizik, tek geometriye uygulanmis hali).
    """
    from ..surrogate.dataset import add_ballast

    _check_name(name)
    d = PRESETS[name]()
    d["components"] = [c for c in d["components"]
                       if not c["name"].startswith("Balast")]
    return DesignSpec.from_dict(add_ballast(d))

"""Surrogate veri uretimi: DoE + 6-DOF motor kosularindan operasyonel metrikler.

Faz 5.1 icin veri katmani. Girdi (tasarim + kosu) -> cikti (metrikler).

Dürüstlük notu: su anki "pahalı model" dusuk sadakatli 6-DOF fizik motorudur
(~0.2 s/kosu). Ayni arayuz CFD verisi gelince de calisir: yalnizca
`run_case` icindeki hedef ureticisi degisir, DoE ve degerlendirme kodu
degismez (multi-fidelity duzeni).

DoE: Latin Hypercube (scipy.stats.qmc) ile n_geoms geometri; her geometri
ayni K is kuvveti seviyesiyle tekrarlanir -> grup (geometry_id) sayesinde
"leave-one-geometry-out" (GroupKFold) degerlendirmesi anlamli olur:
test fold'unda tamamen yeni geometriler gorulur.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from ..api.engine import compute_properties, run_simulation
from ..core.geometry import BodyParams, RevolutionBody
from ..design import DesignSpec
from .features import (DERIVED_FEATURE_NAMES, PHYSICS_FEATURE_NAMES,
                       physics_base_features, physics_features)

# Tasarim araliklari (DesignIn sinirlari icinde); sabit kalanlar:
# shell_density=1240, wall=0.003, cd_x=0.3, cd_n=0.45 (Case-5 CFD), rho=1025.
GEOM_RANGES: dict[str, tuple[float, float]] = {
    "L": (0.60, 1.20),
    "D_max": (0.08, 0.16),
    "nose_ratio": (0.20, 0.45),
    "tail_ratio": (0.15, 0.35),
    "nose_shape": (1.0, 4.0),
    "tail_shape": (1.0, 3.0),
}
GEOM_NAMES = tuple(GEOM_RANGES)
# Dusuk-itki rejimi (stabil600 kanonik): Munk yunuslama momenti ~ U^2 ile
# eski 0.5-2.5 N araliginda filonun %99'u takla atiyordu (theta_max doygun).
# 0.05-0.5 N araligi stabil/marjinal karisik rejim uretir (ogrenilebilir
# varyans). Pilot (n=12): 0.1-0.8 N'de bile medyan munk ~1.5, stabil %8 idi;
# tavani 0.5 N'e indirmek medyan munk'u ~1 altina ceker.
THRUST_LEVELS: tuple[float, ...] = (0.05, 0.1, 0.2, 0.35, 0.5)
FEATURE_NAMES = GEOM_NAMES + ("thrust_n",)
ALL_FEATURE_NAMES = FEATURE_NAMES + PHYSICS_FEATURE_NAMES
TARGET_NAMES = ("distance_m", "distance_5s_m", "distance_10s_m",
                "u_final_mps", "theta_max_deg", "dz_final_m",
                "theta_2s_deg", "theta_5s_deg")

_BASE_SPEC: dict = {
    "shell_density_kg_m3": 1240.0,
    "wall_thickness_m": 0.003,
    "shell_mass_kg": None,
    "cd_x": 0.30,
    "cd_n": 0.45,
    "rho": 1025.0,
    "components": [
        {"name": "Batarya paketi", "mass_kg": 4.0, "x_m": 0.62, "y_m": 0.0, "z_m": 0.005},
        {"name": "Kontrol karti", "mass_kg": 0.25, "x_m": 0.4, "y_m": 0.0, "z_m": -0.004},
        {"name": "Denge agirligi", "mass_kg": 1.6, "x_m": 0.12, "y_m": 0.0, "z_m": 0.03},
    ],
    "fins": [],
}


def sample_geometries(n_geoms: int, seed: int = 20261007) -> np.ndarray:
    """LHS ile (n_geoms, 6) geometri ornegi (tamsali sekiller yuvarlanmaz)."""
    if n_geoms < 2:
        raise ValueError("n_geoms >= 2 olmali")
    lo = np.array([GEOM_RANGES[n][0] for n in GEOM_NAMES])
    hi = np.array([GEOM_RANGES[n][1] for n in GEOM_NAMES])
    sampler = qmc.LatinHypercube(d=len(GEOM_NAMES), seed=seed)
    unit = sampler.random(n=n_geoms)
    return qmc.scale(unit, lo, hi)


def spec_for(geom: np.ndarray) -> dict:
    """(6,) geometri vektorunden tam DesignSpec dict'i uretir."""
    spec = dict(_BASE_SPEC)
    spec.update({name: float(v) for name, v in zip(GEOM_NAMES, geom)})
    return spec


def add_ballast(spec_dict: dict, z_m: float = 0.05) -> dict:
    """Her geometriyi notr dengeye getirir (gercek arac gibi balastli).

    Balast kutlesi = neutral_mass - mevcut kutle (negatifse 0, balastsiz
    kalir); CB hizasina, alta (z_m) konur -> hem denge hem GM kazanir.
    Neden: balastsiz DoE'de kaldirma (±60 N) itkiyi (0.5-2.5 N) ezer ve
    hareket dusey dusus/yukselisten ibaret kalir; surrogate surge
    rejimini ogrenemez. Balastli veri, gercek kullanim rejimidir.

    z_m=0.05: derin balast. Munk kararsizligi T itibariyla eski 0.03
    balastini asiyordu (GM ~12 mm tum filoda, dusuk-itki rejiminde bile);
    balasti 5 cm derine koymak CG'yi indirir, GM'i buyutur, stabil
    kesri artirir. Tum hesaplar ayni z_m ile tutarli yurur.

    Ayrica tum ic yerlesimi CB hizasina boyuna trimler (CGx=CBx, tam):
    tum bilesenler ayni dx ile kaydirilir (ic yerlesim korunur); kabuk
    sabit kaldigi icin tek gecis yetmez, iteratif yakinsar (~11 turda
    1e-9 alti, 300/300 geometride). Eski 5 cm siniri KALDIRILDI: sinir,
    %7 geometride 5-35 mm artik ofset birakiyordu ve bu artik, coken
    hedeflerin (theta_2s/5s, dz) ana surucusu cikti (corr 0.67-0.98).
    Sinirsiz trimde tum bilesenler govde icinde kalir (300/300 dogrulandi).
    """
    spec = {**spec_dict,
            "components": [dict(c) for c in spec_dict.get("components", [])]}
    props = compute_properties(DesignSpec.from_dict(spec))
    ballast = float(props["mass"]["neutral_mass_kg"]
                    - props["mass"]["mass_kg"])
    if ballast > 0:
        spec["components"].append({
            "name": "Balast (notr denge)",
            "mass_kg": ballast,
            "x_m": float(props["geometry"]["cb_x_m"]),
            "y_m": 0.0,
            "z_m": z_m,
        })
    _trim_longitudinal(spec)
    return spec


def _trim_longitudinal(spec_dict: dict, tol_m: float = 1e-9,
                      n_iter: int = 50) -> None:
    """Ic yerlesimi yerinde trimler: CGx -> CBx (boyuna denge, tam).

    Tum bilesenler ayni dx ile kaydirilir (ic yerlesim korunur, toplam
    agirlik merkezi CB'ye tasinir). Sinir YOK: kabuk payi yuzunden her
    tur dx'in kucuk bir orani kalir, geometrik yakinsar (~11 turda 1e-9
    alti, 300/300 DoE geometrisinde). Yerinde degistirir (add_ballast
    icinden cagrilir).
    """
    import numpy as np

    for _ in range(n_iter):
        props = compute_properties(DesignSpec.from_dict(spec_dict))
        cgx = float(np.asarray(props["mass"]["cg_m"],
                               dtype=float).ravel()[0])
        cbx = float(props["geometry"]["cb_x_m"])
        dx = cbx - cgx
        if abs(dx) < tol_m:
            return
        for comp in spec_dict["components"]:
            comp["x_m"] = float(comp["x_m"]) + dx


_REF_GEOM = {"L": 0.90, "D_max": 0.12, "nose_ratio": 0.30,
             "tail_ratio": 0.25, "nose_shape": 2.0, "tail_shape": 1.0}
_V_REF: float | None = None


def reference_volume_m3() -> float:
    """Referans geometrinin hacmi (olcekleme paydasi, tembel hesap)."""
    global _V_REF
    if _V_REF is None:
        body = RevolutionBody(BodyParams(**_REF_GEOM))
        _V_REF = float(body.properties().volume_m3)
    return _V_REF


def scale_internals(spec_dict: dict) -> dict:
    """Ic yerlesimi govde hacmiyle olcekler (gercekci DoE rejimi).

    Sabit 5,85 kg yuk kucuk govdeleri (V ~ 0,002 m3) dibe ceker, buyukleri
    (V ~ 0,02 m3) ucurur; gercekte kucuk araca kucuk batarya konur. Cozum:
    eleman kutleleri V/V_ref ile, x konumlari L/0,9 ile olceklenir (z ayni).
    Sonra `add_ballast` kucuk kalani tamamlar. Amac tum filoyu notr
    yakin tutmak: hareket itki-rejiminde, kaldirma gurkultusu degil.
    """
    spec = {**spec_dict,
            "components": [dict(c) for c in spec_dict.get("components", [])
                           if not c["name"].startswith("Balast")]}
    body = RevolutionBody(BodyParams(
        L=spec["L"], D_max=spec["D_max"], nose_ratio=spec["nose_ratio"],
        tail_ratio=spec["tail_ratio"], nose_shape=spec["nose_shape"],
        tail_shape=spec["tail_shape"]))
    v = float(body.properties().volume_m3)
    mass_scale = v / reference_volume_m3()
    pos_scale = float(spec["L"]) / 0.90
    for comp in spec["components"]:
        comp["mass_kg"] = float(comp["mass_kg"]) * mass_scale
        comp["x_m"] = float(comp["x_m"]) * pos_scale
    return spec


def run_case(spec_dict: dict, thrust_n: float, *,
             duration: float = 20.0, dt: float = 0.005) -> dict[str, float]:
    """Tek bir kosunun operasyonel metrikleri (surrogate hedefleri).

    distance_5s/10s: kisa-ufuk mesafeleri (20 s uc noktasi faz-kacik
    oldugu icin LOGO'da ogrenilemiyordu; kisa ufuk ogrenilebilir).
    theta_2s/5s: erken-ufuk yunuslama siddeti. Takla atan rejimde
    theta_max 90 derecede doyar (varyans olmaz, ogrenilemez); takla
    ONCESI aci ise rejim ayirt edicidir ve stabil rejim icin dogrudan
    kestirim hedefidir. duration < ufuk ise interp seri sonunu
    dondurur (testlerde 8 s).
    """
    res = run_simulation(
        DesignSpec.from_dict(spec_dict),
        {"duration": duration, "dt": dt, "thrust_n": thrust_n,
         "p0": (0.0, 0.0, 0.3), "euler0": (0.0, 0.0, 0.0),
         "nu0": (0.0,) * 6, "current": (0.0, 0.0, 0.0),
         "drag_on": True, "max_points": 600},
        as_lists=False,
    )
    t = np.asarray(res["t"], dtype=float)
    eta = np.asarray(res["eta"], dtype=float)
    nu = np.asarray(res["nu"], dtype=float)
    n_tail = max(2, int(0.1 * len(t)))
    x = eta[:, 0]
    theta_deg = np.rad2deg(np.abs(eta[:, 4]))
    return {
        "distance_m": float(x[-1]),
        "distance_5s_m": float(np.interp(5.0, t, x)),
        "distance_10s_m": float(np.interp(10.0, t, x)),
        "u_final_mps": float(np.mean(nu[-n_tail:, 0])),
        "theta_max_deg": float(np.max(theta_deg)),
        "dz_final_m": float(eta[-1, 2] - eta[0, 2]),
        "theta_2s_deg": float(np.interp(2.0, t, theta_deg)),
        "theta_5s_deg": float(np.interp(5.0, t, theta_deg)),
    }


def build_dataset(n_geoms: int = 60, seed: int = 20261007, *,
                  duration: float = 20.0, physics: bool = True,
                  ballast: bool = True, scaled_mass: bool = True,
                  progress: bool = False) -> tuple[np.ndarray, np.ndarray,
                                                  np.ndarray, list[str],
                                                  list[str]]:
    """X (N,F), Y (N,8), geometry_id (N,) uretir; sutun adlariyla doner.

    N = n_geoms * len(THRUST_LEVELS); her geometri K is kuvvetinde tekrar.
    physics=True ise F = 7 ham + 18 fizik ozniteligi (motorla ayni
    `compute_properties` + analitik terminal hiz + Munk orani + yunuslama
    frekansi); False ise yalnizca 7 ham
    (ablasyon karsilastirmasi icin).
    scaled_mass=True ise ic yerlesim hacimle olceklenir (`scale_internals`);
    ballast=True ise kalani notrler (`add_ballast`, z_m=0.05 derin balast +
    boyuna trim CGx=CBx). Uc tedbir birlikte filoyu stabil-trimli tutar
    (stabil600: %92 stabil); tum hesaplar trimlenmis spec uzerinden yurur.
    """
    geoms = sample_geometries(n_geoms, seed=seed)
    xs: list[list[float]] = []
    ys: list[list[float]] = []
    groups: list[int] = []
    feat = list(ALL_FEATURE_NAMES) if physics else list(FEATURE_NAMES)
    for gi, geom in enumerate(geoms):
        spec = spec_for(geom)
        if scaled_mass:
            spec = scale_internals(spec)
        if ballast:
            spec = add_ballast(spec)
        base = physics_base_features(spec) if physics else {}
        for thrust in THRUST_LEVELS:
            row = [*map(float, geom), thrust]
            if physics:
                full = dict(base)
                full.update({
                    k: v for k, v in
                    physics_features(spec, thrust).items()
                    if k in DERIVED_FEATURE_NAMES
                })
                row.extend(full[name] for name in PHYSICS_FEATURE_NAMES)
            xs.append(row)
            ys.append(list(run_case(spec, thrust, duration=duration).values()))
            groups.append(gi)
        if progress and (gi + 1) % 10 == 0:
            print(f"  geometri {gi + 1}/{n_geoms}", flush=True)
    return (np.asarray(xs, dtype=float), np.asarray(ys, dtype=float),
            np.asarray(groups, dtype=int), feat,
            list(TARGET_NAMES))

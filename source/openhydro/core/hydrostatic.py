"""Hidrostatik hesaplar: ağırlık (W), kaldırma (B), denge çizmesi, GM ve g(η).

Tüm birimler SI: kütle [kg], hacim [m^3], kuvvet [N], basınç [Pa], boy [m].
Koordinat (Project.md §7): NED - gövde çerçevesi x ileri, y sağ, z aşağı
(sağ el kuralı). Referans noktası: kaldırma merkezi (CB). mass.py'deki cg_m
profil çerçevesindedir (x: burun orijinli, artan x kuyruğa doğru); CG'nin CB'ye
göre gövde çerçevesi konumu r_g = [cb_x - cg_x, cg_y, cg_z] biçiminde bulunur.
CG, CB'nin altında ise z_g > 0 (dikey kararlılık).

g(η), rijit gövde denkleminin geri getirici sargısıdır:
    M nu_dot + C(nu) nu + D(nu_r) nu_r + g(eta) = tau
çözülen biçimde nu_dot = M^-1 [tau - C nu - D nu_r - g]. g(η) bağımlılığı
yalnızca yunuslama (θ) ve yuvarlanma (φ) iledir; gidiş (ψ) eşitlenir. Kuvvet
terimi (B - W) * u, moment terimi -W * (r_G x u) biçimindedir; burada u, dünya
+z (NED'de aşağı) biriminin gövde çerçevesindeki görüntüsüdür (dunya_z_in_body).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import simpson
from scipy.optimize import brentq

from .geometry import RevolutionBody

G0 = 9.80665
RHO_SEAWATER = 1025.0
RHO_FRESHWATER = 998.0


# --------------------------------------------------------------------------- #
#  Temel kuvvetler
# --------------------------------------------------------------------------- #
def weight_n(mass_kg: float, g: float = G0) -> float:
    if mass_kg < 0.0:
        raise ValueError("mass_kg negatif olamaz")
    return mass_kg * g


def buoyancy_n(volume_m3: float, rho: float = RHO_SEAWATER, g: float = G0) -> float:
    if volume_m3 < 0.0:
        raise ValueError("volume_m3 negatif olamaz")
    if rho <= 0.0:
        raise ValueError("rho sifirdan buyuk olmali")
    return rho * volume_m3 * g


def net_vertical_force_n(
    mass_kg: float,
    volume_m3: float,
    rho: float = RHO_SEAWATER,
    g: float = G0,
) -> float:
    """B - W (pozitif: su üstüne çıkar, negatif: batar, sifir: dengede)."""
    return buoyancy_n(volume_m3, rho, g) - weight_n(mass_kg, g)


def neutral_buoyancy_mass_kg(volume_m3: float, rho: float = RHO_SEAWATER) -> float:
    if volume_m3 < 0.0:
        raise ValueError("volume_m3 negatif olamaz")
    if rho <= 0.0:
        raise ValueError("rho sifirdan buyuk olmali")
    return rho * volume_m3


def hydrostatic_pressure_pa(
    depth_m: float,
    rho: float = RHO_SEAWATER,
    g: float = G0,
    p_atm_pa: float = 101325.0,
) -> float:
    if depth_m < 0.0:
        raise ValueError("depth_m negatif olamaz")
    return p_atm_pa + rho * g * depth_m


# --------------------------------------------------------------------------- #
#  Su cekimi (draft) ve batmis hacim
# --------------------------------------------------------------------------- #
def _segment(height_m: float, radius_m: float) -> tuple[float, float]:
    """Dairesel kesitte su cekimi h icin (alan, keele gore yaricap agirligi).

    height_m, teknenin/govdenin dibinden (keel) su cizgisine kadar olcur.
    Donus: (kesit alani [m^2], batik hacmin agirlik merkezinin keele yuksekligi).
    """
    if radius_m <= 0.0 or height_m <= 0.0:
        return 0.0, 0.0
    if height_m >= 2.0 * radius_m:
        return float(np.pi * radius_m ** 2), radius_m
    a = radius_m - height_m
    s = float(np.sqrt(max(radius_m ** 2 - a ** 2, 0.0)))
    alpha = float(np.arccos(a / radius_m))
    area = radius_m ** 2 * alpha - a * s
    denom = 2.0 * alpha - float(np.sin(2.0 * alpha))
    delta = 0.0 if denom <= 1e-15 else 4.0 * radius_m * float(np.sin(alpha)) ** 3 / (
        3.0 * denom
    )
    return max(area, 0.0), max(radius_m - delta, 0.0)


@dataclass(frozen=True)
class SubmergedProperties:
    draft_m: float
    volume_m3: float
    kb_m: float
    i_roll_m4: float

    @property
    def bm_m(self) -> float:
        if self.volume_m3 <= 0.0:
            raise ValueError("Batik hacim sifir; BM hesaplanamaz")
        return self.i_roll_m4 / self.volume_m3


def submerged_properties(body: RevolutionBody, draft_m: float) -> SubmergedProperties:
    """Yatay duran eksenel simetrik govdenin su cekimi altindaki ozellikleri.

    Simetrik govdeler (silindir vb.) icin analitik kesit formulune dayanir;
    dusuk draft icin Simpson ile istasyon bazinda toplanir.
    """
    geo = body.properties()
    if draft_m < 0.0:
        raise ValueError("draft_m negatif olamaz")
    x, r = geo.x_m, geo.r_m

    areas = np.zeros_like(r)
    cents = np.zeros_like(r)
    for i, ri in enumerate(r):
        areas[i], cents[i] = _segment(draft_m, float(ri))

    volume = float(simpson(areas, x=x))
    if volume <= 0.0:
        raise ValueError(
            "Batik hacim sifir; su cekimi govdeyi kesmiyor (draft artirin)"
        )
    kb = float(simpson(areas * cents, x=x) / volume)

    widths = np.zeros_like(r)
    for i, ri in enumerate(r):
        if 0.0 < draft_m < 2.0 * ri:
            a = ri - draft_m
            widths[i] = 2.0 * float(np.sqrt(max(ri ** 2 - a ** 2, 0.0)))
    i_roll = float(simpson(widths ** 3 / 12.0, x=x))

    return SubmergedProperties(draft_m=float(draft_m), volume_m3=volume,
                               kb_m=kb, i_roll_m4=i_roll)


def draft_for_mass(
    body: RevolutionBody,
    mass_kg: float,
    rho: float = RHO_FRESHWATER,
) -> float:
    """Verilen kutleyi su ustunde tutan denge cekimi (draft) [m]."""
    if mass_kg <= 0.0:
        raise ValueError("mass_kg sifirdan buyuk olmali")
    geo = body.properties()
    if neutral_buoyancy_mass_kg(geo.volume_m3, rho) < mass_kg:
        raise ValueError(
            "Kutle tamamen batik durumda bile tasinamaz (kutle > rho * V)"
        )
    r_max = float(np.max(geo.r_m))
    target = mass_kg / rho

    def residual(h: float) -> float:
        try:
            volume = submerged_properties(body, h).volume_m3
        except ValueError:
            return -target  # h = 0 kesimi: hic batik hacim yok
        return volume - target

    hi = max(2.0 * r_max, 1e-9)
    return float(brentq(residual, 0.0, hi, xtol=1e-12, rtol=1e-12))


# --------------------------------------------------------------------------- #
#  Metasenter yuksekligi (GM)
# --------------------------------------------------------------------------- #
def metacentric_height_floating(kb_m: float, i_roll_m4: float,
                                volume_m3: float, kg_m: float) -> float:
    """Yuzen govde icin GM = KB + BM - KG, BM = I / V (pozitif = kararli)."""
    if volume_m3 <= 0.0:
        raise ValueError("volume_m3 sifirdan buyuk olmali")
    if i_roll_m4 < 0.0:
        raise ValueError("i_roll_m4 negatif olamaz")
    return kb_m + i_roll_m4 / volume_m3 - kg_m


def metacentric_height_submerged(kb_m: float, kg_m: float) -> float:
    """Tam batik govde icin GM = KB - KG (CG, CB altinda ise pozitif = kararli).

    Tam batik govdede su cekim alanina bagli BM terimi yoktur; kararlilik
    yalnizca CG'nin CB altinda olmasina baglidir.
    """
    return kb_m - kg_m


def righting_roll_moment_nm(weight_n_: float, bg_m: float, roll_rad: float) -> float:
    """Tam batik govdede yuvarlanma dengeleyici momenti M = -W * BG * sin(phi).

    bg_m > 0 ise CG CB altindadir; M, yuvarlanma acisinin tersine calisir
    (phi > 0 icin M < 0 -> dengeleyici)."""
    return -weight_n_ * bg_m * float(np.sin(roll_rad))


# --------------------------------------------------------------------------- #
#  g(eta): yercekimi + kaldirma vektoru
# --------------------------------------------------------------------------- #
def dunya_z_in_body(roll_rad: float, pitch_rad: float) -> np.ndarray:
    """Dunya +z (NED'de asagi) biriminin govde cercevesindeki birimi u(eta).

    u = [−sin(teta), cos(teta) sin(fii), cos(teta) cos(fii)] / norm; seviyede
    u = (0, 0, 1) yani govde +z (asagi). Ayni sey R(q)^T e_z = R satir 3'tur.
    """
    s_t, c_t = np.sin(pitch_rad), np.cos(pitch_rad)
    s_p, c_p = np.sin(roll_rad), np.cos(roll_rad)
    u = np.array([-s_t, c_t * s_p, c_t * c_p], dtype=float)
    return u / float(np.linalg.norm(u))


def restoring_wrench(
    cg_m,
    weight_n_: float,
    buoyancy_n_: float,
    roll_rad: float = 0.0,
    pitch_rad: float = 0.0,
) -> np.ndarray:
    """g(eta): govde cercevesinde 6B (kuvvet, moment) sargisi.

    cg_m: CG'nin CB'ye gore govde cercevesi konumu (r_g; x ileri, y sag,
    z asagi - CG CB altinda ise z > 0).
    Kuvvet = (B - W) * u,  Moment = -W * (r_G x u); u = dunya +z (asagi).
    EOM'da g terimi negatif girer: nu_dot = M^-1 [tau - ... - g].
    """
    cg = np.asarray(cg_m, dtype=float)
    if cg.shape != (3,):
        raise ValueError("cg_m uc boyutlu olmali")
    u = dunya_z_in_body(roll_rad, pitch_rad)
    force = (buoyancy_n_ - weight_n_) * u
    moment = -weight_n_ * np.cross(cg, u)
    return np.concatenate([force, moment])


def equilibrium_margin_n(
    mass_kg: float,
    volume_m3: float,
    rho: float = RHO_SEAWATER,
    g: float = G0,
) -> float:
    """Denge payı: |B - W| / W (kusursuz dengede 0)."""
    w = weight_n(mass_kg, g)
    if w <= 0.0:
        raise ValueError("weight sifirdan buyuk olmali")
    return abs(net_vertical_force_n(mass_kg, volume_m3, rho, g)) / w

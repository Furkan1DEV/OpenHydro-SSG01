"""Fizik-bilgilendirilmis oznitelikler (Faz 5.1 guclendirme).

Ham geometri (L, D, oranlar...) yeni bicimlere tasinmaz: LOGO testinde
model gormedigi geometride cahil kalir (distance/u_final R2 < 0). Cozum,
simulasyon KOSTURMADAN hesaplanan fizik degismezlerini girdi olarak vermek:
kutle/hacim/denge/kararlilik + analitik terminal hiz tahmini. Bunlar
`compute_properties` (motorun kullandigi AYNI fonksiyonlar) ve kapali
formulden gelir; maliyeti satir basi milisaniye mertebesindedir.

Base (itkisiz, geometri basina 1 kez) + turetilmis (itkiye bagli, satir
basina) olarak ikiye ayrilir; `build_dataset` onbellekli kullanir.
Toplam 18 fizik ozniteligi: 14 base + 4 turetilmis.
"""
from __future__ import annotations

import numpy as np

from ..api.engine import compute_properties
from ..design import DesignSpec

BASE_FEATURE_NAMES: tuple[str, ...] = (
    "volume_m3",
    "wetted_area_m2",
    "lateral_area_m2",
    "ld_ratio",
    "mass_kg",
    "neutral_mass_kg",
    "net_force_n",
    "equilibrium_margin",
    "gm_submerged_m",
    "cg_x_m",
    "cg_z_m",
    "iyy_kg_m2",
    "added_ax_kg",
    "added_tr_kg",
)
DERIVED_FEATURE_NAMES: tuple[str, ...] = (
    "u_term_est_mps",
    "thrust_to_weight",
    "munk_ratio",
    "pitch_omega2",
)
PHYSICS_FEATURE_NAMES: tuple[str, ...] = (
    BASE_FEATURE_NAMES + DERIVED_FEATURE_NAMES
)


def _f(x) -> float:
    return float(np.asarray(x, dtype=float).ravel()[0])


def physics_base_features(spec_dict: dict) -> dict[str, float]:
    """Itkiden bagimsiz 14 fizik ozniteligi (geometri basina 1 kez)."""
    props = compute_properties(DesignSpec.from_dict(spec_dict))
    geo, mass, hyd = props["geometry"], props["mass"], props["hydrostatic"]
    added = np.asarray(props["hydrodynamics"]["added_mass_diag_kg"],
                       dtype=float).ravel()
    inertia = np.asarray(mass["inertia_diag_kg_m2"], dtype=float).ravel()
    cg = np.asarray(mass["cg_m"], dtype=float).ravel()
    return {
        "volume_m3": _f(geo["volume_m3"]),
        "wetted_area_m2": _f(geo["wetted_area_m2"]),
        "lateral_area_m2": _f(geo["lateral_area_m2"]),
        "ld_ratio": _f(geo["ld_ratio"]),
        "mass_kg": _f(mass["mass_kg"]),
        "neutral_mass_kg": _f(mass["neutral_mass_kg"]),
        "net_force_n": _f(hyd["net_force_n"]),
        "equilibrium_margin": _f(hyd["equilibrium_margin"]),
        "gm_submerged_m": _f(hyd["gm_submerged_m"]),
        "cg_x_m": float(cg[0]),
        "cg_z_m": float(cg[2]),
        "iyy_kg_m2": float(inertia[1]),
        "added_ax_kg": float(added[0]),
        "added_tr_kg": float(added[1]),
    }


def physics_features(spec_dict: dict, thrust_n: float) -> dict[str, float]:
    """18 fizik ozniteligi: base + analitik terminal hiz, itki/agirlik,
    Munk kararlilik orani ve yunuslama dogal frekans karesi.

    u_term_est = sqrt(2*T / (rho*cd_x*A_ref)) - eksenel denge kapali formu
    (motorun `terminal_speed_surge` ile ayni fizik, vektor kurulumuna girmeden).

    munk_ratio = |M_munk| / |M_rest|: hiz-basinci kararsizlastirici
    yunuslama momentinin hidrostatik geri getirici momente orani.
    M_munk ~ (A_tr - A_ax)*U^2*alfa (ince-govde Munk turevi, N.m/rad);
    M_rest ~ W*GM. Oran >> 1 ise takla beklenir, < 1 stabil rejimdir.
    Model bu orani ogrenerek rejimi ayirt eder.

    pitch_omega2 = W*GM / Iyy: yunuslama dogal frekansinin karesi
    (lineer rejim salinim olcegi; negatif olmaz cunku GM > 0 balastli).
    """
    base = physics_base_features(spec_dict)
    rho = float(spec_dict.get("rho", 1025.0))
    cd_x = float(spec_dict.get("cd_x", 0.30))
    d = float(spec_dict["D_max"])
    a_ref = float(np.pi * d ** 2 / 4.0)
    thrust = max(float(thrust_n), 1e-9)
    u_est = float(np.sqrt(2.0 * thrust / (rho * cd_x * a_ref)))
    weight = base["mass_kg"] * 9.80665
    gm = max(base["gm_submerged_m"], 1e-9)
    iyy = max(base["iyy_kg_m2"], 1e-12)
    d_added = base["added_tr_kg"] - base["added_ax_kg"]
    base["u_term_est_mps"] = u_est
    base["thrust_to_weight"] = thrust / weight
    # Munk turevi: (A_tr - A_ax)*U^2 (rad basina N.m); geri getirici: W*GM.
    munk_moment = d_added * u_est ** 2
    rest_moment = weight * gm
    base["munk_ratio"] = float(munk_moment / max(rest_moment, 1e-12))
    base["pitch_omega2"] = float(weight * gm / iyy)
    return base

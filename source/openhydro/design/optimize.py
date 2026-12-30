"""Tasarim sekmesi "Optimize et": kutle kisiti altinda en iyi geometri.

Bu modul yalnizca **ozellik hesabi** yapar (simulasyon yok); her degerlendirme
``DesignSpec.properties`` icindeki cekirdek fonksiyonlarin hafif bir alt
kumesini cagirir (geometri + kutle + gerekli hidrostatik/hidrodinamik terim).
Basinc merkezi ve su cekimi gibi pahali ara sonuclar hesaplanmaz; boylece
diferansiyel evrim butcesi saniyeler icinde kalir.

Kullanici hangi alanlarin **sabit** kalacagini ``free_vars`` ile belirler:
listede olmayan alanlar mevcut degerinde tutulur. Serbest alanlar:

    L, D_max, nose_ratio, tail_ratio, base_radius, nose_shape, tail_shape,
    wall_thickness (= wall_thickness_m), shell_density (= shell_density_kg_m3)

Amac fonksiyonlari (hepsi minimize edilir):

    min_drag  : F = 0.5 * rho * cd_x * (pi D^2 / 4) * v^2  (hedef hizda)
    max_ld    : -L/D_max
    min_mass  : toplam kutle (kutle kisiti bu modda kaldirilir)
    max_gm    : -GM (tam batik; GM = KB - KG)
    min_munk  : |Munk kutlesi| = |A33 - A11|

Kutle kisiti (min_mass disinda): |m - m0| / m0 <= mass_tolerance. Once ceza
fonksiyonu ile aranir, sonra en iyi aday kutle acisindan serbest bir alan
uzerinde ikili arama ile projeksiyon edilir; boylece donen tasarim kisiti
saglar. Mantik sinirlari da uygulanir: base_radius < D_max/2,
nose_ratio + tail_ratio <= 1, 2 <= L/D_max <= 15.

Sonuc sozlugu API sozlesmesiyle birebirdir (openhydro/api/optimize.py).
"""
from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import differential_evolution

from ..core.hydrodynamics import added_mass_matrix
from ..core.hydrostatic import (buoyancy_n, metacentric_height_submerged,
                                weight_n)
from ..core.mass import mass_properties
from .spec import DesignSpec

# --------------------------------------------------------------------------- #
#  Alanlar, sinirlar, amaclar
# --------------------------------------------------------------------------- #
# Kullanicinin kisa adlari -> DesignSpec alan adlari.
FIELD_ALIASES: dict[str, str] = {
    "L": "L",
    "D_max": "D_max",
    "nose_ratio": "nose_ratio",
    "tail_ratio": "tail_ratio",
    "base_radius": "base_radius",
    "nose_shape": "nose_shape",
    "tail_shape": "tail_shape",
    "wall_thickness": "wall_thickness_m",
    "wall_thickness_m": "wall_thickness_m",
    "shell_density": "shell_density_kg_m3",
    "shell_density_kg_m3": "shell_density_kg_m3",
}

# DesignIn (openhydro/api/schemas.py) slider sinirlariyla ayni; optimizasyon
# aramasi bu araligin disina cikamaz.
FIELD_LIMITS: dict[str, tuple[float, float]] = {
    "L": (0.15, 3.0),
    "D_max": (0.03, 0.50),
    "nose_ratio": (0.0, 1.0),
    "tail_ratio": (0.0, 1.0),
    "base_radius": (0.0, 0.25),
    "nose_shape": (1.0, 6.0),
    "tail_shape": (1.0, 6.0),
    "wall_thickness_m": (0.0005, 0.03),
    "shell_density_kg_m3": (400.0, 3000.0),
}

# Kutle projeksiyonunda tercih sirasi: amac fonksiyonunu en az etkileyen
# "kutle dugmesi" once denenir.
_MASS_KNOB_ORDER: tuple[str, ...] = (
    "wall_thickness_m", "shell_density_kg_m3", "D_max", "L",
    "base_radius", "nose_ratio", "tail_ratio", "nose_shape", "tail_shape",
)

OBJECTIVES: tuple[str, ...] = (
    "min_drag", "max_ld", "min_mass", "max_gm", "min_munk",
)

# properties_row()/PROP_COLUMNS ile ayni anahtarlar (before/after sozlugu).
_PROP_KEYS: tuple[str, ...] = (
    "mass_kg", "ld_ratio", "net_force_n", "equilibrium_margin",
    "gm_submerged_m", "wetted_area_m2", "munk_kg",
)

PENALTY_INFEASIBLE = 1.0e9
_MASS_WEIGHT = 50.0


# --------------------------------------------------------------------------- #
#  Yardimcilar
# --------------------------------------------------------------------------- #
def _prop_row(spec: DesignSpec) -> dict:
    """sweep.properties_row() ile ayni metrikler (design katmani bagimsiz)."""
    p = spec.properties()
    return {
        "mass_kg": float(p["mass"]["mass_kg"]),
        "ld_ratio": float(p["geometry"]["ld_ratio"]),
        "net_force_n": float(p["hydrostatic"]["net_force_n"]),
        "equilibrium_margin": float(
            p["hydrostatic"]["equilibrium_margin"]),
        "gm_submerged_m": float(p["hydrostatic"]["gm_submerged_m"]),
        "wetted_area_m2": float(p["geometry"]["wetted_area_m2"]),
        "munk_kg": float(p["hydrodynamics"]["munk_kg"]),
    }


def _mass_kg(spec_dict: dict) -> float:
    """Yalnizca toplam kutle (kutle projeksiyonu icin hizli yol)."""
    spec = DesignSpec.from_dict(spec_dict)
    body = spec.body()
    mp = mass_properties(
        body,
        shell_density_kg_m3=spec.shell_density_kg_m3,
        wall_thickness_m=spec.wall_thickness_m,
        shell_mass_kg=spec.shell_mass_kg,
        components=spec.component_list(),
        fins=spec.fin_list(),
    )
    return float(mp.mass_kg)


def _fast_metrics(spec: DesignSpec, objective: str) -> dict:
    """Amac ve kisit icin gerekli metrikler (pahali CP/draft hesabi yok)."""
    body = spec.body()
    geo = body.properties()
    mp = mass_properties(
        body,
        shell_density_kg_m3=spec.shell_density_kg_m3,
        wall_thickness_m=spec.wall_thickness_m,
        shell_mass_kg=spec.shell_mass_kg,
        components=spec.component_list(),
        fins=spec.fin_list(),
    )
    out = {
        "mass_kg": float(mp.mass_kg),
        "volume_m3": float(mp.volume_m3),
        "ld_ratio": float(spec.L / spec.D_max),
        "wetted_area_m2": float(geo.wetted_area_m2),
    }
    if objective == "max_gm":
        out["gm_submerged_m"] = float(metacentric_height_submerged(
            kb_m=0.0, kg_m=-float(mp.cg_m[2])))
    elif objective == "min_munk":
        a = added_mass_matrix(body, spec.rho, cg_x=None,
                             fins=spec.fin_list())
        out["munk_kg"] = float(a[2, 2] - a[0, 0])
    elif objective == "min_drag":
        # Islak kesit alani yerine nominal maksimum cap (sozlesme).
        area = math.pi * spec.D_max ** 2 / 4.0
        out["drag_n"] = 0.5 * spec.rho * spec.cd_x * area
    return out


def _objective_value(objective: str, spec: DesignSpec, metrics: dict,
                     target_speed_m_s: float) -> float:
    """Minimize edilecek ham amac degeri (isaret cevrimi burada)."""
    if objective == "min_drag":
        return float(metrics["drag_n"] * target_speed_m_s ** 2)
    if objective == "max_ld":
        return -float(metrics["ld_ratio"])
    if objective == "min_mass":
        return float(metrics["mass_kg"])
    if objective == "max_gm":
        return -float(metrics["gm_submerged_m"])
    if objective == "min_munk":
        return abs(float(metrics["munk_kg"]))
    raise ValueError(f"bilinmeyen amac: {objective}")


def _repair_logic(vals: dict, spec_dict: dict) -> dict:
    """Mantik sinirlarini yumusakca duzelt (keskin ceza yerine projeksiyon).

    - nose_ratio + tail_ratio > 1 ise oranlari ayni oranda kucultur.
    - base_radius, D_max/2 sinirinin hemen altina cekilir.
    Sabit (serbest olmayan) alanlara dokunulmaz; onlar icin ceza uygulanir.
    """
    vals = dict(vals)
    D = float(vals.get("D_max", spec_dict.get("D_max", 0.12)))
    if "base_radius" in vals and D > 0.0:
        cap = 0.999 * D / 2.0
        vals["base_radius"] = float(min(max(vals["base_radius"], 0.0), cap))
    nr = float(vals.get("nose_ratio", spec_dict.get("nose_ratio", 0.30)))
    tr = float(vals.get("tail_ratio", spec_dict.get("tail_ratio", 0.25)))
    if nr + tr > 1.0:
        if "nose_ratio" in vals and "tail_ratio" in vals:
            total = nr + tr
            vals["nose_ratio"] = float(nr / total)
            vals["tail_ratio"] = float(tr / total)
        elif "nose_ratio" in vals:
            vals["nose_ratio"] = float(max(0.0, 1.0 - tr))
        elif "tail_ratio" in vals:
            vals["tail_ratio"] = float(max(0.0, 1.0 - nr))
    return vals


def _normalise_free_vars(free_vars) -> list[dict]:
    """Kullanici girdisini dogrular; alan adi + etkin sinirlari dondurur."""
    if not free_vars:
        raise ValueError(
            "en az bir serbest degisken secilmeli (free_vars bos olamaz)")
    if not isinstance(free_vars, (list, tuple)):
        raise ValueError("free_vars bir liste olmali")

    seen_fields: set[str] = set()
    out: list[dict] = []
    for raw in free_vars:
        if isinstance(raw, str):
            raw = {"name": raw}
        if not isinstance(raw, dict):
            raise ValueError("her free_vars ogesi {name, min, max} olmali")
        name = str(raw.get("name", "")).strip()
        if name not in FIELD_ALIASES:
            raise ValueError(
                f"serbest degisken '{name}' taninmiyor "
                f"(izinli: {', '.join(sorted(set(FIELD_ALIASES)))})")
        field = FIELD_ALIASES[name]
        if field in seen_fields:
            raise ValueError(f"'{name}' birden fazla kez verilmis")
        seen_fields.add(field)
        try:
            lo = float(raw["min"])
            hi = float(raw["max"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"'{name}' icin min/max sayisal olmali") from exc
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"'{name}' sinirlari sonlu olmali")
        if not lo < hi:
            raise ValueError(f"'{name}' icin min < max olmali ({lo} >= {hi})")
        f_lo, f_hi = FIELD_LIMITS[field]
        lo = max(lo, f_lo)
        hi = min(hi, f_hi)
        if not lo < hi:
            raise ValueError(
                f"'{name}' araligi gecerli sinirlarla kesisimiyor "
                f"({f_lo}..{f_hi})")
        out.append({"name": name, "field": field, "min": lo, "max": hi})
    return out


def _project_mass(vals: dict, spec_dict: dict, vars_by_field: dict,
                  target_mass_kg: float, n_evals: list[int]) -> dict:
    """Kutleyi hedefe cek: serbest bir alan uzerinde ikili arama.

    Once ``_MASS_KNOB_ORDER`` sirasindaki alanlar denenir; kutle bu alanin
    alt/ust sinirinda hedefi kusatiyorsa 60 adimlik ikili arama yapilir.
    Kusatma yoksa alan atlanir. Hicbir alan kusatmiyorsa vals degismeden
    doner (cagiran taraf kutle uygunlugunu tekrar kontrol eder).
    """
    for field in _MASS_KNOB_ORDER:
        if field not in vals or field not in vars_by_field:
            continue
        lo = vars_by_field[field]["min"]
        hi = vars_by_field[field]["max"]

        def mass_at(v: float) -> float:
            n_evals[0] += 1
            return _mass_kg({**spec_dict, **vals, field: float(v)})

        m_lo, m_hi = mass_at(lo), mass_at(hi)
        if (m_lo - target_mass_kg) * (m_hi - target_mass_kg) > 0.0:
            continue
        a, b = lo, hi
        ma = m_lo
        for _ in range(60):
            mid = 0.5 * (a + b)
            mm = mass_at(mid)
            if (ma - target_mass_kg) * (mm - target_mass_kg) <= 0.0:
                b = mid
            else:
                a, ma = mid, mm
        out = dict(vals)
        out[field] = float(0.5 * (a + b))
        return out
    return dict(vals)


def _fmt_change(before: float, after: float, unit: str = "") -> str:
    if not math.isfinite(before) or not math.isfinite(after):
        return "—"
    suffix = f" {unit}" if unit else ""
    if abs(before) < 1e-12:
        return f"{before:.4g} → {after:.4g}{suffix}"
    pct = 100.0 * (after - before) / abs(before)
    return f"{before:.4g} → {after:.4g}{suffix} (%{pct:+.1f})"


# --------------------------------------------------------------------------- #
#  Ana giris noktasi
# --------------------------------------------------------------------------- #
def optimize_design(spec_dict: dict, objective: str = "min_drag",
                    free_vars=None, target_speed_m_s: float = 1.8,
                    mass_tolerance: float = 0.01,
                    max_iter: int = 60) -> dict:
    """Serbest alanlari degistirerek amaci minimize eden tasarim arar.

    Parametreler
    ------------
    spec_dict : mevcut tasarim (DesignSpec.to_dict / DesignIn.model_dump)
    objective : min_drag | max_ld | min_mass | max_gm | min_munk
    free_vars : [{"name": "L", "min": 0.7, "max": 1.3}, ...]
    target_speed_m_s : min_drag icin hedef hiz (m/s)
    mass_tolerance : |m-m0|/m0 ust siniri (min_mass modunda yok sayilir)
    max_iter : diferansiyel evrim iterasyon sayisi (varsayilan 60)

    Donus: {"ok", "objective", "best", "before", "after", "n_evals",
            "runtime_s", "constraints", "message", ...}
    """
    t_start = time.perf_counter()
    n_evals = [0]

    objective = str(objective)
    if objective not in OBJECTIVES:
        raise ValueError(
            f"bilinmeyen amac '{objective}' (izinli: {', '.join(OBJECTIVES)})")
    try:
        spec0 = DesignSpec.from_dict(dict(spec_dict or {}))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"gecersiz tasarim girdisi: {exc}") from exc

    try:
        target_speed_m_s = float(target_speed_m_s)
        mass_tolerance = float(mass_tolerance)
        max_iter = int(max_iter)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_speed_m_s, mass_tolerance ve max_iter "
                         "sayisal olmali") from exc
    if not math.isfinite(target_speed_m_s) or target_speed_m_s <= 0.0:
        raise ValueError("target_speed_m_s sifirdan buyuk olmali")
    if not math.isfinite(mass_tolerance) or mass_tolerance < 0.0:
        raise ValueError("mass_tolerance negatif olamaz")
    if mass_tolerance > 1.0:
        raise ValueError("mass_tolerance en fazla 1.0 (%,100) olabilir")
    if max_iter < 1:
        raise ValueError("max_iter en az 1 olmali")
    max_iter = min(max_iter, 500)

    var_list = _normalise_free_vars(free_vars)
    vars_by_field = {v["field"]: v for v in var_list}

    # --- Baslangic degerleri ------------------------------------------------
    before = _prop_row(spec0)
    mass0 = float(before["mass_kg"])
    mass_active = objective != "min_mass"

    base_metrics = _fast_metrics(spec0, objective)
    if objective == "min_drag":
        base_metrics["drag_n"] = (0.5 * spec0.rho * spec0.cd_x
                                  * math.pi * spec0.D_max ** 2 / 4.0)
    f0 = _objective_value(objective, spec0, base_metrics, target_speed_m_s)
    scale = abs(f0) if abs(f0) > 1e-12 else 1.0

    x0 = np.array([
        float(np.clip(float(getattr(spec0, v["field"])), v["min"], v["max"]))
        for v in var_list
    ])
    bounds = [(v["min"], v["max"]) for v in var_list]

    archive: list[dict] = []

    def evaluate(x) -> float:
        n_evals[0] += 1
        try:
            vals = {}
            for var, xi in zip(var_list, x):
                vals[var["field"]] = float(
                    np.clip(float(xi), var["min"], var["max"]))
            vals = _repair_logic(vals, spec_dict)
            trial = {**spec_dict, **vals}
            spec = DesignSpec.from_dict(trial)
            metrics = _fast_metrics(spec, objective)
            raw = _objective_value(objective, spec, metrics,
                                   target_speed_m_s)

            m = float(metrics["mass_kg"])
            rel = abs(m - mass0) / mass0 if mass0 > 0.0 else 0.0
            penalty = 0.0
            feasible = True

            if mass_active and rel > mass_tolerance:
                penalty += _MASS_WEIGHT * (rel - mass_tolerance) / max(
                    mass_tolerance, 1e-6)
                feasible = False

            ld = float(metrics["ld_ratio"])
            if ld < 2.0:
                penalty += 100.0 * (2.0 - ld)
                feasible = False
            elif ld > 15.0:
                penalty += 100.0 * (ld - 15.0)
                feasible = False

            br = float(vals.get("base_radius", spec0.base_radius))
            d_max = float(vals.get("D_max", spec0.D_max))
            if br >= d_max / 2.0:
                penalty += 100.0 * (br - d_max / 2.0 + 1e-12) / (d_max / 2.0)
                feasible = False

            score = raw / scale + penalty
            archive.append({
                "score": float(score), "vals": dict(vals),
                "raw": float(raw), "mass_kg": m, "rel": rel,
                "feasible": bool(feasible),
            })
            return float(score)
        except (ValueError, TypeError, ArithmeticError, FloatingPointError):
            return PENALTY_INFEASIBLE

    # Baslangic noktasi her zaman degerlendirilir (DE'nin x0'i da bu).
    score0 = evaluate(x0)

    res = differential_evolution(
        evaluate,
        bounds,
        maxiter=max_iter,
        popsize=12,
        tol=1e-6,
        polish=True,
        seed=42,
        x0=x0,
        updating="immediate",
        workers=1,
    )
    # polish sonucu arsivde olmayabilir; acikca degerlendir.
    evaluate(res.x)

    feasible_archive = [a for a in archive if a["feasible"]]
    if feasible_archive:
        best = min(feasible_archive, key=lambda a: a["score"])
        final_vals = dict(best["vals"])
    else:
        best = min(archive, key=lambda a: a["score"])
        final_vals = dict(best["vals"])
        if mass_active and best["rel"] > mass_tolerance:
            final_vals = _project_mass(final_vals, spec_dict, vars_by_field,
                                       mass0, n_evals)

    # Sabit alanlara dokunulmadigini garanti et.
    final_vals = {f: v for f, v in final_vals.items()
                  if f in vars_by_field}

    try:
        final_spec = DesignSpec.from_dict({**spec_dict, **final_vals})
        after = _prop_row(final_spec)
        final_metrics = _fast_metrics(final_spec, objective)
        if objective == "min_drag":
            final_metrics["drag_n"] = (0.5 * final_spec.rho * final_spec.cd_x
                                       * math.pi * final_spec.D_max ** 2 / 4.0)
        raw_after = _objective_value(objective, final_spec, final_metrics,
                                     target_speed_m_s)
        m_after = float(after["mass_kg"])
        rel_after = abs(m_after - mass0) / mass0 if mass0 > 0.0 else 0.0
        mass_ok = (not mass_active) or rel_after <= mass_tolerance + 1e-9
        ld_after = float(after["ld_ratio"])
        logic_ok = (ld_after >= 2.0 - 1e-9 and ld_after <= 15.0 + 1e-9
                    and final_spec.base_radius < final_spec.D_max / 2.0
                    and final_spec.nose_ratio + final_spec.tail_ratio
                    <= 1.0 + 1e-9)
        ok = bool(mass_ok and logic_ok)
    except (ValueError, TypeError, ArithmeticError):
        # Projeksiyon sonrasi bile gecersiz: son care olarak baslangica don.
        final_spec = spec0
        after = before
        raw_after = f0
        m_after = mass0
        rel_after = 0.0
        mass_ok, logic_ok, ok = False, False, False
        final_vals = {}

    best_out = {
        v["name"]: float(final_vals.get(v["field"],
                                        getattr(spec0, v["field"])))
        for v in var_list
    }

    # --- Rapor --------------------------------------------------------------
    changes_tr = ", ".join(
        f"{v['name']}={best_out[v['name']]:.6g}" for v in var_list)
    if objective == "min_mass":
        mass_note = ("kütle kısıtı bu modda kaldırıldı (serbest küçültme); "
                     "yalnızca mantık sınırları uygulandı")
    else:
        mass_note = (f"kütle {m_after:.4f} kg (başlangıç {mass0:.4f} kg, "
                     f"fark %{100.0 * rel_after:.2f} ≤ tolerans "
                     f"%{100.0 * mass_tolerance:.2f})")
    msg = (
        f"{objective}: {_fmt_change(f0, raw_after)} (amaç değeri). "
        f"{mass_note}. "
        f"L/D {before['ld_ratio']:.3f} → {after['ld_ratio']:.3f}. "
        f"Serbest: {changes_tr}. "
        f"{n_evals[0]} değerlendirme, "
        f"{time.perf_counter() - t_start:.2f} s."
    )
    if not ok:
        msg += (" UYARI: kütle/mantık kısıtı sağlanamadı; en iyi deneme "
                "döndürüldü, serbest aralıkları genişletin.")

    return {
        "ok": ok,
        "objective": objective,
        "best": best_out,
        "before": {k: float(before[k]) for k in _PROP_KEYS},
        "after": {k: float(after[k]) for k in _PROP_KEYS},
        "n_evals": int(n_evals[0]),
        "runtime_s": float(time.perf_counter() - t_start),
        "constraints": {
            "mass_tolerance": float(mass_tolerance),
            "mass_before_kg": float(mass0),
            "mass_after_kg": float(m_after),
            "mass_rel_change": float(rel_after),
            "mass_ok": bool(mass_ok),
            "mass_constraint_active": bool(mass_active),
            "logic_ok": bool(logic_ok),
            "ld_ratio": float(after["ld_ratio"]),
            "ld_bounds": [2.0, 15.0],
            "base_radius_lt_half_d_max": bool(
                final_spec.base_radius < final_spec.D_max / 2.0),
            "nose_tail_sum_le_1": bool(
                final_spec.nose_ratio + final_spec.tail_ratio <= 1.0 + 1e-9),
        },
        "objective_value": float(raw_after),
        "objective_before": float(f0),
        "target_speed_m_s": float(target_speed_m_s),
        "message": msg,
    }


__all__ = ["optimize_design", "OBJECTIVES", "FIELD_ALIASES", "FIELD_LIMITS"]

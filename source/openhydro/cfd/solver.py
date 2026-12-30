"""CFD orkestrasyonu: panel cozumu + sinir katmani + surukleme kirilimi."""
from __future__ import annotations

import time

import numpy as np

from ..design.spec import DesignSpec
from . import boundary_layer as bl
from . import panels as pn
from .post import compute_field

__all__ = ["run_cfd", "DEFAULT_NU", "CP_BASE"]

DEFAULT_NU = 1.05e-6      # deniz suyu ~15 C kinematik viskozite (m^2/s)
CP_BASE = -0.24           # taban basinc katsayisi (ampirik; taban suruklemesi)

_N_MIN = 20
_N_MAX = 600


def _summary(pan, ue, cp, drag, u_inf, nu, length_m, spec) -> dict:
    sep_x = drag["sep_x_m"]
    return {
        "cd_total": float(drag["cd_total"]),
        "cd_friction": float(drag["cd_friction"]),
        "cd_form": float(drag["cd_form"]),
        "cd_base": float(drag["cd_base"]),
        "sep_x_m": (None if sep_x is None else float(sep_x)),
        "sep_percent": (None if sep_x is None
                        else float(100.0 * sep_x / length_m)),
        "u_max_ms": float(np.max(ue)),
        "re_length": float(u_inf * length_m / nu),
        "ld_ratio": float(length_m / spec.D_max),
        "frontal_area_m2": float(np.pi * (spec.D_max / 2.0) ** 2),
        "wetted_area_m2": float(np.sum(2.0 * np.pi * pan.r_mid * pan.ds)),
    }


def _notes(pan, u_inf, nu, spec, drag, n_panels) -> list[str]:
    R = spec.D_max / 2.0
    af = np.pi * R ** 2
    notes = [
        ("Eksenel simetrik sabit siddetli kaynak (source) panel yontemi; "
         f"{n_panels} panel, yuzeyde normal hiz = 0 kosulu en kucuk karelerle "
         "cozuldu (singuler cekirdek eps ~ 0.15*panel ile regularize)."),
        ("Cp = 1 - (Ue/Uinf)^2. Tum Cd katsayilari on alan uzerinden "
         f"boyutsuzdur: A_front = pi*(D/2)^2 = {af:.3e} m^2."),
        ("Surtunme direnci: laminer Thwaites + turbulent Head entrainment; "
         "gecis Re_x = 5e5 (veya verilen konum) ile belirlendi."),
        ("Form (basinc) direnci yanal yuzeyde Cp entegrasyonu (dA = "
         "2*pi*r*ds): narin govdede kuyruk emmesi baskindir."),
        (f"Taban direnci ampirik taban basinci Cp_base = {CP_BASE:.2f} ile "
         "taban alani orani uzerinden eklendi (kuyruk izi potansiyel "
         "cozumde modellenmez, bu yuzden ayri eklenir)."),
        ("Govde tabani panellere kapatilmadi: potansiyel cozum yanal "
         "yuzeyde kurulur; taban ayrica modellendigi icin cift sayim yoktur."),
        ("Yuzey puruzlulugu, 3B (donel olmayan) etkiler ve pervane/kanatcik "
         "girisimi hesaba katilmadi; sonuclar muhendislik mertebesindedir."),
    ]
    if drag["sep_x_m"] is not None:
        pct = 100.0 * drag["sep_x_m"] / pan.x_node[-1]
        notes.append(
            f"Sinir katmani x = {drag['sep_x_m']:.3f} m (%~{pct:.0f}) "
            "noktasinda ayrildi; ayrilma sonrasi bolgede surukleme artisi "
            "kucultuldu -> gercek toplam Cd biraz daha yuksek olabilir.")
    else:
        notes.append(
            "Sinir katmani boyunca ayrilma tespit edilmedi (yapistirici akis "
            "varsayimi gecerli; narin govde icin beklenen).")
    notes.append(
        f"Re_L = {u_inf * spec.L / nu:.3e}; L/D = {spec.L / spec.D_max:.1f}. "
        "Narin (L/D > 5) sualti govdelerinde toplam Cd mertebesi ~0.1'dir.")
    return notes


def run_cfd(spec_dict: dict, u_inf: float = 1.8, n_panels: int = 160,
            nu: float = DEFAULT_NU, transition_x_m: float | None = None,
            include_field: bool = True, field_res: int = 60) -> dict:
    """Tam CFD akisi (Requirement: run_cfd -> dict).

    spec_dict : /api/design/profile ile ayni yapidaki tasarim sozlugu
    u_inf     : serbest akis hizi (m/s)
    n_panels  : meridyen panel sayisi
    nu        : kinematik viskozite (m^2/s)
    transition_x_m : istege bagli sabit gecis konumu (None -> Re_x=5e5)
    include_field  : 2B akinti alani hesabi
    field_res      : alan gridi cozunurlugu (res x res)
    """
    t0 = time.perf_counter()

    if not (0.01 <= u_inf <= 40.0):
        raise ValueError("u_inf 0.01 - 40 m/s araliginda olmali")
    if not (0.0 < nu <= 1e-3):
        raise ValueError("nu gecersiz (0 < nu <= 1e-3 m^2/s)")
    n_panels = int(n_panels)
    if not (_N_MIN <= n_panels <= _N_MAX):
        raise ValueError(f"n_panels {_N_MIN} - {_N_MAX} araliginda olmali")
    if transition_x_m is not None and transition_x_m <= 0.0:
        raise ValueError("transition_x_m pozitif olmali")

    spec = DesignSpec.from_dict(spec_dict)
    body = spec.body()
    pan = pn.build_panels(body, n_panels)
    A = pn.influence_matrix(pan)
    sigma = pn.solve_source_strengths(pan, u_inf, A)
    ue, cp, _us, _vs = pn.surface_velocity(pan, sigma, u_inf)

    blm = bl.integral_boundary_layer(
        pan.s_mid, pan.x_mid, ue, u_inf, nu, transition_x_m)
    cf = blm["cf"]

    R = spec.D_max / 2.0
    a_front = np.pi * R ** 2
    d_area = 2.0 * np.pi * pan.r_mid * pan.ds

    cd_friction = float(np.sum(cf * (ue / u_inf) ** 2 * d_area) / a_front)
    cd_form = float(np.sum(-cp * pan.nx * d_area) / a_front)
    base_radius = float(spec.base_radius)
    a_base = np.pi * base_radius ** 2
    cd_base = float(-CP_BASE * a_base / a_front)

    drag = {
        "cd_friction": cd_friction,
        "cd_form": cd_form,
        "cd_base": cd_base,
        "cd_total": cd_friction + cd_form + cd_base,
        "sep_x_m": blm["sep_x_m"],
    }

    summary = _summary(pan, ue, cp, drag, u_inf, nu, spec.L, spec)
    notes = _notes(pan, u_inf, nu, spec, drag, n_panels)

    out = {
        "ok": True,
        "summary": summary,
        "cp": {"x_m": pan.x_mid.tolist(),
               "r_m": pan.r_mid.tolist(),
               "cp": cp.tolist()},
        "ue": {"x_m": pan.x_mid.tolist(),
               "ue_ratio": (ue / u_inf).tolist(),
               "ue_ms": ue.tolist()},
        "cf": {"x_m": pan.x_mid.tolist(),
               "cf": cf.tolist(),
               "regime": blm["regime"].tolist()},
        "field": None,
        "notes": notes,
    }

    if include_field:
        out["field"] = compute_field(
            pan, sigma, u_inf, int(field_res), spec.L, R)

    out["summary"]["solve_time_s"] = float(time.perf_counter() - t0)
    return out

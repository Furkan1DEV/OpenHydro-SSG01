"""Parametre tarama: tek bir tasarim alani araliginda ozellik/simulasyon.

Faz 2d analiz ekrani icin: `param` alani [start, stop] araliginda `count`
noktada dogrusal taranir. Her noktada once DesignIn (slider sinirlari) ile
dogrulama yapilir, ardindan ozellikler hesaplanir; mode == "simulate"
oldugunda ayni girdilerle 6-DOF simulasyonu da kosulur ve seri ozetleri
eklenir. Cikti tablo + grafik icin duz satirlar halindedir.

Girdi dogrulama hatalari ValueError ile yukselir; API bunlari 422'ye cevirir.
"""
from __future__ import annotations

import math
import time

import numpy as np
from pydantic import ValidationError

from .engine import run_simulation, spec_from_dict
from .schemas import DesignIn

SWEEP_FIELDS: tuple[str, ...] = (
    "L", "D_max", "nose_ratio", "tail_ratio", "nose_shape", "tail_shape",
    "base_radius", "shell_density_kg_m3", "wall_thickness_m",
    "shell_mass_kg", "cd_x", "cd_n", "rho",
)

MAX_SIM_COUNT = 15

PROP_COLUMNS: list[dict] = [
    {"key": "mass_kg", "label": "Kütle", "unit": "kg"},
    {"key": "ld_ratio", "label": "L/D", "unit": ""},
    {"key": "net_force_n", "label": "B−W", "unit": "N"},
    {"key": "equilibrium_margin", "label": "Denge payı", "unit": ""},
    {"key": "gm_submerged_m", "label": "GM", "unit": "m"},
    {"key": "wetted_area_m2", "label": "Islak alan", "unit": "m²"},
    {"key": "munk_kg", "label": "Munk", "unit": "kg"},
]

SIM_COLUMNS: list[dict] = [
    {"key": "x_final_m", "label": "İleri konum x", "unit": "m"},
    {"key": "dz_final_m", "label": "Derinlik Δz", "unit": "m"},
    {"key": "u_final_mps", "label": "Son hız u", "unit": "m/s"},
    {"key": "theta_max_deg", "label": "En büyük |θ|", "unit": "°"},
]

# Ek/yardimci alan: UI her kolonun birimini tek yerden okusun diye.
# Mevcut "columns" listesi AYNEN korunur (additive degisiklik).
COLUMN_META: dict[str, dict[str, str]] = {
    c["key"]: {"label": c["label"], "unit": c["unit"]}
    for c in (*PROP_COLUMNS, *SIM_COLUMNS)
}


def properties_row(spec) -> dict:
    """Tasarim ozelliklerinden tarama satiri metriklerini secer."""
    p = spec.properties()
    return {
        "mass_kg": p["mass"]["mass_kg"],
        "ld_ratio": p["geometry"]["ld_ratio"],
        "net_force_n": p["hydrostatic"]["net_force_n"],
        "equilibrium_margin": p["hydrostatic"]["equilibrium_margin"],
        "gm_submerged_m": p["hydrostatic"]["gm_submerged_m"],
        "wetted_area_m2": p["geometry"]["wetted_area_m2"],
        "munk_kg": p["hydrodynamics"]["munk_kg"],
    }


def simulation_row(res: dict) -> dict:
    """Simulasyon serisinden ozet metrikleri (son deger + tepe deger)."""
    eta = np.asarray(res["eta"], dtype=float)
    nu = np.asarray(res["nu"], dtype=float)
    return {
        "x_final_m": float(eta[-1, 0]),
        "dz_final_m": float(eta[-1, 2] - eta[0, 2]),
        "u_final_mps": float(nu[-1, 0]),
        "theta_max_deg": float(np.rad2deg(np.max(np.abs(eta[:, 4])))),
    }


def _validate_variant(base: dict, param: str, value: float) -> None:
    """Tarama noktasinin DesignIn sinirlarini sagladigini dogrular."""
    d = dict(base)
    d[param] = value
    try:
        DesignIn(**d)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(v) for v in first.get("loc", ()))
        raise ValueError(
            f"{param}={value:g} gecersiz ({loc}: {first.get('msg', '')}) "
            f"— araligi daraltin"
        ) from exc


def sweep(spec_dict: dict, cfg: dict) -> dict:
    """Tek alani tarar; cikti: {param, mode, columns, rows, meta}.

    cfg alanlari: param, start, stop, count, mode ve SimulateIn girdileri
    (duration, dt, thrust_n, drag_on, p0, euler0, nu0, current).
    mode == "simulate" icin count MAX_SIM_COUNT ile sinirlidir; sim
    serileri yalnizca ozet metrikler icin kullanilir (max_points 2000).
    """
    param = str(cfg.get("param", "L"))
    mode = str(cfg.get("mode", "properties"))
    start = float(cfg.get("start", 0.0))
    stop = float(cfg.get("stop", 1.0))
    count = int(cfg.get("count", 11))

    if param not in SWEEP_FIELDS:
        raise ValueError(
            f"tarama alani '{param}' taninmiyor (izinli: {', '.join(SWEEP_FIELDS)})"
        )
    if mode not in ("properties", "simulate"):
        raise ValueError(f"bilinmeyen mod: '{mode}' (properties|simulate)")
    if count < 2:
        raise ValueError("count en az 2 olmali")
    if mode == "simulate" and count > MAX_SIM_COUNT:
        raise ValueError(
            f"simulate modunda count en fazla {MAX_SIM_COUNT} olabilir "
            f"({count} istendi) — sure uzuyor"
        )
    if not (math.isfinite(start) and math.isfinite(stop)):
        raise ValueError("start/stop sonlu sayi olmali")
    if start == stop:
        raise ValueError("start ile stop ayni olamaz (dar aralik)")

    try:
        DesignIn(**spec_dict)
    except ValidationError as exc:
        raise ValueError(f"gecersiz tasarim girdisi: {exc.errors()[0].get('msg')}") from exc

    sim_cfg = {
        "duration": float(cfg.get("duration", 10.0)),
        "dt": float(cfg.get("dt", 0.005)),
        "p0": tuple(cfg.get("p0", (0.0, 0.0, 0.0))),
        "euler0": tuple(cfg.get("euler0", (0.0, 0.0, 0.0))),
        "nu0": tuple(cfg.get("nu0", (0.0,) * 6)),
        "current": tuple(cfg.get("current", (0.0, 0.0, 0.0))),
        "thrust_n": float(cfg.get("thrust_n", 0.0)),
        "drag_on": bool(cfg.get("drag_on", True)),
        "max_points": 2000,
    }

    values = np.linspace(start, stop, count)
    rows: list[dict] = []
    t0 = time.perf_counter()
    for raw in values:
        value = float(raw)
        _validate_variant(spec_dict, param, value)
        d = dict(spec_dict)
        d[param] = value
        spec = spec_from_dict(d)
        metrics = properties_row(spec)
        if mode == "simulate":
            metrics.update(simulation_row(run_simulation(spec, sim_cfg)))
        rows.append({"value": value, **metrics})
    wall_s = time.perf_counter() - t0

    columns = list(PROP_COLUMNS)
    if mode == "simulate":
        columns = columns + list(SIM_COLUMNS)
    return {
        "param": param,
        "mode": mode,
        "columns": columns,
        "column_meta": dict(COLUMN_META),
        "rows": rows,
        "meta": {
            "count": count,
            "start": start,
            "stop": stop,
            "wall_time_s": float(wall_s),
            "duration": sim_cfg["duration"] if mode == "simulate" else None,
            "thrust_n": sim_cfg["thrust_n"] if mode == "simulate" else None,
        },
    }

"""CFD son islem: 2B akinti alani (hiz/Cp) ve basit streamlines.

Panel etkilerinden (x, r) duzlemindeki dugum noktalarinin hizlari
vektorize hesaplanir. Govde icindeki noktalar None ile maskelenir (Plotly
contour'da bosluk). Streamlines, hiz alaninda RK4 ile cozgul entegrasyonu
ile uretilir.
"""
from __future__ import annotations

import numpy as np

from . import panels as pn

__all__ = ["compute_field"]

# Streamline tohumlarinin yaricaplara gore konumlari (burun oncesi).
_SEED_FRACS = (0.35, 0.75, 1.25, 1.9)


def _body_radius(x_nodes: np.ndarray, r_nodes: np.ndarray, x):
    return np.interp(x, x_nodes, r_nodes)


def _mask_inside(x_nodes, r_nodes, X, Z, length, max_radius):
    """Govde icini (ve cok yakin cevresini) maskele."""
    Zr = np.abs(Z)
    rb = _body_radius(x_nodes, r_nodes, X)
    inside = (X >= 0.0) & (X <= length) & (Zr <= rb)
    # yuzeye cok yaklasan, tekilligi buyuten huc
    shell = (X >= -0.005 * length) & (X <= 1.005 * length) & (Zr <= rb + 0.01 * max_radius)
    return inside | shell


def _vel(pan, sigma, u_inf, pts_x, pts_r):
    u, v = pn.velocity_at_points(pan, sigma, u_inf, pts_x, pts_r)
    return u, v


def compute_field(pan, sigma, u_inf: float, res: int, length: float,
                  max_radius: float) -> dict:
    """2B (x, z=r) akinti alanini uretir.

    Donus:
      x, z    : grid koordinat eksenleri (liste, m)
      speed   : hiz buyuklugu matrisi [z][x] (m/s); govde ici None
      cp      : basinc katsayisi matrisi [z][x]; govde ici None
      streamlines : [{x: [...], z: [...]}, ...]
      body_profile: {x_m, r_m} govde konturu (contour ustune cizmek icin)
    """
    res = int(res)
    if res < 10:
        raise ValueError("field_resolution en az 10 olmali")
    if res > 240:
        raise ValueError("field_resolution en fazla 240 olmali")

    x = np.linspace(-0.3 * length, 1.3 * length, res)
    zmax = 2.6 * max_radius
    z = np.linspace(-zmax, zmax, res)
    X, Z = np.meshgrid(x, z)          # (res, res)

    u, v = _vel(pan, sigma, u_inf, X.ravel(), np.abs(Z).ravel())
    speed = np.sqrt(u ** 2 + v ** 2).reshape(X.shape)
    cp = 1.0 - (speed / u_inf) ** 2

    mask = _mask_inside(pan.x_node, pan.r_node, X, Z, length, max_radius)
    speed = np.where(mask, np.nan, speed)
    cp = np.where(mask, np.nan, cp)

    def _rows(arr):
        return [[(None if not np.isfinite(val) else float(val))
                 for val in row] for row in arr]

    return {
        "x": [float(v_) for v_ in x],
        "z": [float(v_) for v_ in z],
        "speed": _rows(speed),
        "cp": _rows(cp),
        "streamlines": _streamlines(pan, sigma, u_inf, length, zmax),
        "body_profile": {
            "x_m": pan.x_node.tolist(),
            "r_m": pan.r_node.tolist(),
        },
    }


def _vel_signed(pan, sigma, u_inf, px: np.ndarray, pz: np.ndarray):
    """(x, z) noktalarinda toplam hiz; z isaretine gore w duzeltilir."""
    u, v = pn.velocity_at_points(pan, sigma, u_inf, px, np.abs(pz))
    return u, np.where(pz < 0.0, -v, v)


def _streamlines(pan, sigma, u_inf, length, zmax, n_steps: int = 600,
                 h: float | None = None) -> list[dict]:
    """Hiz alaninda ileri dogru RK4 entegrasyonu (tum tohumlar vektorize).

    Butun tohum noktalari ayni anda ilerletilir; her RK4 asamasi tum noktalar
    icin tek bir panel toplami gerektirir -> tarayici butcesi icinde hizli.
    """
    seeds = []
    for frac in _SEED_FRACS:
        for sgn in (1.0, -1.0):
            seeds.append(sgn * frac * pan.max_radius_m)
    if h is None:
        h = 0.015 * length
    px = np.full(len(seeds), -0.2 * length)
    pz = np.asarray(seeds, dtype=float)
    active = np.ones(px.size, dtype=bool)
    traj_x: list[list[float]] = [[] for _ in seeds]
    traj_z: list[list[float]] = [[] for _ in seeds]

    x_lo, x_hi = -0.32 * length, 1.32 * length
    for _ in range(n_steps):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        for i in idx:
            traj_x[i].append(float(px[i]))
            traj_z[i].append(float(pz[i]))

        k1 = _vel_signed(pan, sigma, u_inf, px, pz)
        k2 = _vel_signed(pan, sigma, u_inf,
                         px + 0.5 * h * k1[0], pz + 0.5 * h * k1[1])
        k3 = _vel_signed(pan, sigma, u_inf,
                         px + 0.5 * h * k2[0], pz + 0.5 * h * k2[1])
        k4 = _vel_signed(pan, sigma, u_inf,
                         px + h * k3[0], pz + h * k3[1])
        sx = (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0
        sz = (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0
        mag = np.hypot(sx, sz)
        nxt_x = px + h * sx / np.maximum(mag, 1e-12)
        nxt_z = pz + h * sz / np.maximum(mag, 1e-12)

        rb = _body_radius(pan.x_node, pan.r_node, np.clip(nxt_x, 0.0, length))
        inside = ((nxt_x >= 0.0) & (nxt_x <= length)
                  & (np.abs(nxt_z) <= rb))
        out = (nxt_x < x_lo) | (nxt_x > x_hi) | (np.abs(nxt_z) > 1.35 * zmax)
        stuck = mag < 1e-9
        active = active & ~(inside | out | stuck) & (nxt_z == nxt_z)
        px = np.where(active, nxt_x, px)
        pz = np.where(active, nxt_z, pz)

    lines: list[dict] = []
    for i in range(len(seeds)):
        if len(traj_x[i]) > 3:
            lines.append({"x": traj_x[i], "z": traj_z[i]})
    return lines

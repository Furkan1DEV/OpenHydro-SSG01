"""OpenHydro-FV: kendi sonlu-hacim integral sınır tabakası çözücüsü.

Bu modül, SU2/OpenFOAM'ın yerine geçen bir RANS çözücüsü değildir. Ama
OpenHydro'nun fiziksel varsayımları açık, bağımsız ve hızlı bir çözücü
katmanıdır: inviscid panel çözümünden gelen dış kenar hızı :math:`U_e(s)`
üzerinde eksenel simetrik momentum-integral denklemi (Mangler yarıçap terimiyle)
çözülür:

    dθ/ds + (H + 2) (θ / Ue) dUe/ds + (θ / r) dr/ds = Cf / 2

Laminer bölgede Thwaites–Mangler dörtlemesi ve White (2006) Falkner–Skan
korelasyonu (λ = θ²/ν · dUe/ds ∈ [−0,09, +0,10]), türbülanslı bölgede
Buri basınç-gradyan parametresi (Γ = (θ/Ue)(dUe/ds) Re_θ^0,25) ile kararlı
yamuk integrasyonu kullanılır. Kuyruk konisinde ters basınç gradyanı ayrılma
sınırına (λ ≤ −0,09 veya Γ ≤ −0,06 veya Ue ≤ 0,10 U_max) ulaştığında bağlı
sınır tabakası varsayımı biter: ayrılma sonrasında duvar kayması Cf = 0 alınır
ve momentum kalınlığı bağlı-akış tekilliğiyle şişirilmez.

Sonuçlar "kendi çözücümüzün yalnız gövde integral-CFD ön tahmini" olarak
raporlanır; fiziksel deney veya 3B RANS doğrulaması iddiası değildir.
"""
from __future__ import annotations

import time

import numpy as np

from ..design.spec import DesignSpec
from . import panels

__all__ = ["run_custom_fv"]


def _white_laminar(lam: float) -> tuple[float, float]:
    """White (2006, Viscous Fluid Flow, Eq. 4-141) Falkner–Skan korelasyonu."""
    lam_c = float(np.clip(lam, -0.09, 0.10))
    S = max(lam_c + 0.09, 0.0) ** 0.62
    z = 0.25 - lam_c
    H = (
        2.0
        + 4.14 * z
        - 83.5 * z * z
        + 854.0 * (z ** 3)
        - 3337.0 * (z ** 4)
        + 4576.0 * (z ** 5)
    )
    return S, float(H)


def _closure(theta: float, ue: float, nu: float, s: float, transition_re: float) -> tuple[float, float, int]:
    """Sıfır basınç gradyanlı düz plaka Cf, H ve rejim (0 laminer, 1 türbülanslı) döndürür."""
    re_s = max(ue * max(s, 1e-9) / nu, 1.0)
    if re_s < transition_re:
        cf = 0.664 / np.sqrt(re_s)
        return float(np.clip(cf, 1e-5, 0.03)), 2.59, 0

    re_theta = max(ue * max(theta, 1e-9) / nu, 1.0)
    cf = 0.0592 / re_s ** 0.2
    if re_theta < 300.0:
        cf *= 0.85
    return float(np.clip(cf, 1e-5, 0.03)), 1.40, 1


def run_custom_fv(
    spec_dict: dict,
    u_inf: float = 0.6,
    n_cells: int = 180,
    rho: float | None = None,
    nu: float = 1.05e-6,
    transition_re: float = 5.0e5,
    include_profile: bool = True,
) -> dict:
    """Panel + sonlu hacim momentum-integral çözümünü çalıştır.

    ``n_cells`` meridyen sonlu hacim sayısıdır. Her hücre yüzeyde bir kontrol
    hacmini temsil eder; ağ bağımsızlığı için aynı tasarım farklı n_cells ile
    çalıştırılmalıdır.
    """
    t0 = time.perf_counter()
    if not (0.05 <= float(u_inf) <= 20.0):
        raise ValueError("u_inf 0.05–20 m/s aralığında olmalı")
    if not (20 <= int(n_cells) <= 800):
        raise ValueError("n_cells 20–800 aralığında olmalı")
    if not (0.0 < float(nu) <= 1e-3):
        raise ValueError("nu geçersiz")
    if not (1e4 <= float(transition_re) <= 5e6):
        raise ValueError("transition_re 1e4–5e6 aralığında olmalı")

    spec = DesignSpec.from_dict(spec_dict)
    rho_v = float(spec.rho if rho is None else rho)
    if not np.isfinite(rho_v) or rho_v <= 0.0:
        raise ValueError("rho pozitif olmalı")

    pan = panels.build_panels(spec.body(), int(n_cells))
    A = panels.influence_matrix(pan)
    sigma = panels.solve_source_strengths(pan, float(u_inf), A)
    ue_raw, cp, _, _ = panels.surface_velocity(pan, sigma, float(u_inf))
    ue_raw = np.asarray(ue_raw, dtype=float)
    ue = np.maximum(ue_raw, 1e-6)
    s = np.asarray(pan.s_mid, dtype=float)
    ds = np.asarray(pan.ds, dtype=float)
    theta, H, cf, regime = _march(ue_raw, s, nu, transition_re, r=pan.r_mid)
    return _observables(spec,pan,A,sigma,ue,cp,s,ds,theta,H,cf,regime,u_inf,n_cells,rho_v,nu,transition_re,t0,include_profile)


def _smooth_velocity_gradient(ue_safe: np.ndarray, s: np.ndarray) -> np.ndarray:
    """C1 gövde birleşimlerinde tek-hücre eğrilik sıçramasını yumuşatır; doğrusal Ue=a*s akışında tam türev verir."""
    n = len(ue_safe)
    raw = np.gradient(ue_safe, s, edge_order=1)
    span = float(s[-1] - s[0])
    if n < 5 or span <= 0.0:
        return raw
    half_win = max(0.025 * span, 1.5 * span / max(n - 1, 1))
    out = np.empty_like(raw)
    for i in range(n):
        mask = np.abs(s - s[i]) <= half_win
        if np.count_nonzero(mask) >= 3:
            sx = s[mask] - s[i]
            uy = ue_safe[mask] - ue_safe[i]
            denom = float(np.dot(sx, sx))
            out[i] = float(np.dot(sx, uy) / denom) if denom > 1e-24 else raw[i]
        else:
            out[i] = raw[i]
    return out


def _march(ue, s, nu, transition_re, r=None):
    """March Thwaites–Mangler laminar + Buri-bounded turbulent closure on supplied edge speeds."""
    ue_in = np.asarray(ue, dtype=float)
    s = np.asarray(s, dtype=float)
    n = len(ue_in)
    nu_f = float(nu)
    u_ref = max(float(np.max(ue_in)), 1e-6)

    # Küt burun durma noktasında ayrık kaynak-halkası hız aşımını s=0'dan doğrusal rampa ile düzenle.
    ue_reg = ue_in.copy()
    nose_lim = 0.15 * s[-1]
    bad_nose = np.flatnonzero((s <= nose_lim) & (ue_reg <= 0.05 * u_ref))
    if bad_nose.size:
        j = min(int(bad_nose[-1]) + 1, n - 1)
        if s[j] > 0.0 and ue_reg[j] > 0.0:
            ue_reg[:j] = ue_reg[j] * (s[:j] / s[j])

    ue_safe = np.maximum(ue_reg, 0.05 * u_ref)
    dUds = _smooth_velocity_gradient(ue_safe, s)

    has_r = r is not None
    if has_r:
        r_arr = np.maximum(np.asarray(r, dtype=float), 1e-6)
        drds = np.gradient(r_arr, s, edge_order=1)
        k0 = float(np.clip(s[0] * drds[0] / r_arr[0], 0.0, 1.0))
    else:
        r_arr = np.ones(n, dtype=float)
        drds = np.zeros(n, dtype=float)
        k0 = 0.0

    m0 = float(np.clip(s[0] * dUds[0] / ue_safe[0], 0.0, 1.0))

    theta = np.zeros(n, dtype=float)
    H = np.zeros(n, dtype=float)
    cf = np.zeros(n, dtype=float)
    regime = np.zeros(n, dtype=int)

    # Thwaites–Mangler başlangıç dörtlemesi (s=0..s[0]): düz plaka (m0=0), Hiemenz (m0=1, k0=0) ve Homann (m0=1, k0=1) uyumlu.
    i_quad = 0.45 * nu_f * (r_arr[0] ** 2) * (ue_safe[0] ** 5) * s[0] / (2.0 * k0 + 5.0 * m0 + 1.0)
    theta[0] = np.sqrt(max(i_quad / ((r_arr[0] ** 2) * (ue_safe[0] ** 6)), 1e-20))
    lam0 = (theta[0] ** 2 / nu_f) * dUds[0]
    s0_val, H[0] = _white_laminar(lam0)
    re_th0 = max(ue_safe[0] * theta[0] / nu_f, 1e-6)
    cf[0] = float(np.clip(2.0 * s0_val / re_th0, 0.0, 0.05))
    regime[0] = 0

    turbulent = False
    separated = False

    for i in range(1, n):
        h = s[i] - s[i - 1]
        re_s = max(ue_safe[i] * max(s[i], 1e-9) / nu_f, 1.0)
        if re_s >= transition_re:
            turbulent = True

        # Kuyruk açık-taban / arka durma bölgesinde bağlı sınır tabakası biter:
        if separated or (s[i] > 0.50 * s[-1] and ue_in[i] <= 0.10 * u_ref):
            separated = True
            theta[i] = theta[i - 1]
            cf[i] = 0.0
            H[i] = 2.80
            regime[i] = 2
            continue

        if not turbulent:
            f_prev = 0.45 * nu_f * (r_arr[i - 1] ** 2) * (ue_safe[i - 1] ** 5)
            f_curr = 0.45 * nu_f * (r_arr[i] ** 2) * (ue_safe[i] ** 5)
            i_cand = i_quad + 0.5 * h * (f_prev + f_curr)
            th_cand = np.sqrt(max(i_cand / ((r_arr[i] ** 2) * (ue_safe[i] ** 6)), 1e-20))
            re_thi = max(ue_safe[i] * th_cand / nu_f, 1e-6)
            lam_i = (th_cand ** 2 / nu_f) * dUds[i]
            if lam_i <= -0.09:
                if re_thi >= 200.0:
                    turbulent = True
                elif has_r and drds[i] < -0.02 and s[i] > 0.65 * s[-1]:
                    separated = True
                    theta[i] = theta[i - 1]
                    cf[i] = 0.0
                    H[i] = 3.55
                    regime[i] = 2
                    continue
                else:
                    i_quad = i_cand
                    theta[i] = th_cand
                    s_i, H[i] = _white_laminar(-0.089)
                    cf[i] = float(np.clip(2.0 * s_i / re_thi, 1e-5, 0.05))
                    regime[i] = 0
                    continue
            else:
                i_quad = i_cand
                theta[i] = th_cand
                s_i, H[i] = _white_laminar(lam_i)
                cf[i] = float(np.clip(2.0 * s_i / re_thi, 0.0, 0.05))
                regime[i] = 0
                continue

        re_s_a = max(ue_safe[i - 1] * max(s[i - 1], 1e-9) / nu_f, 1.0)
        re_th_a = max(ue_safe[i - 1] * max(theta[i - 1], 1e-10) / nu_f, 1.0)
        gamma_a = (theta[i - 1] / ue_safe[i - 1]) * dUds[i - 1] * (re_th_a ** 0.25)

        if gamma_a <= -0.06 and s[i] > 0.65 * s[-1]:
            separated = True
            theta[i] = theta[i - 1]
            cf[i] = 0.0
            H[i] = 2.80
            regime[i] = 2
            continue

        cf_a = float(np.clip(0.0592 / (re_s_a ** 0.2) * (0.85 if re_th_a < 300.0 else 1.0), 1e-5, 0.03))
        H_a = float(np.clip(1.40 - 6.0 * min(max(gamma_a, -0.06), 0.0), 1.35, 2.40))
        g_a = (H_a + 2.0) * dUds[i - 1] / ue_safe[i - 1] + (drds[i - 1] / r_arr[i - 1] if has_r else 0.0)

        cf_b = float(np.clip(0.0592 / (re_s ** 0.2) * (0.85 if re_th_a < 300.0 else 1.0), 1e-5, 0.03))
        H_b = H_a
        g_b = (H_b + 2.0) * dUds[i] / ue_safe[i] + (drds[i] / r_arr[i] if has_r else 0.0)

        num = theta[i - 1] * (1.0 - 0.5 * h * g_a) + 0.25 * h * (cf_a + cf_b)
        den = max(1.0 + 0.5 * h * g_b, 0.25)
        th_next = max(num / den, 1e-10)
        re_th_b = max(ue_safe[i] * th_next / nu_f, 1.0)
        gamma_b = (th_next / ue_safe[i]) * dUds[i] * (re_th_b ** 0.25)
        if gamma_b <= -0.06 and s[i] > 0.65 * s[-1]:
            separated = True
            theta[i] = theta[i - 1]
            cf[i] = 0.0
            H[i] = 2.80
            regime[i] = 2
            continue
        theta[i] = th_next
        cf[i] = float(np.clip(0.0592 / (re_s ** 0.2) * (0.85 if re_th_b < 300.0 else 1.0), 1e-5, 0.03))
        H[i] = float(np.clip(1.40 - 6.0 * min(max(gamma_b, -0.06), 0.0), 1.35, 2.40))
        regime[i] = 1

    return theta, H, cf, regime


def _observables(spec,pan,A,sigma,ue,cp,s,ds,theta,H,cf,regime,u_inf,n_cells,rho_v,nu,transition_re,t0,include_profile):
    R = float(spec.D_max / 2.0)
    area_ref = float(np.pi * R * R)
    d_area = 2.0 * np.pi * pan.r_mid * ds
    cd_skin = float(np.sum(0.5 * rho_v * ue * ue * cf * d_area * pan.tx) /
                     (0.5 * rho_v * float(u_inf) ** 2 * area_ref))
    cd_pressure = float(np.sum(-cp * pan.nx * d_area) / area_ref)
    cd_base = float(0.24 * np.pi * float(spec.base_radius) ** 2 / area_ref)
    cd_total = cd_skin + cd_pressure + cd_base

    # FV ağ inceltme çıktısı için yüzey dengesi: dış kenar hızının göreli
    # değişimi ve integral alanındaki negatif/sonsuz değerler görünür kılınır.
    residual = float(np.max(np.abs(np.diff(theta))) / max(np.max(theta), 1e-12))
    # Displacement thickness compared with local body radius. This engineering
    # screen flags loss of scale separation; it does not predict separation.
    thin_limit = 0.1
    thick = np.flatnonzero(H * theta >= thin_limit * pan.r_mid)
    first = int(thick[0]) if thick.size else None
    sep_idx = np.flatnonzero(regime == 2)
    first_sep = int(sep_idx[0]) if sep_idx.size else None
    out = {
        "ok": True,
        "solver": "OpenHydro-FV integral boundary-layer",
        "summary": {
            "cd_total": float(cd_total),
            "cd_skin": float(cd_skin),
            "cd_pressure": float(cd_pressure),
            "cd_base": float(cd_base),
            "drag_n": float(0.5 * rho_v * float(u_inf) ** 2 * area_ref * cd_total),
            "re_length": float(float(u_inf) * spec.L / float(nu)),
            "n_cells": int(n_cells),
            "transition_re": float(transition_re),
            "fv_residual": residual,  # legacy key: spatial change, not convergence
            "theta_relative_step_max": residual,
            "normal_bc_defect_rel": float(np.max(np.abs(A @ sigma / u_inf + pan.nx))),
            "thin_layer_screen": {"delta_star_over_radius_limit": thin_limit,
                                  "first_index": first,
                                  "first_s_m": None if first is None else float(s[first])},
            "separation_screen": {"first_index": first_sep,
                                  "first_s_m": None if first_sep is None else float(s[first_sep])},
            "solve_time_s": float(time.perf_counter() - t0),
        },
        "profile": None,
        "notes": [
            "Kendi OpenHydro çözücüsü: panel dış akışı + eksenel simetrik momentum-integral denklemi (yalnız gövde ön tahmini).",
            "Laminer kapanış: Thwaites–Mangler dörtlemesi + White Falkner–Skan korelasyonu; türbülanslı kapanış: Buri ters-basınç sınırı ile kararlı yamuk adımı.",
            "Bu sürüm tam 3B RANS/Navier–Stokes çözücüsü değildir; ayrılma sonrası (regime=2) Cf=0 alınır ve SU2/OpenFOAM/Fluent ile çapraz doğrulama gerektirir.",
            "Kanatçık ve pervane yükleri dahil değildir; taban terimi ampiriktir.",
        ],
    }
    if include_profile:
        out["profile"] = {
            "s_m": s.tolist(),
            "x_m": pan.x_mid.tolist(),
            "r_m": pan.r_mid.tolist(),
            "ue_ms": ue.tolist(),
            "cp": cp.tolist(),
            "theta_m": theta.tolist(),
            "cf": cf.tolist(),
            "H": H.tolist(),
            "thin_layer_local_ok": (H * theta < thin_limit * pan.r_mid).tolist(),
            "regime": regime.tolist(),
        }
    return out

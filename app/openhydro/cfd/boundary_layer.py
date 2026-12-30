"""Integral sinir katmani: laminer Thwaites + turbulent Head yontemi.

Girdiler panel orta noktalarindaki yay ekseni s, x ve dis kenar hizi Ue.
Cikti: Cf(s) dagilimi, sekil faktoru H(s), ayrilma noktasi.

Laminer (Thwaites, 1949)
------------------------
  theta^2 = 0.45 nu / Ue^6 * integral(Ue^5 ds)
  lambda  = theta^2 / nu * dUe/ds
  l(lambda) = (lambda + 0.09)^0.62
  Cf = 2 nu l / (Ue theta)
  Ayrilma: lambda <= -0.09  (duz plaka kontrolu: Cf -> 0.664/sqrt(Re_x))

Turbulent (Head, 1958 - entrainment yontemi)
--------------------------------------------
  Cf = 0.246 * 10^(-0.678 H) * Re_theta^(-0.268)     (Ludwieg-Tillmann)
  dtheta/ds = Cf/2 - (H + 2) theta/Ue dUe/ds
  d(H1 theta)/ds = 0.0306 (H1 - 3)^(-0.6169)          (entrainment)
  H1 = (delta - delta*)/theta ; ampirik H1(H) bagintisi tabloya alinip ters
  cozulur. Ayrilma kriteri: Cf -> 0 veya H >= 2.4.
"""
from __future__ import annotations

import numpy as np

__all__ = ["integral_boundary_layer", "thwaites", "head_turbulent",
           "H_TO_H1", "H1_TO_H"]

_H1_MIN = 3.05          # entrainment bagintisi (H1 - 3) icin guvenli alt sinir
_CF_CAP = 0.03          # cok ince on bolgelerde Cf ust siniri
_SEP_LAMBDA = -0.09     # Thwaites laminer ayrilma kriteri
_SEP_H = 2.4            # Head turbulent ayrilma sekil faktoru
_SEP_CF = 2e-4


def H_TO_H1(H):
    """Head ampirik H1(H) bagintisi (H = delta*/theta, H1 = (delta-delta*)/theta)."""
    H = np.asarray(H, dtype=float)
    a = 3.3 + 0.8234 * np.power(np.maximum(H - 1.1, 1e-6), -1.287)
    b = 3.3 + 1.5501 * np.power(np.maximum(H - 0.6778, 1e-6), -3.064)
    return np.where(H < 1.6, a, b)


_H_GRID = np.linspace(1.15, 8.0, 2000)
_H1_GRID = H_TO_H1(_H_GRID)


def H1_TO_H(H1):
    """H1 -> H ters cozumu (monoton azalan tablo uzerinden interp)."""
    H1 = np.asarray(H1, dtype=float)
    H1c = np.clip(H1, _H1_GRID[-1], _H1_GRID[0])
    return np.interp(H1c, _H1_GRID[::-1], _H_GRID[::-1])


def thwaites(s: np.ndarray, ue: np.ndarray, nu: float):
    """Laminer Thwaites: (theta, lambda, cf) dizileri."""
    s = np.asarray(s, dtype=float)
    ue = np.asarray(ue, dtype=float)
    if ue.size < 3:
        raise ValueError("Thwaites icin en az 3 istasyon gerekli")
    ue_floor = max(1e-6, 1e-4 * float(np.max(ue)))
    uec = np.maximum(ue, ue_floor)

    due = np.gradient(uec, s, edge_order=1)
    integrand = uec ** 5
    seg = 0.5 * (integrand[1:] + integrand[:-1]) * np.diff(s)
    integral = np.concatenate([[0.0], np.cumsum(seg)])

    theta2 = 0.45 * nu * integral / uec ** 6
    theta = np.sqrt(np.maximum(theta2, 0.0))
    lam = theta2 / nu * due

    l = np.power(np.maximum(lam + 0.09, 0.0), 0.62)
    with np.errstate(divide="ignore", invalid="ignore"):
        cf = 2.0 * nu * l / (uec * theta)
    cf = np.where(theta > 0.0, cf, 0.0)
    cf = np.clip(np.nan_to_num(cf), 0.0, _CF_CAP)
    # burnun tam ucunda (ilk istasyon) surukleme katkisi ihmal edilir
    cf[0] = 0.0
    return theta, lam, cf


def head_turbulent(s: np.ndarray, ue: np.ndarray, nu: float, i0: int,
                   theta0: float, h0: float = 1.4):
    """i0 indisinden itibaren Head entrainment entegrasyonu.

    Donus: (cf, H, theta, sep_index) ; sep_index None ise ayrilma yok.
    """
    s = np.asarray(s, dtype=float)
    ue = np.asarray(ue, dtype=float)
    n = ue.size
    ue_floor = max(1e-6, 1e-4 * float(np.max(ue)))
    uec = np.maximum(ue, ue_floor)
    due = np.gradient(uec, s, edge_order=1)

    cf = np.zeros(n)
    Hh = np.full(n, np.nan)
    theta = np.full(n, np.nan)
    sep_index: int | None = None

    theta_cur = max(theta0, 1e-7)
    H1_cur = float(H_TO_H1(h0))

    def deriv(i, theta_v, H1_v):
        H = float(H1_TO_H(H1_v))
        re_th = max(uec[i] * theta_v / nu, 1.0)
        cf_v = 0.246 * 10.0 ** (-0.678 * H) * re_th ** (-0.268)
        dtheta = cf_v / 2.0 - (H + 2.0) * theta_v / uec[i] * due[i]
        ent = 0.0306 * max(H1_v - 3.0, 0.05) ** (-0.6169)
        dH1 = (ent - H1_v * dtheta) / theta_v
        return cf_v, H, dtheta, dH1

    for i in range(i0 + 1, n):
        ds = s[i] - s[i - 1]
        if ds <= 0.0:
            ds = 1e-9
        cf_a, H_a, dth_a, dH1_a = deriv(i - 1, theta_cur, H1_cur)
        th_p = max(theta_cur + ds * dth_a, 1e-9)
        H1_p = max(H1_cur + ds * dH1_a, 3.0 + 1e-6)
        cf_b, H_b, dth_b, dH1_b = deriv(i, th_p, H1_p)
        theta_new = max(theta_cur + 0.5 * ds * (dth_a + dth_b), 1e-9)
        H1_new = max(H1_cur + 0.5 * ds * (dH1_a + dH1_b), 3.0 + 1e-6)
        H_new = float(H1_TO_H(H1_new))
        cf_new = 0.5 * (cf_a + cf_b)

        theta[i] = theta_new
        Hh[i] = H_new
        cf[i] = cf_new
        theta_cur, H1_cur = theta_new, H1_new

        if cf_new <= _SEP_CF or H_new >= _SEP_H:
            sep_index = i
            # ayrilmadan sonraki bolgede surukleme artisi ihmal edilir
            cf[i:] = 0.0
            Hh[i:] = H_new
            theta[i:] = theta_new
            break

    return np.clip(cf, 0.0, _CF_CAP), Hh, theta, sep_index


def integral_boundary_layer(s: np.ndarray, x: np.ndarray, ue: np.ndarray,
                            u_inf: float, nu: float,
                            transition_x_m: float | None = None,
                            auto_transition_re: float = 5.0e5):
    """Laminer + turbulent (gecisli) sinir katmani cozumu.

    transition_x_m None ise Re_x = auto_transition_re olan nokta kullanilir
    (profil icinde bulunamazsa tamamen laminer kalir). Verilirse o konumdan
    itibaren turbulent Head yontemi devreye girer.

    Donus sozlugu: cf, theta, H, sep_s, sep_x_m, transition_x_m, regime.
    """
    s = np.asarray(s, dtype=float)
    x = np.asarray(x, dtype=float)
    ue = np.asarray(ue, dtype=float)
    n = s.size

    theta_lam, lam, cf_lam = thwaites(s, ue, nu)

    # laminer ayrilma indisi
    lam_sep = np.where(lam <= _SEP_LAMBDA)[0]
    lam_sep_i = int(lam_sep[0]) if lam_sep.size else None

    # gecis konumunu coz
    lam_sep_x = float(x[lam_sep_i]) if lam_sep_i is not None else None
    trans_x = transition_x_m
    if trans_x is not None and not (0.0 < trans_x < float(x[-1])):
        trans_x = None
    if trans_x is None:
        x_auto = auto_transition_re * nu / max(u_inf, 1e-9)
        if 0.0 < x_auto < float(x[-1]):
            trans_x = x_auto
    # Laminer ayrilma gecisi tetikler (laminer ayrilma kabarcigi): ayrilma
    # gecisten once olursa gecis oraya cekilir, akis turbulent olarak surer.
    if lam_sep_x is not None and (trans_x is None or lam_sep_x < trans_x):
        trans_x = lam_sep_x

    cf = cf_lam.copy()
    theta = theta_lam.copy()
    Hh = np.full(n, np.nan)
    sep_i: int | None = None
    regime = np.zeros(n, dtype=int)

    if trans_x is None:
        # tamamen laminer; laminer ayrilma varsa sonrasini kes
        sep_i = lam_sep_i
        if sep_i is not None:
            cf[sep_i:] = 0.0
    else:
        i_tr = int(np.searchsorted(x, trans_x))
        i_tr = min(max(i_tr, 1), n - 1)
        # laminer bolge (gecise kadar)
        if lam_sep_i is not None and lam_sep_i < i_tr - 1:
            # beklenmeyen durum: gecis oncesi laminer ayrilma -> sonrasini kes
            sep_i = lam_sep_i
            cf[lam_sep_i:] = 0.0
        else:
            regime[i_tr:] = 1
            theta0 = max(theta_lam[i_tr], 1e-7)
            cf_t, H_t, th_t, sep_t = head_turbulent(
                s, ue, nu, i_tr, theta0)
            cf[i_tr:] = cf_t[i_tr:]
            theta[i_tr:] = th_t[i_tr:]
            Hh[i_tr:] = H_t[i_tr:]
            if sep_t is not None:
                sep_i = sep_t

    sep_s = float(s[sep_i]) if sep_i is not None else None
    sep_x = float(x[sep_i]) if sep_i is not None else None

    return {
        "cf": cf,
        "theta": theta,
        "H": Hh,
        "sep_s": sep_s,
        "sep_x_m": sep_x,
        "transition_x_m": trans_x,
        "regime": regime,       # 0 laminer, 1 turbulent
        "sep_index": sep_i,
        "lambda": lam,
    }

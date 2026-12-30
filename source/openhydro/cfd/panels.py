"""Eksenel simetrik sabit siddetli kaynak (source) panel yontemi.

Govde, donusum yuzeyi (body of revolution) olarak N tane halka paneline
(conical frustum dilimi) ayrilir. Her panelde birim alana sabit kaynak
siddeti sigma varsayilir; panel ortasindaki kontrol noktasinda normal hiz
sifir kosulu (gövde gecirmezligi) saglanir.

Fizik/notlar
------------
* Panel yuzeyi, meridyen (x-r) duzleminde esit yay uzunlugunda bolunur;
  boylece burun/kuyruk gibi hizli r degisimli bolgeler de iyi cozulur.
* Tek bir halka (ring) kaynagi icin hiz alanlari tam eliptik integrallerle
  (K, E) kapali formda verilir; her panel meridyen yay uzunlugu ds
  boyunca "cizgisel halka kaynagi" (q = sigma * ds) olarak modellenir.
* Oz-etki (self-influence) singulerligi: panelin kendi normal hiz katkisi
  yuzey sicramasi olarak +1/2 alinir (kaynak tabakasinin normal hiz
  sicramasi). Capraz panellerde cekirdek eps ~ 0.15*ds ile regularize edilir
  ve en kucuk kareler (Tikhonov) ile cozulur.
* Api dogrulamasi: kure (L=D, eliptik profil) icin Ue_ekvator ~ 1.5*Uinf,
  Cp_min ~ -1.25 (analitik) elde edilir; bkz. tests/test_cfd.py.

Tum birimler SI. Disariya acilan girdi/cikti numpy dizileridir.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ellipe, ellipk

from ..core.geometry import RevolutionBody

__all__ = [
    "PanelGeometry",
    "build_panels",
    "influence_matrix",
    "solve_source_strengths",
    "surface_velocity",
    "velocity_at_points",
]

# Cekirdek regularizasyonu: capraz panel mesafesi panel boyutunun bu
# kesri kadar yumusatilir (0 -> singuler, buyuk -> asiri sonumleme).
_EPS_FRAC = 0.15
# Kure testiyle kalibre edilen en kucuk kareler (Tikhonov) siddeti.
_REG = 1e-10


@dataclass(frozen=True)
class PanelGeometry:
    """Meridyen panellerinin geometrisi.

    Diziler uzunlugu N = panel sayisi:
      x_mid, r_mid : panel kontrol (orta) noktasi
      ds           : panel meridyen yay uzunlugu
      nx, nr       : dis normalin meridyen bilesenleri (x, r)
      tx, tr       : teget birim vektor (arti x yonu)
      x_node, r_node, s_node : N+1 dugum noktasi (profil konturu)
    """

    x_mid: np.ndarray
    r_mid: np.ndarray
    ds: np.ndarray
    nx: np.ndarray
    nr: np.ndarray
    tx: np.ndarray
    tr: np.ndarray
    x_node: np.ndarray
    r_node: np.ndarray
    s_node: np.ndarray

    @property
    def n(self) -> int:
        return int(self.x_mid.size)

    @property
    def s_mid(self) -> np.ndarray:
        return 0.5 * (self.s_node[:-1] + self.s_node[1:])

    @property
    def length_m(self) -> float:
        return float(self.s_node[-1])

    @property
    def max_radius_m(self) -> float:
        return float(np.max(self.r_node))

    @property
    def base_radius_m(self) -> float:
        return float(self.r_node[-1])


def build_panels(body: RevolutionBody, n_panels: int) -> PanelGeometry:
    """Govde profilini esit yay uzunlugunda n_panels halka paneline boler.

    Profil, nokta sayisi panellere gore yuksek cozunurlukte orneklenir
    (Simpson icin tek sayi), sonra esit yay uzunlugu ile panellere indirgenir.
    """
    if n_panels < 8:
        raise ValueError("n_panels en az 8 olmali")
    n_pts = max(801, 8 * int(n_panels) + 1)
    if n_pts % 2 == 0:
        n_pts += 1
    dense = RevolutionBody(body.params, n_points=n_pts)
    x, r = dense.profile()

    seg = np.hypot(np.diff(x), np.diff(r))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0.0:
        raise ValueError("profil uzunlugu sifir olamaz")
    s_node = np.linspace(0.0, s[-1], n_panels + 1)
    x_node = np.interp(s_node, s, x)
    r_node = np.interp(s_node, s, r)

    dx = np.diff(x_node)
    dr = np.diff(r_node)
    ds = np.hypot(dx, dr)
    if np.any(ds <= 0.0):
        raise ValueError("sifir uzunlukta panel olustu (profil bozuk)")
    tx, tr = dx / ds, dr / ds
    # meridyen duzleminde dis normal: (-dr, dx)/ds
    nx, nr = -dr / ds, dx / ds

    return PanelGeometry(
        x_mid=0.5 * (x_node[:-1] + x_node[1:]),
        r_mid=0.5 * (r_node[:-1] + r_node[1:]),
        ds=ds, nx=nx, nr=nr, tx=tx, tr=tr,
        x_node=x_node, r_node=r_node, s_node=s_node,
    )


def _ring_velocity(X, R, x0, a, eps):
    """Bir halka cizgisel kaynaginin (q = 1) hiz alani.

    Girdiler numpy yayin (broadcast) kurallariyla uyumlu olmali; tipik
    kullanim hedef noktalar (M,1), kaynak panelleri (1,N) seklindedir.

    Tam eliptik integrallerle:
      u = q*a/(4pi) * (x-x0) * I2
      v = q*a/(4pi) * (r*I2 - a*I3),  I3 = (A*I2 - I1)/B
    A = (x-x0)^2 + r^2 + a^2 + eps^2, B = 2*a*r.
    """
    X = np.asarray(X, dtype=float)
    R = np.asarray(R, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    a = np.asarray(a, dtype=float)
    eps = np.asarray(eps, dtype=float)

    A = (X - x0) ** 2 + R ** 2 + a ** 2 + eps ** 2
    B = 2.0 * a * R
    AB = np.maximum(A + B, 1e-300)
    m = np.clip(2.0 * B / AB, 0.0, 1.0 - 1e-12)
    K = ellipk(m)
    E = ellipe(m)

    sqrt_ab = np.sqrt(AB)
    I1 = 4.0 * K / sqrt_ab
    denom = np.maximum(A - B, 1e-300)
    I2 = 4.0 * E / (denom * sqrt_ab)

    u = a * (X - x0) * I2 / (4.0 * np.pi)

    with np.errstate(divide="ignore", invalid="ignore"):
        I3 = (A * I2 - I1) / B
        # B -> 0 (hedef eksen uzerinde): cos(theta) integrali ortalamada
        # sifir oldugundan I3 = 0. R -> 0 ise v simetri geregi 0.
        I3 = np.where(B < 1e-14, 0.0, I3)
        v = a * (R * I2 - a * I3) / (4.0 * np.pi)
    v = np.where(R < 1e-12, 0.0, v)
    return u, v


def influence_matrix(pan: PanelGeometry, eps_frac: float = _EPS_FRAC) -> np.ndarray:
    """Normal hiz etki matrisi A (N x N); A[i,j] kaynak yogunlugu basina.

    A_ij = ds_j * (u_ij * nx_i + v_ij * nr_i); kosegen yuzey sicramasi 1/2.
    """
    X = pan.x_mid[:, None]
    R = pan.r_mid[:, None]
    x0 = pan.x_mid[None, :]
    a = pan.r_mid[None, :]
    eps = (eps_frac * pan.ds)[None, :]
    u, v = _ring_velocity(X, R, x0, a, eps)
    A = (u * pan.nx[:, None] + v * pan.nr[:, None]) * pan.ds[None, :]
    np.fill_diagonal(A, 0.5)
    return A


def solve_source_strengths(
    pan: PanelGeometry, u_inf: float, A: np.ndarray | None = None,
    reg: float = _REG,
) -> np.ndarray:
    """Kaynak siddetlerini en kucuk karelerle cozer.

    A sigma = -Uinf * n_x  (normal hiz sifir). Mayisiklik icin hafif
    Tikhonov satirlari (sqrt(reg)*I) eklenir; np.linalg.lstsq kullanilir.
    """
    if A is None:
        A = influence_matrix(pan)
    b = -float(u_inf) * pan.nx
    n = pan.n
    if reg > 0.0:
        A_aug = np.vstack([A, np.sqrt(reg) * np.eye(n)])
        b_aug = np.concatenate([b, np.zeros(n)])
    else:
        A_aug, b_aug = A, b
    sigma = np.linalg.lstsq(A_aug, b_aug, rcond=None)[0]
    return sigma


def _induced_velocity(pan: PanelGeometry, sigma: np.ndarray, X, R,
                      eps_frac: float = _EPS_FRAC, skip_self: bool = False):
    """Govde panellerinin (X, R) noktalarinda dogurdugu (u, v) hiz alani.

    Hedef noktalar bloklara ayrilir, paneller ise tumu ile vektorize
    toplanir (Python dongusu yok) -> tarayici butcesi icinde hizli.
    """
    X = np.atleast_1d(np.asarray(X, dtype=float))
    R = np.asarray(R, dtype=float) * np.ones_like(X)
    m = X.size
    x0 = pan.x_mid[None, :]
    a = pan.r_mid[None, :]
    eps = (eps_frac * pan.ds)[None, :]
    q = sigma * pan.ds

    u = np.empty(m)
    v = np.empty(m)
    chunk = 4096
    for st in range(0, m, chunk):
        sl = slice(st, min(st + chunk, m))
        uu, vv = _ring_velocity(X[sl, None], R[sl, None], x0, a, eps)
        u[sl] = uu @ q
        v[sl] = vv @ q

    if skip_self and m == pan.n:
        # panelin kendi teget katkisi (ds -> 0 limitinde sifir) cikarilir
        su, sv = _ring_velocity(pan.x_mid, pan.r_mid, pan.x_mid, pan.r_mid,
                                eps_frac * pan.ds)
        u -= q * su
        v -= q * sv
    return u, v


def surface_velocity(pan: PanelGeometry, sigma: np.ndarray, u_inf: float,
                     eps_frac: float = _EPS_FRAC):
    """Yuzey teget hizi ve basinc katsayisi.

    Donus: (ue, cp, us, vs)
      ue : |V| (yuzey teget hizi, m/s)
      cp : 1 - (ue/u_inf)^2
      us, vs : kaynaklarin dogurdugu yatay/dikey hiz bilesenleri
    Kendi panelinin teget katkisi (ds -> 0 limitinde sifira gider) atlanir.
    """
    us, vs = _induced_velocity(pan, sigma, pan.x_mid, pan.r_mid,
                               eps_frac=eps_frac, skip_self=True)
    ue = (float(u_inf) + us) * pan.tx + vs * pan.tr
    cp = 1.0 - (ue / float(u_inf)) ** 2
    return ue, cp, us, vs


def velocity_at_points(pan: PanelGeometry, sigma: np.ndarray, u_inf: float,
                       x, r, eps_frac: float = _EPS_FRAC):
    """Serbest akis + panellerin (x, r) noktalarindaki toplam hizi."""
    us, vs = _induced_velocity(pan, sigma, x, r, eps_frac=eps_frac)
    return float(u_inf) + us, vs

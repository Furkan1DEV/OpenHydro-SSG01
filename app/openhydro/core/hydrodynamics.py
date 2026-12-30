"""Hidrodinamik hesaplar: eklenik kucul (elipsoid), surukleme ve D_lin.

Tum birimler SI: kucul [kg], kuvvet [N], moment [N m], hiz [m/s], alan [m^2].
Koordinat (Project.md 7): NED - govde cercevesi x ileri, y sag, z asagi
(sag el kurali); referans noktasi cg_x (None ise CB; sargilar hep ayni
referans hakkinda toplanir). Hizlar akisa gorelidir (nu_r); akintsiz suda
nu_r = nu.

EKLENIK KUCUL - elipsoid (potansiyel akis, Lamb k-faktorleri):
    alpha_i = a*b*c * int_0^inf ds / ((q_i^2 + s) * Delta),
    Delta   = sqrt((a^2+s)(b^2+s)(c^2+s)),  q = (a, b, c)
    k_i     = alpha_i / (2 - alpha_i),  A_i = rho * V * k_i,  V = (4/3) pi a b c
Dogrulamalar (tests/test_hydrodynamics.py):
    * kure: k = 1/2, alpha = 2/3, alpha1+alpha2+alpha3 = 2
    * prolate spheroid eksenel: k1 = G(e) kapal formu (Fitzpatrick 2016, UT Austin)
    * ince disk (oblat, c -> 0) normalinde A -> (8/3) rho R^3 (klasik deger)
    * spheroid icin kimlik: k2 = 1/(1 + 2 k1)
Govde icin ayni uzunluk ve ayni hacme sahip esdeger elipsoid kullanilir
(eksenel simetrik govdede A22 = A33). Acisal eklenik kuculler uzun govde
(strip) teorisiyle:
    A55 = A66 = rho*pi*int (x - x0)^2 r(x)^2 dx,  A44 = 0 (eksenel simetri)
    (x0: cg_x referansi, None ise CB)
Kanatcik (opsiyonel) normal yonlu duz levha kuculunu ekler:
    m_f = rho*pi*c^2*b/4 (2B levha sonucu), paralel eksen teoremiyle
    referans noktasina.

SURUKLEME:
    Eksenel  : X = -0.5*rho*cd_x*A_ref*|u|*u
    Caz akis : dF = -0.5*rho*cd_n*D(x)*|v_t(x)|*v_t(x) dx  (strip, yerel transvers hiz)
    Kanatcik : normal-yuk proxy'si CL = CL_a*sin(alpha), CL_a = pi*AR/2
               (Jones dusuk-AR ince-kanat limiti); projected-area pressure
               drag D = 0.5*rho*cd*A_proj*|v|^2, A_proj = S*|v.n|/|v|.
    D_lin    : nu0 civarinin dogrusallastirmasi, F(nu) ~ F(nu0) - D_lin (nu - nu0)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.integrate import quad, simpson

from .geometry import RevolutionBody
from .hydrostatic import RHO_SEAWATER


# --------------------------------------------------------------------------- #
#  Elipsoid eklenik kukle katsayilari
# --------------------------------------------------------------------------- #
def ellipsoid_alpha(a: float, b: float, c: float, axis: int = 0) -> float:
    """Elipsoidin verilen ekseni icin alpha (Lamb) integrali.

    s = sinh^2(u) donusumuyle [0, inf) araligi sonlu ve ustel azalan integrand
    elde edilir; adaptif Gauss-Kronrod (scipy quad) ile toplanir.
    """
    if min(a, b, c) <= 0.0:
        raise ValueError("elipsoid eksenleri sifirdan buyuk olmali")
    if axis not in (0, 1, 2):
        raise ValueError("axis 0, 1 veya 2 olmali")
    q = (a, b, c)[axis]

    def integrand(u: float) -> float:
        s = np.sinh(u) ** 2
        ds = 2.0 * np.sinh(u) * np.cosh(u)
        delta = np.sqrt((a * a + s) * (b * b + s) * (c * c + s))
        return a * b * c * ds / ((q * q + s) * delta)

    value, _ = quad(integrand, 0.0, 40.0, limit=400)
    return float(value)


def ellipsoid_k_factors(a: float, b: float, c: float) -> tuple[float, float, float]:
    """(k1, k2, k3): eklenik kukle / (rho*V) orani, i. eksen boyunca."""
    ks = []
    for axis in range(3):
        alpha = ellipsoid_alpha(a, b, c, axis)
        ks.append(alpha / (2.0 - alpha))
    return ks[0], ks[1], ks[2]


def spheroid_k_axial(a: float, b: float) -> float:
    """Spheroidda simetri eksenindeki k (a = simetri eksen yaricapi, b = ekvator).

    Prolate (a >= b): kapal form G(e) [Fitzpatrick 2016, UT Austin];
    oblat (a < b): tam elipsoid integrali. Kure sinirinda seri acilimi kullanilir
    (0/0 iptali onlenir).
    """
    if a <= 0.0 or b <= 0.0:
        raise ValueError("yaricaplar sifirdan buyuk olmali")
    if a < b:
        return ellipsoid_k_factors(b, b, a)[2]
    e2 = 1.0 - (b / a) ** 2
    if e2 < 1e-6:
        return 0.5 * (1.0 - 0.6 * e2)
    e = np.sqrt(e2)
    log_term = np.log((1.0 - e) / (1.0 + e)) / (2.0 * e)
    return float(-(1.0 + log_term) / (1.0 / (1.0 - e2) + log_term))


def spheroid_k_transverse(a: float, b: float) -> float:
    """Spheroidda simetri ekseni dikindeki k (kimlik: k2 = 1/(1 + 2 k1))."""
    return 1.0 / (1.0 + 2.0 * spheroid_k_axial(a, b))


def equivalent_ellipsoid(body: RevolutionBody) -> tuple[float, float, float]:
    """Govdenin ayni uzunluk ve ayni hacme sahip esdeger elipsoidu (a, b, c).

    Eksenel simetrik govde icin a = L/2 (boyun eksen), b = c; hacim esitliginden
    (4/3) pi a b^2 = V -> b = sqrt(3V/(4 pi a)).
    """
    geo = body.properties()
    a = body.params.L / 2.0
    b = np.sqrt(3.0 * geo.volume_m3 / (4.0 * np.pi * a))
    return a, float(b), float(b)


# --------------------------------------------------------------------------- #
#  Kanatcik (opsiyonel): kaldirma, surukleme ve eklenik kukle
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Fin:
    """Duzlemi eksen (x) iceren kanatcik (dikdortgen ya da daralan planform).

    phi_deg = 0 -> dikey kanat (duzlem x-z, normal -y), 90 -> yatay (x-y, normal z).
    h_m: kanatcik span orta duzleminin govde ekseninden uzakligi. Taperli
    finin gercek alan/kutle merkezi bu duzlemden analitik olarak kaydirilir.

    Planform (ic ice gecen iki ayar, varsayilan dikdortgen):
    - taper: uc/kok kordon orani. 1 -> dikdortgen, 0.5 -> daralan (kesik uc),
      0 -> ucgen. Alan = span*(chord + chord*taper)/2.
    - sweep_deg: geri supurme (pozitif = kuyruga dogru). Uc kordonunun koku
      kadar eksenel kaymasi; 0 + taper<1 -> simetrik elmas planform,
      pozitif sweep -> klasik geri supurulmus kanat.
    """
    chord_m: float
    span_m: float
    x_m: float                 # referans (cg_x) goreli eksenel konum, govde
                               # cercevesi x ileri: kuyrukta x_m < 0
    phi_deg: float = 0.0
    h_m: float = 0.0          # fin span-midplane offset from body axis
    cd: float = 1.1            # projected-area pressure-drag coefficient
    cl_alpha: float | None = None   # None -> Jones dusuk-AR limiti pi*AR/2
    cd_axial: float = 0.02     # duzlem-ici eksenel surtunme (ince levha)
    thickness_m: float = 0.002  # levha kalinligi (STL/CFD katisi icin)
    material: str = "generic"
    taper: float = 1.0         # uc/kok kordon orani [0, 1]
    sweep_deg: float = 0.0     # geri supurme acisi [+-75] (pozitif = kuyruga)

    def __post_init__(self) -> None:
        for name in ("chord_m", "span_m", "x_m", "phi_deg", "h_m", "cd",
                     "cd_axial", "thickness_m", "taper", "sweep_deg"):
            if not np.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} sonlu olmali")
        if self.cl_alpha is not None and not np.isfinite(float(self.cl_alpha)):
            raise ValueError("cl_alpha sonlu olmali")
        if self.chord_m <= 0.0 or self.span_m <= 0.0:
            raise ValueError("chord_m ve span_m sifirdan buyuk olmali")
        if self.cd <= 0.0:
            raise ValueError("cd sifirdan buyuk olmali")
        if self.cd_axial <= 0.0:
            raise ValueError("cd_axial sifirdan buyuk olmali")
        if self.thickness_m <= 0.0:
            raise ValueError("thickness_m sifirdan buyuk olmali")
        if not 0.0 <= self.taper <= 1.0:
            raise ValueError("taper [0, 1] araliginda olmali (0 = ucgen)")
        if abs(self.sweep_deg) > 75.0:
            raise ValueError("|sweep_deg| en fazla 75 derece olmali")
        if self.cl_alpha is not None and self.cl_alpha <= 0.0:
            raise ValueError("cl_alpha sifirdan buyuk olmali")
        from .materials import MATERIAL_NAMES
        if self.material not in MATERIAL_NAMES:
            raise ValueError(
                f"bilinmeyen malzeme: {self.material} "
                f"(beklenen: {', '.join(MATERIAL_NAMES)})")

    @property
    def tip_chord_m(self) -> float:
        """Uc kordonu: chord_m * taper."""
        return self.chord_m * self.taper

    @property
    def aspect_ratio(self) -> float:
        """En-boy orani AR = span^2 / planform alani (dikdortgende span/chord)."""
        return self.span_m ** 2 / self.area_m2

    @property
    def area_m2(self) -> float:
        """Planform alani: dogrusal daralmada span*(kok+uc)/2."""
        return self.span_m * (self.chord_m + self.tip_chord_m) / 2.0

    def lift_slope(self) -> float:
        """CL_alpha [1/rad]: verilen değer ya da Jones düşük-AR limiti pi*AR/2.

        This is a screening approximation, not a calibrated coefficient for
        the SSG-01 swept/tapered fins. The pilot AR range (0.582--1.099) also
        lies above the roughly AR<=0.5 range cited for extending this limit;
        treat it as extrapolative until SSG-01 fin CFD/measurement is accepted.
        """
        if self.cl_alpha is not None:
            return float(self.cl_alpha)
        return float(np.pi * self.aspect_ratio / 2.0)

    def span_dir(self) -> np.ndarray:
        """Kanat yonu (kume): phi = 0 -> +z, phi = 90 -> +y."""
        phi = np.radians(self.phi_deg)
        return np.array([0.0, np.sin(phi), np.cos(phi)])

    def normal(self) -> np.ndarray:
        """Kanat normali (kume): span_dir = x ^ normal."""
        phi = np.radians(self.phi_deg)
        return np.array([0.0, -np.cos(phi), np.sin(phi)])

    def centroid(self) -> np.ndarray:
        """Kanatcik agirlik merkezi (govde cercevesi, referans (cg_x) orijinli).

        h_m, finin chord/span orta duzleminin govde ekseninden uzakligidir.
        Taper varsa alan merkezi span orta duzleminde kalmaz. Koktan uca s
        icin alan-agirlikli ortalama:
            int_0^1 s*c(s) ds / int_0^1 c(s) ds = (1+2*lam) / (3*(1+lam))
        (lam=1 dikdortgen -> 1/2; lam=0 ucgen -> 1/3). Meshin span orta
        duzlemine gore alan merkezi kaymasi span*(lam-1)/(6*(1+lam)) olur.
        Sweep'in eksenel kaymasi da ayni agirlikli ortalamayla hesaplanir.
        Sonuç kuvvet/moment uygulama noktası ve fin kütle merkezidir.
        """
        lam = self.taper
        sweep_shift_x = (-self.span_m * np.tan(np.radians(self.sweep_deg))
                         * (1.0 + 2.0 * lam) / (3.0 * (1.0 + lam)))
        span_centroid_shift = (
            self.span_m * (lam - 1.0) / (6.0 * (1.0 + lam)))
        base = np.array([self.x_m + sweep_shift_x, 0.0, 0.0])
        return base + (self.h_m + span_centroid_shift) * self.span_dir()


def fin_added_mass(fin: Fin, rho: float = RHO_SEAWATER) -> np.ndarray:
    """Kanatcik eklenik kukle matrisi (6x6, referans (cg_x) orijinli).

    Duz levha normal yonlu kuklesi m = rho*pi*c^2*b/4. Daralan planformda
    serit entegrali c(s) dogrusal: int c(s)^2 ds = b*(cr^2 + cr*ct + ct^2)/3
    (dikdortgende 3c^2 -> eski formul birebir). Enerji
    T = 0.5*m*(n.v_pt)^2 biciminde yazilir (v_pt = v + omega x r); boylece
    paralel eksen ve acisal katki otomatik cikar:
        M = m * [[n n^T, n t^T], [t n^T, t t^T]],  t = r x n
    """
    if rho <= 0.0:
        raise ValueError("rho sifirdan buyuk olmali")
    cr, ct = fin.chord_m, fin.tip_chord_m
    m = rho * np.pi * fin.span_m * (cr * cr + cr * ct + ct * ct) / 12.0
    n = fin.normal()
    r = fin.centroid()
    t = np.cross(r, n)
    top = np.hstack([np.outer(n, n), np.outer(n, t)])
    bottom = np.hstack([np.outer(t, n), np.outer(t, t)])
    return m * np.vstack([top, bottom])


def added_mass_matrix(
    body: RevolutionBody,
    rho: float = RHO_SEAWATER,
    cg_x: float | None = None,
    fins: Sequence[Fin] = (),
) -> np.ndarray:
    """6x6 eklenik kukle matrisi M_A (kosegen + kanatcik katkisi).

    A11/A22/A33: esdeger elipsoidin tam cozumu (k = alpha/(2-alpha));
    A55 = A66: strip (uzun govde) integrali referans (cg_x) etrafinda;
    A44 = 0 (eksenel simetri; kanatciklarin katkisi eklenir).
    cg_x None ise CG yerine kaldirma merkezi (CB) kullanilir.
    """
    if rho <= 0.0:
        raise ValueError("rho sifirdan buyuk olmali")
    geo = body.properties()
    x0 = geo.cb_x_m if cg_x is None else float(cg_x)
    a, b, c = equivalent_ellipsoid(body)
    k1, k2, k3 = ellipsoid_k_factors(a, b, c)
    volume = geo.volume_m3
    xp = geo.x_m - x0
    a_pitch = rho * np.pi * float(simpson(xp ** 2 * geo.r_m ** 2, x=geo.x_m))
    matrix = np.diag(
        [rho * volume * k1, rho * volume * k2, rho * volume * k3,
         0.0, a_pitch, a_pitch]
    )
    for fin in fins:
        matrix = matrix + fin_added_mass(fin, rho)
    return matrix


# --------------------------------------------------------------------------- #
#  Surukleme
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DragParams:
    """Surukleme katsayilari.

    cd_x: eksenel (referans alan: en buyuk kesit, area_ref_m2 verilmezse
    govdenin capindan hesaplanir); cd_n: capraz akis (referans: istasyon capi
    D(x); varsayilan 0.45 - Case-5 CFD kalibrasyonu, 2 govde + 2 hiz).
    cy_lin: Dogrusal capraz-kaldirma egimi (boyutsuz, varsayilan 0.13).
    Case-3 bulgusu: ciplak govde yanal kuvveti dusuk acida DOGUSAL
    (Yv ~ 2 N/(m/s); 6 govdede cy 0.119-0.182, medyan 0.13).
    Istasyon basina f = -cy_lin*0.5*rho*|u|*D(x)*v eklenir
    (hizla olcekli sonum; kant: data/cfd/cd_calibration.json).
    cy_lin=0.0 yapilirsa katki tamamen kapanir (v1.0 davranisi).
    """
    cd_x: float = 0.30
    cd_n: float = 0.45
    area_ref_m2: float | None = None
    cy_lin: float = 0.13

    def __post_init__(self) -> None:
        if self.cd_x <= 0.0 or self.cd_n <= 0.0:
            raise ValueError("surukleme katsayilari sifirdan buyuk olmali")
        if self.cy_lin < 0.0:
            raise ValueError("cy_lin negatif olamaz")
        if self.area_ref_m2 is not None and self.area_ref_m2 <= 0.0:
            raise ValueError("area_ref_m2 sifirdan buyuk olmali")


def axial_drag_force_n(
    u_r: float, cd_x: float, area_m2: float, rho: float = RHO_SEAWATER
) -> float:
    """Eksenel surukleme: X = -0.5*rho*cd_x*A*|u|*u."""
    return -0.5 * rho * cd_x * area_m2 * abs(u_r) * u_r


def fin_projected_area_drag_force(
    v_loc, normal, area_m2: float, cd: float,
    rho: float = RHO_SEAWATER,
) -> np.ndarray:
    """Approximate pressure/form load normal to the fin surface.

    F = -1/2 rho S Cd |v.n| (v.n) n opposes normal relative flow. This is a
    low-order term, not a calibrated fin polar; lift and tangential friction
    are modeled separately in ``fin_wrench``.
    """
    velocity = np.asarray(v_loc, dtype=float)
    n = np.asarray(normal, dtype=float)
    if velocity.shape != (3,) or n.shape != (3,):
        raise ValueError("v_loc ve normal 3 boyutlu vektor olmali")
    normal_norm = float(np.linalg.norm(n))
    if normal_norm <= 0.0:
        return np.zeros(3)
    n = n / normal_norm
    normal_speed = float(np.dot(velocity, n))
    return -0.5 * rho * area_m2 * cd * abs(normal_speed) * normal_speed * n


def fin_wrench(
    nu_r, fin: Fin, rho: float = RHO_SEAWATER,
    deflection_rad: float = 0.0,
) -> np.ndarray:
    """Kanatcinin govdeye verdigi 6B kuvvet sargisi (kaldirma + surukleme).

    Yerel goreli hiz v = nu_r + omega x r (r: kanat agirlik merkezi).
    Duzlem-normal yuk proxy'si: alfa = atan2(-v.n, |v.x|), C_N ~= CL_a*sin(alfa)
    ve kuvvet n boyunca. Bu, ruzgar eksenlerinde tanimlanan kaldirma vektoru
    degildir; katsayi/polar kalibrasyonu, viskozite/Re, stall ve servo gecikmesi
    modele dahil degildir.

    Sürükleme: (1) yüzey normalindeki yaklaşık basınç/form yükü,
    -0.5*rho*S*Cd*|v.n|*(v.n)*n; (2) düzlem-içi sürtünme,
    -0.5*rho*S*Cd_axial*|v_t|*v_t. Projected-area Cd model varsayimidir,
    CFD/deneyle kalibre edilmiş bir fin poları değildir.
    """
    nu = np.asarray(nu_r, dtype=float)
    if nu.shape != (6,):
        raise ValueError("nu_r 6 boyutlu olmali")
    r = fin.centroid()
    v_loc = nu[:3] + np.cross(nu[3:], r)
    n = fin.normal()
    if deflection_rad:
        # Control surface rotates about its span axis; this changes the
        # local normal and therefore produces force only when there is flow.
        axis = fin.span_dir()
        n = (n * np.cos(deflection_rad)
             + np.cross(axis, n) * np.sin(deflection_rad)
             + axis * np.dot(axis, n) * (1.0 - np.cos(deflection_rad)))
    speed = float(np.linalg.norm(v_loc))
    if speed <= 0.0:
        return np.zeros(6)
    alpha = float(np.arctan2(-float(np.dot(v_loc, n)), abs(float(v_loc[0]))))
    area = fin.area_m2
    normal_load = 0.5 * rho * speed ** 2 * area * fin.lift_slope() * np.sin(alpha)
    vn = float(np.dot(v_loc, n))
    v_t = v_loc - vn * n
    vt = float(np.linalg.norm(v_t))
    drag_projected_area = fin_projected_area_drag_force(
        v_loc, n, area, fin.cd, rho)
    drag_friction = -0.5 * rho * area * fin.cd_axial * vt * v_t
    force = drag_projected_area + drag_friction + normal_load * n
    return np.concatenate([force, np.cross(r, force)])


def controlled_fin_wrench(nu_r, fins: Sequence[Fin], deflections_rad,
                         rho: float = RHO_SEAWATER) -> np.ndarray:
    """Tum finlerin sapma acilariyla urettiği toplam kontrol sargisi."""
    if len(fins) != len(deflections_rad):
        raise ValueError("fin ve sapma listeleri ayni uzunlukta olmali")
    out = np.zeros(6)
    for fin, delta in zip(fins, deflections_rad):
        out += fin_wrench(nu_r, fin, rho, float(delta))
    return out


def drag_wrench(
    nu_r,
    body: RevolutionBody,
    params: DragParams | None = None,
    cg_x: float | None = None,
    rho: float = RHO_SEAWATER,
    fins: Sequence[Fin] = (),
) -> np.ndarray:
    """Govde surukleme sargisi (6x1): eksenel + strip caz akis + kanatciklar.

    nu_r: akisa goreli govde hizi [u, v, w, p, q, r] (referans: cg_x; None ise CB).
    Yerel transvers hiz (govde cercevesi, xp = x_prof - x0 kuyruga dogru pozitif,
    referans noktanin govde konumu r_p = (-xp, 0, 0)):
        v(xp) = v - r*xp,  w(xp) = w + q*xp
    Moment kollari r_p x dF: My = +int xp*fz dx, Mz = -int xp*fy dx.
    Eksenel sonuc kuvvet referans noktada uygulanir (eksenel moment vermez).
    """
    if params is None:
        params = DragParams()
    nu = np.asarray(nu_r, dtype=float)
    if nu.shape != (6,):
        raise ValueError("nu_r 6 boyutlu olmali")
    geo = body.properties()
    x0 = geo.cb_x_m if cg_x is None else float(cg_x)
    area = params.area_ref_m2
    if area is None:
        area = float(np.pi * (geo.max_diameter_m / 2.0) ** 2)

    u, v, w = float(nu[0]), float(nu[1]), float(nu[2])
    q, r = float(nu[4]), float(nu[5])
    x = geo.x_m
    xp = x - x0

    force_x = axial_drag_force_n(u, params.cd_x, area, rho)

    vy = v - r * xp
    vz = w + q * xp
    diameter = 2.0 * geo.r_m
    fy = -0.5 * rho * params.cd_n * diameter * np.abs(vy) * vy
    fz = -0.5 * rho * params.cd_n * diameter * np.abs(vz) * vz
    if params.cy_lin > 0.0:
        # Dogrusal capraz-kaldirma (Case-3): hizla olcekli, kuadratikten bagimsiz.
        lin = -0.5 * rho * params.cy_lin * abs(u) * diameter
        fy = fy + lin * vy
        fz = fz + lin * vz
    wi = body.integration_weights()
    force_y = float(np.dot(wi, fy))
    force_z = float(np.dot(wi, fz))
    # govde cercevesi: r_p = (-xp, 0, 0), dF = (0, fy, fz)
    # -> M = r_p x dF = (0, +xp*fz, -xp*fy)
    moment_pitch = float(np.dot(wi, xp * fz))
    moment_yaw = float(-np.dot(wi, xp * fy))

    wrench = np.array(
        [force_x, force_y, force_z, 0.0, moment_pitch, moment_yaw]
    )
    for fin in fins:
        wrench = wrench + fin_wrench(nu, fin, rho)
    return wrench


def linearized_damping_matrix(
    nu0,
    body: RevolutionBody,
    params: DragParams | None = None,
    cg_x: float | None = None,
    rho: float = RHO_SEAWATER,
    fins: Sequence[Fin] = (),
    rel_step: float = 1e-6,
) -> np.ndarray:
    """D_lin: nu0 noktasinda suruklemenin dogrusallastirmasi (6x6).

    F(nu) ~ F(nu0) - D_lin @ (nu - nu0) olacak sekilde D_lin = -dF/dnu|nu0
    (merkezi sonlu farklar). Bu turev (dogrusallastirma) bicimidir: kuarek
    suruklemede D_ii = rho*cd_i*A_i*|nu_i| olur (katsayi formunun iki kati);
    boylece dogrusal analizdeki surukleme turevleri (N_r, Z_w ...) dogrudan alinir.
    """
    nu0 = np.asarray(nu0, dtype=float)
    if nu0.shape != (6,):
        raise ValueError("nu0 6 boyutlu olmali")

    def force(n: np.ndarray) -> np.ndarray:
        return drag_wrench(n, body, params, cg_x, rho, fins)

    jacobian = np.zeros((6, 6))
    for j in range(6):
        h = rel_step * max(abs(float(nu0[j])), 1.0)
        plus = nu0.copy()
        minus = nu0.copy()
        plus[j] += h
        minus[j] -= h
        jacobian[:, j] = (force(plus) - force(minus)) / (2.0 * h)
    return -jacobian


def pressure_center(
    body: RevolutionBody,
    params: DragParams | None = None,
    fins: Sequence[Fin] = (),
    rho: float = RHO_SEAWATER,
    u0_mps: float = 0.3,
    cg_x: float | None = None,
) -> dict:
    """Statik basinc merkezi (CP): dogrusal sonum matrisinden turetilir.

    u0 ileri hizinda D_lin = -dF/dnu alinir; yunuslama duzleminde
    My = xp_cp * Fz oldugundan xp_cp = D[4,2]/D[2,2]; sapma duzleminde
    Mz = -xp_cp * Fy oldugundan xp_cp = -D[5,1]/D[1,1] (isaretler
    `drag_wrench` moment kollarindan gelir). Donus profil cercevesindedir
    (x = 0 burun): buyuk x = kuyruga yakin.

    Kararlilik yorumu (OpenRocket kalibresi): x_cp > x_cg ise duzlem
    statik kararli (bozuntu kendini toplar). Kapsam: sonum/kaldirma
    kuvvetleri (strip + kanat); Munk atalet momenti ve hidrostatik
    geri-getirici (GM) dahil DEGILDIR - onlar ayri kalemlerdir.
    Payda ~0 ise (kuvvet uretmeyen duzlem) ilgili CP None doner.
    """
    if u0_mps <= 0.0:
        raise ValueError("u0_mps sifirdan buyuk olmali")
    if rho <= 0.0:
        raise ValueError("rho sifirdan buyuk olmali")
    geo = body.properties()
    x0 = geo.cb_x_m if cg_x is None else float(cg_x)
    d = linearized_damping_matrix([u0_mps, 0, 0, 0, 0, 0], body, params,
                                  cg_x, rho, fins)
    out: dict = {"u0_mps": float(u0_mps), "x0_m": float(x0)}
    den_p, num_p = float(d[2, 2]), float(d[4, 2])
    if abs(den_p) > 1e-12:
        out["xp_pitch_m"] = num_p / den_p
        out["xcp_pitch_m"] = float(x0) + num_p / den_p
    else:
        out["xp_pitch_m"] = None
        out["xcp_pitch_m"] = None
    den_y, num_y = float(d[1, 1]), float(d[5, 1])
    if abs(den_y) > 1e-12:
        out["xp_yaw_m"] = -num_y / den_y
        out["xcp_yaw_m"] = float(x0) - num_y / den_y
    else:
        out["xp_yaw_m"] = None
        out["xcp_yaw_m"] = None
    return out


def terminal_speed_surge(
    tau_x_n: float,
    body: RevolutionBody,
    params: DragParams | None = None,
    rho: float = RHO_SEAWATER,
) -> float:
    """Sabit ileri itkide dengelenen hiz: u = sqrt(2*tau/(rho*cd_x*A))."""
    if tau_x_n <= 0.0:
        raise ValueError("tau_x_n sifirdan buyuk olmali")
    if params is None:
        params = DragParams()
    geo = body.properties()
    area = params.area_ref_m2
    if area is None:
        area = float(np.pi * (geo.max_diameter_m / 2.0) ** 2)
    return float(np.sqrt(2.0 * tau_x_n / (rho * params.cd_x * area)))

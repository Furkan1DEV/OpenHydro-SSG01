"""6-DOF dinamik cekirdek: rijit govde denklemi, kuaterniyon kinematigi, RK4.

Koordinat (Project.md 7): NED - dunya ve govde cercevesi x ileri, y sag,
z asagi (sag el kurali). Referans noktasi kaldirma merkezi (CB); durum konumu
p, CB'nin dunya NED konumudur. mass.py profil cercevesindeki (x: burun orijinli,
artan x kuyruga dogru) cg_m/cb_m donusumleri:
    r_g = [cb_x - cg_x, cg_y, cg_z]   (govde cercevesi, z>0: CG CB altinda)
    I_body = S I_profile S,  S = diag(-1, 1, 1)   (x ekseni cevirilir)

Denklem (Fossen; Project.md 7):
    (M_RB + M_A) nu_dot + C_RB(nu) nu + C_A(nu_r) nu_r + F_sur(nu_r) + g(eta)
        = tau + tau_env
    nu_r = nu - [R(q)^T v_akinti; 0]
cozulen bicimde (bu modulde tau_tot = tau(t), kullanici kontrol + ortam sargisi):
    nu_dot = M^-1 [ tau_tot - C_RB nu - C_A nu_r - F_sur - g + M_A nu_c_dot ]
burada nu_c_dot = [d(R^T v_current)/dt; 0] sabit dunya-akintisi icin.
Sabit dunya-akintisinda, govde eksenindeki akinti bileşeni yonelimle degisir;
eklenik kutle ivmesi bu donusum terimini icerir. Tam batik govde varsayilir
(yuzey etkisi, hacim degisimi yok).

Kutle matrisleri (CB referansli, sabit):
    M_RB = [[m I, -m S(r_g)], [m S(r_g), I_O]],
    I_O  = I_G + m (r_g^2 I - r_g r_g^T)
    M_A  = added_mass_matrix (ayni referans, cg_x=None -> CB)
Coriolis kuvvetleri enerji yapisaldir (nu^T C nu = 0):
    C_RB nu = [ m w x (v + w x r_g) ; w x (I_O w) + m r_g x (w x v) ]
    C_A nu_r = [ w_r x b ; v_r x b + w_r x d ],
        b = A11 v_r + A12 w_r,  d = A21 v_r + A22 w_r

Enerji: E = 1/2 nu^T M nu + P,  P = -W z_G + B z_B (NED: z asagi derinlik).
g(eta) = restoring_wrench(r_g, W, B, fi, teta); EOM'da g terimi negatif girer.

Kinematik: q_dot = 1/2 q (x) [0, w], p_dot = R(q) v. Kuaterniyon (w, x, y, z)
skaler-ilk, govde->dunya; her RK4 adiminda renormalizasyon (Project.md 7).
Euler (ZYX: fi, teta, psi) yalnizca gosterim icindir.

Entegrasyon: sabit adimli RK4 (dt 1-5 ms onerilir).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .geometry import RevolutionBody
from .hydrodynamics import (DragParams, Fin, added_mass_matrix,
                            controlled_fin_wrench, drag_wrench, fin_wrench)
from .hydrostatic import G0, RHO_SEAWATER, restoring_wrench
from .mass import MassProperties
from .propulsion import PropellerSpec, operating_point_for_thrust


# --------------------------------------------------------------------------- #
#  Temel cebir
# --------------------------------------------------------------------------- #
def skew(a) -> np.ndarray:
    """3B vektoren skew-simetrik matrisi S(a): S(a) b = a x b."""
    a = np.asarray(a, dtype=float)
    if a.shape != (3,):
        raise ValueError("a uc boyutlu olmali")
    return np.array([
        [0.0, -a[2], a[1]],
        [a[2], 0.0, -a[0]],
        [-a[1], a[0], 0.0],
    ])


# --------------------------------------------------------------------------- #
#  Kuaterniyon (skaler ilk: w, x, y, z; govde -> dunya)
# --------------------------------------------------------------------------- #
def quat_normalize(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    if q.shape != (4,):
        raise ValueError("q dort boyutlu olmali")
    n = float(np.linalg.norm(q))
    if n <= 0.0:
        raise ValueError("kuaterniyon normu sifir olamaz")
    return q / n


def quat_multiply(a, b) -> np.ndarray:
    """Hamilton carpimi a (x) b (skaler ilk)."""
    w1, x1, y1, z1 = (float(v) for v in np.asarray(a, dtype=float))
    w2, x2, y2, z2 = (float(v) for v in np.asarray(b, dtype=float))
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_derivative(q, omega_body) -> np.ndarray:
    """q_dot = 1/2 q (x) [0, w] (govde acisal hizi w ile)."""
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=float))
    wx, wy, wz = (float(v) for v in np.asarray(omega_body, dtype=float))
    return 0.5 * np.array([
        -(x * wx + y * wy + z * wz),
        w * wx + y * wz - z * wy,
        w * wy + z * wx - x * wz,
        w * wz + x * wy - y * wx,
    ])


def quat_to_dcm(q) -> np.ndarray:
    """Govde -> dunya (NED) donusum matrisi R(q) (ortonormal, det = 1)."""
    w, x, y, z = (float(v) for v in quat_normalize(q))
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])


def quat_from_euler(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Euler (ZYX: fi, teta, psi) -> kuaterniyon."""
    cr, sr = np.cos(roll_rad / 2.0), np.sin(roll_rad / 2.0)
    cp, sp = np.cos(pitch_rad / 2.0), np.sin(pitch_rad / 2.0)
    cy, sy = np.cos(yaw_rad / 2.0), np.sin(yaw_rad / 2.0)
    return np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])


def euler_from_quat(q) -> np.ndarray:
    """Kuaterniyon -> Euler [fi, teta, psi] (ZYX, yalniz gosterim)."""
    r = quat_to_dcm(q)
    pitch = float(np.arcsin(np.clip(-r[2, 0], -1.0, 1.0)))
    roll = float(np.arctan2(r[2, 1], r[2, 2]))
    yaw = float(np.arctan2(r[1, 0], r[0, 0]))
    return np.array([roll, pitch, yaw])


# --------------------------------------------------------------------------- #
#  Kutle matrisi ve Coriolis (CB referansli)
# --------------------------------------------------------------------------- #
def r_g_from_mass_properties(mp: MassProperties) -> np.ndarray:
    """CG'nin CB'ye gore govde cercevesi konumu (profil -> govde donusumu)."""
    cg = np.asarray(mp.cg_m, dtype=float)
    cb = np.asarray(mp.cb_m, dtype=float)
    return np.array([cb[0] - cg[0], cg[1], cg[2]])


def inertia_body_frame(I_profile) -> np.ndarray:
    """Atalet profil cercevesinden govde cercevesine: S I S, S = diag(-1,1,1)."""
    I = np.array(I_profile, dtype=float)
    if I.shape != (3, 3):
        raise ValueError("atalet 3x3 olmali")
    I[0, 1] *= -1.0
    I[1, 0] *= -1.0
    I[0, 2] *= -1.0
    I[2, 0] *= -1.0
    return I


def rigid_body_mass_matrix(mass_kg: float, r_g, inertia_cg) -> np.ndarray:
    """M_RB (6x6, CB referansli): [[mI, -mS(r)], [mS(r), I_O]]."""
    if not math.isfinite(mass_kg) or mass_kg <= 0.0:
        raise ValueError("mass_kg sifirdan buyuk olmali")
    r = np.asarray(r_g, dtype=float)
    I_g = np.asarray(inertia_cg, dtype=float)
    if r.shape != (3,) or I_g.shape != (3, 3):
        raise ValueError("r_g 3, inertia_cg 3x3 boyutlu olmali")
    if not np.isfinite(r).all() or not np.isfinite(I_g).all():
        raise ValueError("mass properties must be finite")
    if not np.allclose(I_g, I_g.T, rtol=1e-12, atol=1e-12):
        raise ValueError("inertia_cg must be symmetric [kg m^2]")
    principal = np.linalg.eigvalsh(I_g)
    if principal[0] <= 0.0 or principal[2] > principal[0] + principal[1] + 1e-12:
        raise ValueError("inertia_cg must be positive and obey principal-inertia triangle inequalities")
    i_o = I_g + mass_kg * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r))
    M = np.zeros((6, 6))
    M[:3, :3] = mass_kg * np.eye(3)
    M[:3, 3:] = -mass_kg * skew(r)
    M[3:, :3] = mass_kg * skew(r)
    M[3:, 3:] = i_o
    return M


def rigid_body_coriolis_n(mass_kg: float, r_g, inertia_o, nu) -> np.ndarray:
    """C_RB(nu) nu (6,) - matris kurmadan capraz carpimlarla.

    [m w x (v + w x r) ; w x (I_O w) + m r x (w x v)]
    """
    nu = np.asarray(nu, dtype=float)
    if nu.shape != (6,):
        raise ValueError("nu 6 boyutlu olmali")
    r = np.asarray(r_g, dtype=float)
    v, w = nu[:3], nu[3:]
    top = mass_kg * np.cross(w, v + np.cross(w, r))
    bottom = np.cross(w, np.asarray(inertia_o, dtype=float) @ w) \
        + mass_kg * np.cross(r, np.cross(w, v))
    return np.concatenate([top, bottom])


def added_mass_coriolis_n(A, nu_r) -> np.ndarray:
    """C_A(nu_r) nu_r (6,): [w_r x b ; v_r x b + w_r x d], b = A11v+A12w, d = A21v+A22w."""
    A = np.asarray(A, dtype=float)
    nu_r = np.asarray(nu_r, dtype=float)
    if A.shape != (6, 6) or nu_r.shape != (6,):
        raise ValueError("A 6x6, nu_r 6 boyutlu olmali")
    v, w = nu_r[:3], nu_r[3:]
    b = A[:3, :3] @ v + A[:3, 3:] @ w
    d = A[3:, :3] @ v + A[3:, 3:] @ w
    return np.concatenate([np.cross(w, b), np.cross(v, b) + np.cross(w, d)])


# --------------------------------------------------------------------------- #
#  Enerji
# --------------------------------------------------------------------------- #
def kinetic_energy_j(nu, M) -> float:
    """T = 1/2 nu^T M nu [J] (CB referansli, referans bagimsiz)."""
    nu = np.asarray(nu, dtype=float)
    return 0.5 * float(nu @ np.asarray(M, dtype=float) @ nu)


def potential_energy_j(p_ned, q, r_g, weight_n_: float, buoyancy_n_: float) -> float:
    """P = -W z_G + B z_B [J] (NED derinlik: z asagi pozitif)."""
    p = np.asarray(p_ned, dtype=float)
    R = quat_to_dcm(q)
    z_b = float(p[2])
    z_g = z_b + float((R @ np.asarray(r_g, dtype=float))[2])
    return -weight_n_ * z_g + buoyancy_n_ * z_b


# --------------------------------------------------------------------------- #
#  Simulasyon
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SimResult:
    """Kosu ciktisi: zaman serileri (her adim kayitli).

    eta = [x, y, z, fi, teta, psi] (NED konum + Euler gosterimi),
    nu = [u, v, w, p, q, r] (govde hizlari), energy = toplam mekanik enerji.
    """

    t: np.ndarray          # (n,) [s]
    eta: np.ndarray        # (n, 6)
    quat: np.ndarray       # (n, 4) skaler ilk, govde -> dunya
    nu: np.ndarray         # (n, 6)
    energy: np.ndarray     # (n,) [J]
    servo_deflections_rad: np.ndarray | None = None  # (n, n_fin), optional


def _energy_and_eta(t: np.ndarray, p: np.ndarray, q: np.ndarray, nu: np.ndarray,
                    M: np.ndarray, r_g: np.ndarray, weight: float,
                    buoyancy: float) -> tuple[np.ndarray, np.ndarray]:
    """Vektorlesmis eta ve enerji serisi (dongu disi tek gecis)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    roll = np.arctan2(r21, r22)
    pitch = np.arcsin(np.clip(-r20, -1.0, 1.0))
    yaw = np.arctan2(r10, r00)
    eta = np.column_stack([p, roll, pitch, yaw])

    kinetic = 0.5 * np.einsum("ij,jk,ik->i", nu, M, nu)
    # z_G = z_B + (R r_g)_z = z_B + (R satir 3) . r_g
    rg = np.asarray(r_g, dtype=float)
    dz = r20 * rg[0] + r21 * rg[1] + r22 * rg[2]
    z_b = p[:, 2]
    potential = -weight * (z_b + dz) + buoyancy * z_b
    return eta, kinetic + potential


def _prepare_controller(controller: dict | None, d_bw: float) -> dict | None:
    """Kontrolor sozlugunu dogrular ve sabit kazanimlara cevirir.

    Desteklenen tipler:
        pid_depth     : sabit hedef derinlik (z, NED asagi +)
        depth_profile : zamanla degisen hedef derinlik (lineer interpolasyon)

    Konvansiyon (NED): z asagi pozitif, theta > 0 burun yukari. Derinlik
    hatasi e_z = z - z_hedef alinir; cok derinde (e_z > 0) burun yukari
    komutu verilir. Gorev tanimindaki "e_z = hedef - z" isaretinin tersi
    olabilir; bu isaret, asagidaki simulasyonla dogrulanmistir.

    Yaw fin komutu delta = Kp*e_psi - Kd*r biçimindedir. e_psi ve r
    radyan/radyan-saniye olduğundan Kp boyutsuz, Kd saniye birimindedir;
    sonuç radyan fin komutudur. ``servo_tau_s``, ``servo_rate_deg_s`` ve
    ``servo_deadband_deg`` verilirse isteğe bağlı düşük-mertebeli servo durumu
    komutu izler; varsayılan sıfır değerleri tarihsel ideal anlık aktüatörü
    korur. Fin stall'ı hiçbir kipte modellenmez.

    ``vertical_fin_area``, ``fin_lift_slope`` ve ``fin_lever_arm`` alanları
    yalnızca gerçek ``Fin`` nesnesi verilmediği eski soyut yaw-momenti
    kipinde kullanılır. ``fins`` mevcutsa kontrol girdileri gerçek
    ``fin_wrench`` hesabına uygulanır ve aşağıda soyut moment sıfırlanır;
    böylece bu üç parametre fin yüklü görev etiketlerini belirlemez.
    """
    if controller is None:
        return None
    if not isinstance(controller, dict):
        raise ValueError("controller sozluk olmali")

    ctype = str(controller.get("type", "")).strip()
    if ctype not in ("pid_depth", "depth_profile", "heading_hold", "depth_heading"):
        raise ValueError(
            "bilinmeyen kontrolor tipi: "
            f"{ctype or '(bos)'} (gecerli: pid_depth, depth_profile, heading_hold, depth_heading)")

    def gain(name: str, default: float) -> float:
        value = float(controller.get(name, default))
        if not math.isfinite(value):
            raise ValueError(f"controller.{name} must be finite")
        return value

    cfg: dict = {
        "type": ctype,
        "target_speed": gain("target_speed_ms", 1.0),
        "thrust_max": max(gain("thrust_max_n", 10.0), 0.0),
        "ku": max(gain("ku", 60.0), 0.0),
        "kp_depth": gain("kp_depth", 0.5),
        "max_pitch": abs(gain("max_pitch_deg", 25.0)) * math.pi / 180.0,
        "k_theta": gain("k_theta", 220.0),
        "k_q": gain("k_q", 65.0),
        # Heave (dusey) kanal: yuzdurme telafisi + PD. Yuzeyi pozitif
        # olan govde (B > W) yalnizca yunuslama momentiyle derinlikte
        # tutulamaz; dusey itici/balast yetkisi modellenir. Otorite her
        # zaman yuzdurme dengesini yenmek zorunda (B>>W hava-dolu ince
        # kabukta 30 N yetmezdi; arac yuzeye firlıyordu).
        "heave_ff": float(d_bw),
        "heave_kp": abs(gain("heave_kp", 25.0)),
        "heave_kd": abs(gain("heave_kd", 45.0)),
        "heave_max": max(abs(gain("heave_max_n", 30.0)),
                         1.5 * abs(float(d_bw))),
        "surface_depth": gain("surface_depth_m", 0.05),
        "target_heading": gain("target_heading_rad", 0.0),
        "kp_heading": max(gain("kp_heading", 8.0), 0.0),
        "kd_heading": max(gain("kd_heading", 4.0), 0.0),
        "yaw_moment_max": max(gain("yaw_moment_max_nm", 2.0), 0.0),
        "fin_deflection_max": abs(gain("fin_deflection_max_deg", 20.0)) * math.pi / 180.0,
        # Optional servo assumptions for controller studies. All are zero by
        # default, which preserves the historical ideal instantaneous fin.
        "servo_tau_s": max(gain("servo_tau_s", 0.0), 0.0),
        "servo_rate_deg_s": max(gain("servo_rate_deg_s", 0.0), 0.0),
        "servo_deadband_deg": max(gain("servo_deadband_deg", 0.0), 0.0),
        "fin_pitch_kp": max(gain("fin_pitch_kp", 2.0), 0.0),
        "fin_pitch_kd": max(gain("fin_pitch_kd", 0.8), 0.0),
        "vertical_fin_area": max(gain("vertical_fin_area_m2", 0.01725), 1e-6),
        "fin_lift_slope": max(gain("fin_lift_slope_per_rad", 2.5), 0.0),
        "fin_lever_arm": max(gain("fin_lever_arm_m", 0.255), 1e-4),
    }
    p = controller.get("propulsion")
    if isinstance(p, dict):
        cfg["propulsion"] = PropellerSpec(
            diameter_m=float(p.get("diameter_m", 0.075)),
            hub_diameter_m=float(p.get("hub_diameter_m", 0.024)),
            pitch_m=float(p.get("pitch_m", 0.060)),
            blades=p.get("blades", 3),
            max_rpm=float(p.get("max_rpm", 3600.0)),
            motor_power_w=float(p.get("motor_power_w", 75.0)),
            motor_efficiency=float(p.get("motor_efficiency", 0.55)),
            motor_max_torque_nm=float(p.get("motor_max_torque_nm", 0.25)),
            max_thrust_n=float(p.get("max_thrust_n", 6.0)),
            rotation_direction=p.get(
                "rotation_direction", p.get("propeller_rotation_direction", 1)),
        )
    elif isinstance(p, PropellerSpec):
        cfg["propulsion"] = p
    elif p is not None:
        raise ValueError("controller.propulsion must be a dict or PropellerSpec")

    if ctype in ("pid_depth", "depth_heading"):
        cfg["target_depth"] = gain("target_depth_m", 0.0)
    elif ctype == "depth_profile":
        schedule = controller.get("schedule")
        if not schedule:
            raise ValueError("depth_profile icin schedule gerekli")
        pts = [(float(p[0]), float(p[1])) for p in schedule]
        if not np.isfinite(pts).all():
            raise ValueError("controller.schedule must be finite")
        if any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
            raise ValueError("controller.schedule times must be strictly increasing")
        cfg["schedule_t"] = np.array([p[0] for p in pts], dtype=float)
        cfg["schedule_z"] = np.array([p[1] for p in pts], dtype=float)

    return cfg


def _depth_target(ctrl: dict, t: float) -> tuple[float, float]:
    """(hedef derinlik, hedef derinlik degisim hizi) - lineer interpolasyon."""
    if ctrl["type"] == "pid_depth":
        return float(ctrl["target_depth"]), 0.0
    ts, zs = ctrl["schedule_t"], ctrl["schedule_z"]
    if t <= ts[0]:
        return float(zs[0]), 0.0
    if t >= ts[-1]:
        return float(zs[-1]), 0.0
    i = int(np.searchsorted(ts, t, side="right")) - 1
    i = max(0, min(i, len(ts) - 2))
    span = float(ts[i + 1] - ts[i])
    if span <= 0.0:
        return float(zs[i + 1]), 0.0
    slope = float((zs[i + 1] - zs[i]) / span)
    return float(zs[i] + slope * (t - ts[i])), slope


def _make_deriv(
    body: RevolutionBody,
    mp: MassProperties,
    *,
    rho: float,
    drag_params: DragParams | None,
    fins: Sequence[Fin],
    current,
    tau: Callable[[float], np.ndarray] | None,
    controller: dict | None = None,
) -> Callable[[float, np.ndarray], np.ndarray]:
    """RK4 turev fonksiyonunu kurar: turev(t, y) -> y_dot, y = [p, q, nu] (13,).

    Sicak yol: sabitler (M^-1, A, r_g, I_O) onceden paketlenir, turev govde
    matematigini skaler olarak uygular. Sonuc, referans vektor fonksiyonlarin
    (restoring_wrench, rigid_body_coriolis_n, added_mass_coriolis_n,
    quat_derivative) birebir aynisidir - test_rhs_matches_reference_terms.
    """
    # Sicak yol on hazirliklari: sabitler skaler olarak paketlenir; rhs bu
    # sabitlerle yukaridaki denklemi dogrudan uygular (referans vektor
    # fonksiyonlarin birebir aynisi - test_rhs_matches_reference_terms).
    r_g = r_g_from_mass_properties(mp)
    rgx, rgy, rgz = float(r_g[0]), float(r_g[1]), float(r_g[2])
    I_body = inertia_body_frame(mp.inertia_cg_kg_m2)
    M_rb = rigid_body_mass_matrix(mp.mass_kg, r_g, I_body)
    A = np.ascontiguousarray(added_mass_matrix(body, rho, cg_x=None, fins=fins))
    M = M_rb + A
    M_inv = np.ascontiguousarray(np.linalg.inv(M))
    io = M_rb[3:, 3:]
    i00, i01, i02 = float(io[0, 0]), float(io[0, 1]), float(io[0, 2])
    i10, i11, i12 = float(io[1, 0]), float(io[1, 1]), float(io[1, 2])
    i20, i21, i22 = float(io[2, 0]), float(io[2, 1]), float(io[2, 2])
    mass = mp.mass_kg
    weight = mp.mass_kg * G0
    buoyancy = rho * mp.volume_m3 * G0
    d_bw = buoyancy - weight
    ctrl = _prepare_controller(controller, d_bw)
    servo_enabled = bool(
        ctrl is not None and fins
        and (ctrl["servo_tau_s"] > 0.0
             or ctrl["servo_rate_deg_s"] > 0.0
             or ctrl["servo_deadband_deg"] > 0.0)
    )
    n_fins = len(fins)
    servo_rate_rad_s = (math.radians(ctrl["servo_rate_deg_s"])
                        if servo_enabled else 0.0)
    servo_deadband_rad = (math.radians(ctrl["servo_deadband_deg"])
                          if servo_enabled else 0.0)
    current_vec = np.asarray(current, dtype=float)
    if current_vec.shape != (3,) or not np.isfinite(current_vec).all():
        raise ValueError("current must be a finite 3-vector [m/s]")
    cx, cy, cz = float(current_vec[0]), float(current_vec[1]), float(current_vec[2])
    has_current = bool(cx or cy or cz)
    drag_on = drag_params is not None
    t_func = tau
    zero_wrench = np.zeros(6)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        qw, qx, qy, qz = float(y[3]), float(y[4]), float(y[5]), float(y[6])
        u, v, w_, p_, q_, r_ = (float(y[7]), float(y[8]), float(y[9]),
                                float(y[10]), float(y[11]), float(y[12]))

        # R (govde -> dunya) elemanlari; ucuncu satir u = dunya +z (asagi)
        r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
        r01 = 2.0 * (qx * qy - qw * qz)
        r02 = 2.0 * (qx * qz + qw * qy)
        r10 = 2.0 * (qx * qy + qw * qz)
        r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
        r12 = 2.0 * (qy * qz - qw * qx)
        r20 = 2.0 * (qx * qz - qw * qy)
        r21 = 2.0 * (qy * qz + qw * qx)
        r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

        if has_current:
            current_body = np.array([
                r00 * cx + r10 * cy + r20 * cz,
                r01 * cx + r11 * cy + r21 * cz,
                r02 * cx + r12 * cy + r22 * cz,
            ])
            ur, vr_, wr_ = u - current_body[0], v - current_body[1], w_ - current_body[2]
            # For a uniform inertial current, c_body = R.T @ c_world and
            # c_body_dot = -omega x c_body. Since M_A multiplies nu_r_dot,
            # add M_A @ nu_c_dot to the right-hand side of the nu_dot solve.
            current_body_dot = -np.cross(np.array([p_, q_, r_]), current_body)
            nu_current_dot = np.concatenate([current_body_dot, np.zeros(3)])
        else:
            ur, vr_, wr_ = u, v, w_

        # g(eta) = restoring_wrench: kuvvet (B-W)*u, moment -W (r_g x u)
        gf0, gf1, gf2 = d_bw * r20, d_bw * r21, d_bw * r22
        gm0 = -weight * (rgy * r22 - rgz * r21)
        gm1 = -weight * (rgz * r20 - rgx * r22)
        gm2 = -weight * (rgx * r21 - rgy * r20)

        # C_RB nu = [m w x (v + w x r) ; w x (I_O w) + m r x (w x v)]
        wxr0 = q_ * rgz - r_ * rgy
        wxr1 = r_ * rgx - p_ * rgz
        wxr2 = p_ * rgy - q_ * rgx
        a0, a1, a2 = u + wxr0, v + wxr1, w_ + wxr2
        cr0 = mass * (q_ * a2 - r_ * a1)
        cr1 = mass * (r_ * a0 - p_ * a2)
        cr2 = mass * (p_ * a1 - q_ * a0)
        iw0 = i00 * p_ + i01 * q_ + i02 * r_
        iw1 = i10 * p_ + i11 * q_ + i12 * r_
        iw2 = i20 * p_ + i21 * q_ + i22 * r_
        wv0 = q_ * w_ - r_ * v
        wv1 = r_ * u - p_ * w_
        wv2 = p_ * v - q_ * u
        cr3 = q_ * iw2 - r_ * iw1 + mass * (rgy * wv2 - rgz * wv1)
        cr4 = r_ * iw0 - p_ * iw2 + mass * (rgz * wv0 - rgx * wv2)
        cr5 = p_ * iw1 - q_ * iw0 + mass * (rgx * wv1 - rgy * wv0)

        # C_A nu_r = [w_r x b ; v_r x b + w_r x d],  A nu_r = [b; d]
        an = A @ np.array([ur, vr_, wr_, p_, q_, r_])
        added_current_term = A @ nu_current_dot if has_current else zero_wrench
        b0, b1, b2 = float(an[0]), float(an[1]), float(an[2])
        ad0, ad1, ad2 = float(an[3]), float(an[4]), float(an[5])
        ca0 = q_ * b2 - r_ * b1
        ca1 = r_ * b0 - p_ * b2
        ca2 = p_ * b1 - q_ * b0
        ca3 = vr_ * b2 - wr_ * b1 + q_ * ad2 - r_ * ad1
        ca4 = wr_ * b0 - ur * b2 + r_ * ad0 - p_ * ad2
        ca5 = ur * b1 - vr_ * b0 + p_ * ad1 - q_ * ad0

        # surukleme + dis sargi (tau = kontrol + ortam)
        if drag_on:
            fd = drag_wrench([ur, vr_, wr_, p_, q_, r_], body, drag_params,
                             None, rho, fins)
            f0, f1, f2 = float(fd[0]), float(fd[1]), float(fd[2])
            f3, f4, f5 = float(fd[3]), float(fd[4]), float(fd[5])
        else:
            f0 = f1 = f2 = f3 = f4 = f5 = 0.0
        if t_func is not None:
            tv = t_func(t)
            f0 += float(tv[0])
            f1 += float(tv[1])
            f2 += float(tv[2])
            f3 += float(tv[3])
            f4 += float(tv[4])
            f5 += float(tv[5])

        # Aktif kontrolor: govde sargisina eklenir (tau ile toplanir).
        #   T   : x ekseninde itki            -> tau[0]
        #   Fz  : z ekseninde dusey kuvvet    -> tau[2] (yuzdurme telafisi)
        #   My  : y ekseninde yunuslama mom.  -> tau[4]
        servo_dot = np.zeros(n_fins, dtype=float)
        if ctrl is not None:
            z = float(y[2])
            theta = math.asin(max(-1.0, min(1.0, -r20)))
            w_world = r20 * u + r21 * v + r22 * w_
            if ctrl["type"] in ("pid_depth", "depth_heading"):
                target, target_rate = float(ctrl["target_depth"]), 0.0
            elif ctrl["type"] == "depth_profile":
                target, target_rate = _depth_target(ctrl, t)
            else:
                target, target_rate = z, 0.0
            e_z = z - target  # >0: hedeften derinde (yukari cikmali)

            if ctrl["type"] in ("heading_hold", "depth_heading"):
                yaw = math.atan2(r10, r00)
                e_psi = (ctrl["target_heading"] - yaw + math.pi) % (2.0 * math.pi) - math.pi
                # İki düşey kuyruk yüzeyi için düşük açılı kaldırma modeli:
                # delta = Kp*baş hatası - Kd*yaw hızı,
                # Mz = q_dyn * S_v * C_L_delta * delta * l_v.
                # Bu, yalnızca gerçek Fin nesnesi olmayan eski soyut
                # denetleyici kipinin yedek hesabıdır; gerçek finler varsa
                # fin_wrench aşağıda kullanılır ve bu sanal moment atılır.
                delta = ctrl["kp_heading"] * e_psi - ctrl["kd_heading"] * r_
                delta = max(-ctrl["fin_deflection_max"],
                            min(ctrl["fin_deflection_max"], delta))
                q_dyn = 0.5 * rho * (u * u + v * v + w_ * w_)
                m_z = (q_dyn * ctrl["vertical_fin_area"]
                       * ctrl["fin_lift_slope"] * delta
                       * ctrl["fin_lever_arm"])
                m_z = max(-ctrl["yaw_moment_max"], min(ctrl["yaw_moment_max"], m_z))
                # Birleşik derinlik-baş kontrolünde yunuslama açısı da
                # sıfıra geri getirilir; yalnızca yaw momenti vermek,
                # Munk kaynaklı pitch sapmasını serbest bırakır.
                m_y = (ctrl["k_theta"] * (0.0 - theta) - ctrl["k_q"] * q_
                       if ctrl["type"] == "depth_heading" else 0.0)
            else:
                m_z = 0.0
                theta_cmd = max(-ctrl["max_pitch"],
                                min(ctrl["max_pitch"], ctrl["kp_depth"] * e_z))
                m_y = (ctrl["k_theta"] * (theta_cmd - theta)
                       - ctrl["k_q"] * q_)

            # Convert heading/depth commands into real control-surface
            # deflections. No direct virtual yaw/pitch moment is added when
            # fins are available; at zero speed the vehicle has no fin authority.
            fin_commands = []
            for fin in fins:
                phi = float(fin.phi_deg) % 360.0
                side_sign = 1.0 if phi < 180.0 else -1.0
                if phi < 45.0 or phi > 315.0 or 135.0 < phi < 225.0:
                    # Vertical pair: opposite local normals need opposite
                    # deflection signs to create the same yaw force.
                    # Controller gains map heading error/rate directly to
                    # rudder angle in radians. An unexplained 0.20 multiplier
                    # hid actuator authority and made the gains nonportable.
                    delta = -side_sign * (
                        ctrl["kp_heading"] * e_psi - ctrl["kd_heading"] * r_
                        if ctrl["type"] in ("heading_hold", "depth_heading") else 0.0)
                else:
                    # Horizontal pair: equivalent sign convention for pitch.
                    if ctrl["type"] != "heading_hold":
                        # Depth error commands pitch; horizontal fins then
                        # generate the force and moment through fin_wrench.
                        # No idealized heave actuator is added when real fins
                        # are present in the model.
                        theta_cmd_local = max(-ctrl["max_pitch"], min(
                            ctrl["max_pitch"], ctrl["kp_depth"] * e_z))
                        delta_cmd = (ctrl["fin_pitch_kp"]
                                     * (theta_cmd_local - theta)
                                     - ctrl["fin_pitch_kd"] * q_)
                    else:
                        delta_cmd = 0.0
                    # For the NED body frame (x forward, y starboard, z down)
                    # and the current fin-normal/rotation convention, this
                    # sign makes positive pitch demand produce positive My
                    # (nose-up); the feedback error selects the restoring demand.
                    delta = -side_sign * delta_cmd
                delta = max(-ctrl["fin_deflection_max"],
                            min(ctrl["fin_deflection_max"], delta))
                fin_commands.append(delta)
            if servo_enabled:
                actual = np.asarray(y[13:13 + n_fins], dtype=float)
                fin_deltas = actual.tolist()
                for i, (command, current_delta) in enumerate(
                        zip(fin_commands, actual)):
                    error = float(command - current_delta)
                    if abs(error) <= servo_deadband_rad:
                        desired_rate = 0.0
                    elif ctrl["servo_tau_s"] > 0.0:
                        desired_rate = error / ctrl["servo_tau_s"]
                    else:
                        desired_rate = math.copysign(
                            servo_rate_rad_s if servo_rate_rad_s > 0.0
                            else abs(error), error)
                    if servo_rate_rad_s > 0.0:
                        desired_rate = max(-servo_rate_rad_s,
                                           min(servo_rate_rad_s, desired_rate))
                    if ((current_delta >= ctrl["fin_deflection_max"]
                         and desired_rate > 0.0)
                            or (current_delta <= -ctrl["fin_deflection_max"]
                                and desired_rate < 0.0)):
                        desired_rate = 0.0
                    servo_dot[i] = desired_rate
            else:
                fin_deltas = fin_commands
            if fin_deltas:
                base_fin = np.zeros(6)
                for fin in fins if drag_on else ():
                    # Replace the zero-deflection load at the same water-
                    # relative flow state used by drag_wrench and the
                    # deflected-fin evaluation below.
                    base_fin += fin_wrench([ur, vr_, wr_, p_, q_, r_], fin, rho)
                controlled = controlled_fin_wrench(
                    [ur, vr_, wr_, p_, q_, r_], fins, fin_deltas, rho)
                f0 += float(controlled[0] - base_fin[0])
                f1 += float(controlled[1] - base_fin[1])
                f2 += float(controlled[2] - base_fin[2])
                f3 += float(controlled[3] - base_fin[3])
                f4 += float(controlled[4] - base_fin[4])
                f5 += float(controlled[5] - base_fin[5])
                # The control surfaces already produced their force/moment via
                # the hydrodynamic model above. Do not add a second idealized
                # yaw/pitch actuator moment on top of those physical fins.
                m_y = 0.0
                m_z = 0.0

            # Controller speed targets are through-water speed. Use the same
            # body-frame relative surge velocity as the hydrodynamic loads;
            # using inertial u here would make current cases internally
            # inconsistent and would also pass the wrong inflow to the prop.
            thrust_cmd = max(0.0, min(
                ctrl["ku"] * (ctrl["target_speed"] - ur), ctrl["thrust_max"]))
            prop = ctrl.get("propulsion")
            prop_reaction_torque = 0.0
            if prop is not None:
                # ``thrust_cmd`` is newtons. Invert the provisional propeller
                # map to obtain its RPM fraction, respecting motor limits.
                op = operating_point_for_thrust(ur, thrust_cmd, rho, prop)
                thrust = op["thrust_n"]
                # A single propeller applies an equal and opposite shaft
                # reaction torque to the vehicle about its spin axis (+/-x).
                prop_reaction_torque = -float(prop.rotation_direction) * op["torque_nm"]
            else:
                # Backward-compatible abstract thrust mode for legacy tests.
                thrust = thrust_cmd

            # Without modeled fins, retain the abstract heave-actuator mode
            # for legacy controller demonstrations. With fins, depth is
            # controlled by pitch/fin forces; no unmodeled vertical thruster
            # force is applied.
            has_fin_actuators = bool(fin_deltas)
            f_z = (0.0 if ctrl["type"] == "heading_hold" or has_fin_actuators
                   else ctrl["heave_ff"] - ctrl["heave_kp"] * e_z
                   - ctrl["heave_kd"] * (w_world - target_rate))
            f_z = max(-ctrl["heave_max"], min(ctrl["heave_max"], f_z))

            # Yuzey korumasi: z ~ 0 ve yukari hareket -> kontrolu kapat.
            if z < ctrl["surface_depth"] and w_world < 0.0:
                thrust = 0.0
                prop_reaction_torque = 0.0
                f_z = 0.0
                m_y = 0.0

            f0 += thrust
            f3 += prop_reaction_torque
            if ctrl["type"] != "heading_hold" and not has_fin_actuators:
                f2 += f_z
            f4 += m_y
            f5 += m_z

        nu_dot = M_inv @ np.array([
            f0 - cr0 - ca0 - gf0 + added_current_term[0],
            f1 - cr1 - ca1 - gf1 + added_current_term[1],
            f2 - cr2 - ca2 - gf2 + added_current_term[2],
            f3 - cr3 - ca3 - gm0 + added_current_term[3],
            f4 - cr4 - ca4 - gm1 + added_current_term[4],
            f5 - cr5 - ca5 - gm2 + added_current_term[5],
        ])
        pd0 = r00 * u + r01 * v + r02 * w_
        pd1 = r10 * u + r11 * v + r12 * w_
        pd2 = r20 * u + r21 * v + r22 * w_
        hqw = 0.5 * (-(qx * p_ + qy * q_ + qz * r_))
        hqx = 0.5 * (qw * p_ + qy * r_ - qz * q_)
        hqy = 0.5 * (qw * q_ + qz * p_ - qx * r_)
        hqz = 0.5 * (qw * r_ + qx * q_ - qy * p_)
        base_dot = np.array([pd0, pd1, pd2, hqw, hqx, hqy, hqz,
                             float(nu_dot[0]), float(nu_dot[1]), float(nu_dot[2]),
                             float(nu_dot[3]), float(nu_dot[4]), float(nu_dot[5])])
        return np.concatenate([base_dot, servo_dot]) if servo_enabled else base_dot

    return rhs


def simulate(
    body: RevolutionBody,
    mp: MassProperties,
    *,
    p0=(0.0, 0.0, 0.0),
    euler0=(0.0, 0.0, 0.0),
    nu0=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    duration: float = 60.0,
    dt: float = 0.005,
    rho: float = RHO_SEAWATER,
    drag_params: DragParams | None = None,
    fins: Sequence[Fin] = (),
    current=(0.0, 0.0, 0.0),
    tau: Callable[[float], np.ndarray] | None = None,
    controller: dict | None = None,
) -> SimResult:
    """RK4 ile 6-DOF kosu.

    drag_params: surukleme modeli; None -> surukleme YOK (enerji testleri icin).
        (Not: drag_wrench'te None varsayilan DragParams'tir; burada None,
        surukleme olmadan calismayi ifade eder.)
    fins: opsiyonel kanatciklar (referans CB orijinli govde konumlari).
    current: dunya NED sabit akinti hizi [m/s]; etkisi nu_r = nu - [R^T v; 0].
    tau: t -> (6,) govde sargisi [N, N m] (kontrol + ortam; CB referansli).
    controller: opsiyonel kapali-cevrim kontrolor sozlugu (bkz.
        _prepare_controller). None -> mevcut acik dongu davranisi birebir ayni.
        Kontrol kuvvetleri tau'ya EKLENIR (tau=None ile birlikte kullanin).
    p0/euler0/nu0: baslangic durumu; CB dunya konumu, Euler (fi, teta, psi),
        govde hizlari. Tam batik govde varsayilir.
    """
    if not all(math.isfinite(v) for v in (duration, dt, rho)):
        raise ValueError("duration, dt and rho must be finite")
    if rho <= 0.0:
        raise ValueError("rho must be positive [kg/m^3]")
    for name, value, shape in (("p0", p0, (3,)), ("euler0", euler0, (3,)),
                               ("nu0", nu0, (6,))):
        array = np.asarray(value, dtype=float)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"{name} must be finite with shape {shape}")
    if duration <= 0.0 or dt <= 0.0:
        raise ValueError("duration ve dt pozitif olmali")
    if dt > 0.01:
        raise ValueError("dt <= 10 ms onerilir (RK4 yapisal kararlilik)")
    if duration < dt:
        raise ValueError("duration, dt'den kucuk olamaz")
    ratio = duration / dt
    rounded_steps = round(ratio)
    n_steps = (int(rounded_steps) if math.isclose(ratio, rounded_steps, rel_tol=0., abs_tol=1e-10)
               else int(math.ceil(ratio)))

    rhs = _make_deriv(body, mp, rho=rho, drag_params=drag_params, fins=fins,
                      current=current, tau=tau, controller=controller)
    r_g = r_g_from_mass_properties(mp)
    M = (rigid_body_mass_matrix(mp.mass_kg, r_g,
                                inertia_body_frame(mp.inertia_cg_kg_m2))
         + added_mass_matrix(body, rho, cg_x=None, fins=fins))
    weight = mp.mass_kg * G0
    buoyancy = rho * mp.volume_m3 * G0

    servo_enabled = bool(
        controller is not None and fins
        and (float(controller.get("servo_tau_s", 0.0)) > 0.0
             or float(controller.get("servo_rate_deg_s", 0.0)) > 0.0
             or float(controller.get("servo_deadband_deg", 0.0)) > 0.0)
    )
    n_fins = len(fins) if servo_enabled else 0
    y = np.empty(13 + n_fins)
    y[0:3] = np.asarray(p0, dtype=float)
    y[3:7] = quat_from_euler(*euler0)
    y[7:13] = np.asarray(nu0, dtype=float)
    if servo_enabled:
        y[13:] = 0.0

    t_out = np.empty(n_steps + 1)
    p_out = np.empty((n_steps + 1, 3))
    q_out = np.empty((n_steps + 1, 4))
    nu_out = np.empty((n_steps + 1, 6))
    servo_out = np.empty((n_steps + 1, n_fins)) if servo_enabled else None
    t_out[0] = 0.0
    p_out[0] = y[0:3]
    q_out[0] = y[3:7]
    nu_out[0] = y[7:13]
    if servo_out is not None:
        servo_out[0] = y[13:]

    sqrt = math.sqrt
    t = 0.0
    for i in range(n_steps):
        step = min(dt, duration - t)
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * step, y + 0.5 * step * k1)
        k3 = rhs(t + 0.5 * step, y + 0.5 * step * k2)
        k4 = rhs(t + step, y + step * k3)
        y = y + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        n2 = float(y[3] * y[3] + y[4] * y[4] + y[5] * y[5] + y[6] * y[6])
        if n2 != 1.0:
            y[3:7] *= 1.0 / sqrt(n2)
        t = min((i + 1) * dt, duration)
        t_out[i + 1] = t
        p_out[i + 1] = y[0:3]
        q_out[i + 1] = y[3:7]
        nu_out[i + 1] = y[7:13]
        if servo_out is not None:
            servo_out[i + 1] = y[13:]

    eta, energy = _energy_and_eta(t_out, p_out, q_out, nu_out, M, r_g,
                                  weight, buoyancy)
    return SimResult(t=t_out, eta=eta, quat=q_out, nu=nu_out, energy=energy,
                     servo_deflections_rad=servo_out)

"""API motoru: DesignSpec -> cekirdek cagrilari -> JSON'a uygun sozluk.

HTTP'den bagimsizdir; testler bu katmanla cekirdegi dogrudan karsilastirir
(kabul olcutu: "arayuz ve cekirdek ayni sonuclari veriyor"). Fizik burada
yeniden yazilmaz, yalnizca cekirdek fonksiyonlar cagrilir ve sonuclar
serilenir/indirgenir.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..core.dynamics import SimResult, simulate
from ..core.mass import mass_properties
from ..core.scenarios import get_scenario
from ..design import DesignSpec, assembly_mesh, stl_bytes

PROJECT_FORMAT = "openhydro-project"
PROJECT_VERSION = 1


def spec_from_dict(d: dict) -> DesignSpec:
    """API istek gobeginden DesignSpec kurar (pydantic model_dump ile uyumlu)."""
    return DesignSpec.from_dict(d)


def compute_properties(spec: DesignSpec) -> dict:
    """Hesaplanan ozellik paneli (design ozellikleriyle ayni)."""
    return spec.properties()


_surrogate_bundle: dict | None = None


def surrogate_bundle() -> dict:
    """Egitilmis vekil demeti (tembel yukleme; ilk cagri ~1-2 dk).

    Demet dosyasi yoksa kanonik veriden yerinde egitilip kaydedilir
    (ilk kurulumda bir kez).
    """
    global _surrogate_bundle
    if _surrogate_bundle is None:
        from ..surrogate.predict import (BUNDLE_PATH, load_bundle,
                                         save_bundle, train_final_models)
        if not BUNDLE_PATH.exists():
            save_bundle(train_final_models())
        _surrogate_bundle = load_bundle(BUNDLE_PATH)
    return _surrogate_bundle


def predict_surrogate(spec: DesignSpec, thrust_n: float) -> dict:
    """Spec + itki icin 8 hedef tahmini (simulasyonsuz, milisaniye)."""
    from ..surrogate.predict import predict_for_spec
    return predict_for_spec(surrogate_bundle(), spec.to_dict(),
                            float(thrust_n))


def assess_surrogate(spec: DesignSpec, thrust_n: float) -> dict:
    """Tahmin + OOD denetimi + %95 bant (dürüstlük zarfi)."""
    from ..surrogate.predict import assess_spec
    return assess_spec(surrogate_bundle(), spec.to_dict(), float(thrust_n))


def balance_design(spec: DesignSpec) -> dict:
    """Notr balast + tam boyuna trim (UI 'Dengele' dugmesi).

    Surrogate'in `add_ballast`i ile ayni fizik (derin balast + sinirsiz
    trim); suya atilabilir tasarim dondurur.
    """
    from ..surrogate.dataset import add_ballast

    balanced = DesignSpec.from_dict(add_ballast(spec.to_dict()))
    return {"spec": balanced.to_dict(),
            "properties": compute_properties(balanced)}


def run_dispersion(spec: DesignSpec, cfg: dict, *, n_runs: int = 60,
                   seed: int = 0) -> dict:
    """Monte-Carlo dagilim kosusu: imalat/olcum belirsizligi altinda sonuclar.

    Her kosuda cekilis (Gauss, seed'li): eleman kutleleri %5, konumlari
    5 mm, cd_x/cd_n %10, itis %5 (bagimsiz). Cekirdek `simulate` dogrudan
    cagrilir (indirgeme yok); kosu basina metrikler + ozet dondurur:
    mesafe ort/std, takla olasiligi, dz dagilimi. Surrogate kadar hizli
    degil (~0.5 s/kosu) ama tam 6-DOF fiziklidir.
    """
    import copy

    if n_runs < 10 or n_runs > 200:
        raise ValueError("n_runs [10, 200] araliginda olmali")
    rng = np.random.default_rng(seed)
    duration = float(cfg.get("duration", 10.0))
    dt = float(cfg.get("dt", 0.005))
    thrust = float(cfg.get("thrust_n", 0.0))
    drag_on = bool(cfg.get("drag_on", True))
    p0 = tuple(cfg.get("p0", (0.0, 0.0, 0.0)))
    euler0 = tuple(cfg.get("euler0", (0.0, 0.0, 0.0)))
    nu0 = tuple(cfg.get("nu0", (0.0,) * 6))
    current = tuple(cfg.get("current", (0.0, 0.0, 0.0)))

    runs: list[dict] = []
    for _ in range(n_runs):
        d = copy.deepcopy(spec.to_dict())
        for c in d["components"]:
            c["mass_kg"] = float(
                max(c["mass_kg"] * (1.0 + rng.normal(0, 0.05)), 1e-6))
            c["x_m"] = float(c["x_m"] + rng.normal(0, 0.005))
            c["z_m"] = float(c["z_m"] + rng.normal(0, 0.005))
        d["cd_x"] = float(max(d["cd_x"] * (1.0 + rng.normal(0, 0.10)), 0.01))
        d["cd_n"] = float(max(d["cd_n"] * (1.0 + rng.normal(0, 0.10)), 0.05))
        s = DesignSpec.from_dict(d)
        body = s.body()
        mp = mass_properties(
            body, shell_density_kg_m3=s.shell_density_kg_m3,
            wall_thickness_m=s.wall_thickness_m,
            shell_mass_kg=s.shell_mass_kg, components=s.component_list(),
            fins=s.fin_list())
        tj = thrust * (1.0 + rng.normal(0, 0.05))
        tau = None
        if tj != 0.0:
            vec = np.array([tj, 0.0, 0.0, 0.0, 0.0, 0.0])
            tau = lambda t: vec  # noqa: E731
        res = simulate(body, mp, p0=p0, euler0=euler0, nu0=nu0,
                       duration=duration, dt=dt, rho=s.rho,
                       drag_params=s.drag_params() if drag_on else None,
                       fins=s.fin_list(), current=current, tau=tau)
        pitch = np.degrees(res.eta[:, 4])
        runs.append({
            "distance_m": float(np.hypot(res.eta[-1, 0], res.eta[-1, 1])),
            "dz_final_m": float(res.eta[-1, 2] - res.eta[0, 2]),
            "theta_max_deg": float(np.abs(pitch).max()),
            "tumble": bool(np.abs(pitch).max() > 80.0),
            "surfaced": bool(np.any(res.eta[:, 2] < 0.0)),
        })
    dist = np.array([r["distance_m"] for r in runs])
    th = np.array([r["theta_max_deg"] for r in runs])
    dz = np.array([r["dz_final_m"] for r in runs])
    return {
        "runs": runs,
        "summary": {
            "n_runs": n_runs,
            "distance_mean_m": float(dist.mean()),
            "distance_std_m": float(dist.std()),
            "theta_max_mean_deg": float(th.mean()),
            "theta_max_p95_deg": float(np.percentile(th, 95)),
            "dz_mean_m": float(dz.mean()),
            "dz_std_m": float(dz.std()),
            "tumble_prob": float(np.mean([r["tumble"] for r in runs])),
            "surface_prob": float(np.mean([r["surfaced"] for r in runs])),
        },
        "meta": {"seed": seed, "duration": duration, "dt": dt,
                 "thrust_n": thrust, "drag_on": drag_on},
    }


def design_profile(spec: DesignSpec, n_points: int = 121) -> dict:
    """Govde profil kesiti (UI canli 3B onizleme icin): x, r dizileri."""
    if n_points < 11 or n_points > 2001:
        raise ValueError("n_points [11, 2001] araliginda olmali")
    body = spec.body()
    x = np.linspace(0.0, spec.L, n_points)
    r = body.radius(x)
    return {
        "x": [float(v) for v in x],
        "r": [float(v) for v in r],
        "L": float(spec.L),
        "D_max": float(spec.D_max),
    }


def run_simulation(spec: DesignSpec, cfg: dict, *, as_lists: bool = True) -> dict:
    """6-DOF simulasyonu calistirir, seriyi indirger ve meta ekler.

    cfg: SimulateIn alanlari (duration, dt, p0, euler0, nu0, current,
    thrust_n, drag_on, max_points) + opsiyonel scenario anahtari. Cikti:
    {t, eta, quat, nu, energy, meta}.
    scenario verilirse scenarios.py'deki overrides cfg'ye uygulanir ve
    kontrolor tanimi cekirdege gecirilir (slider degerleri senaryoya yenilir).
    as_lists=False: JSON yerine numpy dizileri dondurur (ic karsilastirma
    yollari icin; Python float nesnesi olusturmadan dizilere indirgenir).
    """
    scenario = get_scenario(cfg.get("scenario"))
    if scenario is not None:
        cfg = {**cfg, **scenario["overrides"]}
        if cfg.get("scenario_duration_s") is not None:
            cfg["duration"] = cfg["scenario_duration_s"]
        controller = scenario.get("controller")
    else:
        # Araştırma veri üreticisi ve API dışı testler için açık controller
        # sözleşmesi. Eski isteklerde bu alan yoktur ve davranış değişmez.
        controller = cfg.get("controller")

    if controller is not None:
        controller = dict(controller)
        if spec.propeller_enabled and str(spec.motor_tipi).lower() == "pervane":
            controller["propulsion"] = {
                "diameter_m": spec.propeller_diameter_m,
                "hub_diameter_m": spec.propeller_hub_diameter_m,
                "pitch_m": spec.propeller_pitch_m,
                "blades": spec.propeller_blades,
                "max_rpm": spec.motor_max_rpm,
                "motor_power_w": spec.motor_guc_w,
                "motor_efficiency": spec.motor_verim,
                "motor_max_torque_nm": spec.motor_max_torque_nm,
                "max_thrust_n": spec.itki_max_n,
                "rotation_direction": spec.propeller_rotation_direction,
            }

    duration = float(cfg.get("duration", 10.0))
    dt = float(cfg.get("dt", 0.005))
    thrust = float(cfg.get("thrust_n", 0.0))
    drag_on = bool(cfg.get("drag_on", True))
    max_points = int(cfg.get("max_points", 600))
    p0 = tuple(cfg.get("p0", (0.0, 0.0, 0.0)))
    euler0 = tuple(cfg.get("euler0", (0.0, 0.0, 0.0)))
    nu0 = tuple(cfg.get("nu0", (0.0,) * 6))
    current = tuple(cfg.get("current", (0.0, 0.0, 0.0)))

    body = spec.body()
    mp = mass_properties(
        body,
        shell_density_kg_m3=spec.shell_density_kg_m3,
        wall_thickness_m=spec.wall_thickness_m,
        shell_mass_kg=spec.shell_mass_kg,
        components=spec.component_list(),
        fins=spec.fin_list(),
    )
    profile = cfg.get("thrust_profile")
    tau = None
    profile_used = False
    if profile:
        pts = [(float(p[0]), float(p[1])) for p in profile]
        if any(b[0] < 0.0 for b in pts):
            raise ValueError("thrust_profile zamanlari negatif olamaz")
        if any(b[0] < a[0] for a, b in zip(pts, pts[1:])):
            raise ValueError("thrust_profile zamana gore sirali olmali")
        tp = np.array([p[0] for p in pts])
        tv = np.array([p[1] for p in pts])

        def _tau(t: float, _tp=tp, _tv=tv) -> np.ndarray:
            return np.array([float(np.interp(t, _tp, _tv)),
                             0.0, 0.0, 0.0, 0.0, 0.0])

        tau = _tau
        profile_used = True
    elif thrust != 0.0:
        vec = np.array([thrust, 0.0, 0.0, 0.0, 0.0, 0.0])
        tau = lambda t: vec  # noqa: E731 - sabit govde sargisi

    # Kontrolor aktifse itkiyi kontrolor uretir; kullanicinin sabit
    # itkisi/egrisi ile toplanmaz (cift itki olmasin).
    if controller is not None:
        tau = None

    t0 = time.perf_counter()
    res = simulate(
        body, mp,
        p0=p0, euler0=euler0, nu0=nu0,
        duration=duration, dt=dt, rho=spec.rho,
        drag_params=spec.drag_params() if drag_on else None,
        fins=spec.fin_list(),
        current=current,
        tau=tau,
        controller=controller,
    )
    wall_s = time.perf_counter() - t0

    # Olay tespiti (tam cozunurlukte): yuzeye cikma (z < 0), takla
    # (|yunuslama| > 80 deg). stop_on_event=True ise seri ilk olayda
    # kesilir (en az 2 nokta birakilir); yoksa seri tam, olaylar raporlanir.
    t_arr, eta_arr = res.t, res.eta
    events: list[dict] = []
    iz = np.nonzero(eta_arr[:, 2] < 0.0)[0]
    if len(iz):
        events.append({"t": float(t_arr[int(iz[0])]), "name": "surface"})
    it = np.nonzero(np.abs(np.degrees(eta_arr[:, 4])) > 80.0)[0]
    if len(it):
        events.append({"t": float(t_arr[int(it[0])]), "name": "tumble"})
    events.sort(key=lambda e: e["t"])
    stop_reason = None
    if events and bool(cfg.get("stop_on_event", False)):
        cut = int(min(iz[0] if len(iz) else len(t_arr),
                      it[0] if len(it) else len(t_arr)))
        cut = max(int(cut) + 1, 2)
        t_arr = t_arr[:cut]
        eta_arr = eta_arr[:cut]
        res = SimResult(t=t_arr, eta=eta_arr, quat=res.quat[:cut],
                        nu=res.nu[:cut], energy=res.energy[:cut],
                        servo_deflections_rad=(
                            res.servo_deflections_rad[:cut]
                            if res.servo_deflections_rad is not None else None))
        stop_reason = events[0]["name"]

    n = len(res.t)
    stride = max(1, math.ceil(n / max_points)) if max_points > 0 else 1
    idx = np.arange(0, n, stride)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)

    meta = {
        "n_steps": int(n - 1),
        "n_points": int(len(idx)),
        "stride": int(stride),
        "dt": dt,
        "duration": duration,
        "wall_time_s": float(wall_s),
        "drag_on": drag_on,
        "thrust_n": thrust,
        "thrust_profile_used": profile_used,
        "events": events,
        "stop_reason": stop_reason,
        "scenario_key": scenario["key"] if scenario is not None else None,
        "scenario_label": scenario["label"] if scenario is not None else None,
        "controller_active": bool(controller),
        "wall_time_limit_ok": bool(wall_s < duration),
    }
    if not as_lists:
        return {
            "t": res.t[idx],
            "eta": res.eta[idx],
            "quat": res.quat[idx],
            "nu": res.nu[idx],
            "energy": res.energy[idx],
            "servo_deflections_rad": (res.servo_deflections_rad[idx]
                                       if res.servo_deflections_rad is not None
                                       else None),
            "meta": meta,
        }

    def rows(a: np.ndarray) -> list[list[float]]:
        return [[float(v) for v in row] for row in a[idx]]

    return {
        "t": [float(v) for v in res.t[idx]],
        "eta": rows(res.eta),
        "quat": rows(res.quat),
        "nu": rows(res.nu),
        "energy": [float(v) for v in res.energy[idx]],
        "servo_deflections_rad": (
            rows(res.servo_deflections_rad)
            if res.servo_deflections_rad is not None else None),
        "meta": meta,
    }


def build_stl(spec: DesignSpec, n_axial: int = 120, n_circum: int = 48,
              fin_thickness_m: float | None = None) -> bytes:
    """Montaj ikili STL baytlari: govde + fin + saft + pervane (3B baski / CFD).

    Kanatciklar ve pervane ön modeli ayrı kapalı bileşenler olarak eklenir;
    dosya çok-katılıdır, Fluent/OpenFOAM akış hacminde boolean-union veya
    ayrı patch bölgeleriyle temizlenir.
    """
    verts, tris = assembly_mesh(spec, n_axial=n_axial, n_circum=n_circum,
                                fin_thickness_m=fin_thickness_m)
    return stl_bytes(verts, tris, header="OpenHydro")


def import_stl(data: bytes, n_stations: int = 61) -> dict:
    """Harici STL -> istatistik + esdeger donel govde (arayuz govde akisi).

    Hesap cekirdekten gelir (design.stl_import); burada yalnizca kalin
    bayt siniri dogrulanir. ValueError istemciye 422 olarak doner.
    """
    from ..design.stl_import import MAX_STL_BYTES, import_stl as _import
    if len(data) > MAX_STL_BYTES:
        raise ValueError(
            f"STL cok buyuk ({len(data)/1e6:.1f} MB > 64 MB)")
    return _import(data, n_stations=n_stations)


def project_document(spec: DesignSpec) -> dict:
    """Proje JSON belgesi: spec + hesaplanan ozellikler (geri donusumlu)."""
    return {
        "format": PROJECT_FORMAT,
        "version": PROJECT_VERSION,
        "spec": spec.to_dict(),
        "properties": spec.properties(),
    }


def properties_from_document(doc: dict) -> dict:
    """Proje belgesinden ozellikleri yeniden hesaplar (tur donusumu testi)."""
    if doc.get("format") != PROJECT_FORMAT:
        raise ValueError("Bilinmeyen belge bicimi: " + str(doc.get("format")))
    return spec_from_dict(doc["spec"]).properties()

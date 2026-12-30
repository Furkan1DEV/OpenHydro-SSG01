"""Juri sunumu icin hazir gorev senaryolari (simCfg overrides + kontrolor).

Her senaryo sozlugu:
    key          : kararli anahtar (UI'daki TS listesiyle BIREBIR ayni)
    label        : Turkce baslik
    description  : juriye uygun tek cumlelik aciklama
    overrides    : SimCfg alanlari (duration, p0, euler0, thrust_n, current ...)
    controller   : dynamics.simulate'e verilen kontrolor tanimi | None

`overrides` degerleri SI birimindedir; acilar radyandir (SimCfg sozlesmesi).
Senaryo secildiginde bu degerler kullanicinin slider degerlerinin uzerine
yazilir (engine.run_simulation). Boylece juri tek tikla tekrarlanabilir bir
kosu gorur.

Koordinat hatirlatmasi (NED): z asagi pozitif, theta>0 burun yukari.
"""
from __future__ import annotations

from typing import Any

_EMPTY_NU6 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

# Ortak kosu ayarlari (senaryolar arasi tekrar etmemek icin)
_DT = 0.005
_MAX_POINTS = 600

SCENARIOS: list[dict[str, Any]] = [
    {
        "key": "controlled_turn",
        "label": "Kontrollü dönüş",
        "description": (
            "Araç 0,60 m/s hedef hızda 30° baş açısına yönelir; yaw denetleyicisi "
            "dikey fin sapmasını sınırlandırarak dönüşü gerçekleştirir."
        ),
        "overrides": {
            "duration": 18.0,
            "dt": _DT,
            "p0": (0.0, 0.0, 1.0),
            "euler0": (0.0, 0.0, 0.0),
            "nu0": _EMPTY_NU6,
            "current": (0.0, 0.0, 0.0),
            "thrust_n": 0.0,
            "thrust_profile": None,
            "stop_on_event": False,
            "drag_on": True,
            "max_points": _MAX_POINTS,
        },
        "controller": {
            "type": "depth_heading",
            "target_heading_rad": 0.5235987756,
            "target_depth_m": 1.0,
            "target_speed_ms": 0.60,
            "thrust_max_n": 6.0,
            "kp_depth": 0.5,
            "max_pitch_deg": 25.0,
            "fin_pitch_kp": 2.0,
            "fin_pitch_kd": 0.8,
            # Low-fidelity numerical tune for the reference fin geometry;
            # not a measured or generally validated controller gain.
            # Numerical gains for this reference-geometry scenario only;
            # no physical vehicle tuning/validation is implied.
            "kp_heading": 2.0,
            "kd_heading": 10.0,
            "yaw_moment_max_nm": 0.8,
            # Keep the repeatable UI scenario on the same actuator limit as
            # the v4 pilot generator and API default.
            "fin_deflection_max_deg": 20.0,
            # These three values are retained for the legacy abstract-yaw
            # fallback. With the real Fin objects supplied by this scenario,
            # dynamics.py applies fin_wrench and discards the virtual moment;
            # fin geometry and Fin.lift_slope() govern the active fin loads.
            "vertical_fin_area_m2": 0.01725,
            "fin_lift_slope_per_rad": 4.0,
            "fin_lever_arm_m": 0.30,
        },
    },
    {
        "key": "depth_hold",
        "label": "Sabit derinlik görevi",
        "description": (
            "Araç 1 m derinlikte PID derinlik korumasıyla düz bir çizgide "
            "1.0 m/s hedef suya-göre hızıyla ilerler."
        ),
        "overrides": {
            "duration": 30.0,
            "dt": _DT,
            "p0": (0.0, 0.0, 1.0),
            "euler0": (0.0, 0.0, 0.0),
            "nu0": _EMPTY_NU6,
            "current": (0.0, 0.0, 0.0),
            "thrust_n": 0.0,
            "thrust_profile": None,
            "stop_on_event": False,
            "drag_on": True,
            "max_points": _MAX_POINTS,
        },
        "controller": {
            "type": "pid_depth",
            "target_depth_m": 1.0,
            "target_speed_ms": 1.0,
            "thrust_max_n": 6.0,
        },
    },
    {
        "key": "depth_profile",
        "label": "Dalış-yükseliş profili",
        "description": (
            "Hedef derinlik 8 saniyede 3 m'ye iner, sonra 1 m'ye döner; "
            "araç yumuşak bir dalış-yükseliş izi çizer."
        ),
        "overrides": {
            "duration": 30.0,
            "dt": _DT,
            "p0": (0.0, 0.0, 1.0),
            "euler0": (0.0, 0.0, 0.0),
            "nu0": _EMPTY_NU6,
            "current": (0.0, 0.0, 0.0),
            "thrust_n": 0.0,
            "thrust_profile": None,
            "stop_on_event": False,
            "drag_on": True,
            "max_points": _MAX_POINTS,
        },
        "controller": {
            "type": "depth_profile",
            "schedule": [[0.0, 1.0], [8.0, 3.0], [16.0, 1.0]],
            "target_speed_ms": 1.0,
            "thrust_max_n": 6.0,
        },
    },
    {
        "key": "surface_ascent",
        "label": "Yüzeye çıkış",
        "description": (
            "İtki yok: pozitif denge payı (B > W) aracı 0,3 m derinlikten "
            "yüzeye taşır; olay dedektörü çıkış anını işaretler."
        ),
        "overrides": {
            "duration": 30.0,
            "dt": _DT,
            "p0": (0.0, 0.0, 0.3),
            "euler0": (0.0, 0.0, 0.0),
            "nu0": _EMPTY_NU6,
            "current": (0.0, 0.0, 0.0),
            "thrust_n": 0.0,
            "thrust_profile": None,
            "stop_on_event": True,
            "drag_on": True,
            "max_points": _MAX_POINTS,
        },
        "controller": None,
    },
    {
        "key": "against_current",
        "label": "Akıntıya karşı",
        "description": (
            "0.3 m/s'lik ters akıntıda 1.2 m/s suya-göre hız hedefini korur; "
            "bu durumda yer hızının yaklaşık 0.9 m/s olması beklenir."
        ),
        "overrides": {
            "duration": 30.0,
            "dt": _DT,
            "p0": (0.0, 0.0, 1.0),
            "euler0": (0.0, 0.0, 0.0),
            "nu0": _EMPTY_NU6,
            # NED: arac +x'e giderken su -x yonunde akar (burun-karsi akinti).
            "current": (-0.3, 0.0, 0.0),
            "thrust_n": 0.0,
            "thrust_profile": None,
            "stop_on_event": False,
            "drag_on": True,
            "max_points": _MAX_POINTS,
        },
        "controller": {
            "type": "pid_depth",
            "target_depth_m": 1.0,
            "target_speed_ms": 1.2,
            "thrust_max_n": 6.0,
        },
    },
    {
        "key": "stability_test",
        "label": "Kararlılık testi",
        "description": (
            "15° yunuslama sapmasıyla bırakılarak model yanıtı incelenir. GM > 0 "
            "yalnızca hidrostatik doğrultma eğilimini gösterir; hız bağımlı "
            "hidrodinamik momentler ve sönüm dinamik kararlılığı ayrıca belirler. "
            "Bu senaryo simülasyon tanısıdır, fiziksel doğrulama değildir."
        ),
        "overrides": {
            "duration": 12.0,
            "dt": _DT,
            "p0": (0.0, 0.0, 1.0),
            # 15 deg = 0.261799... rad (theta, NED'de burun yukari)
            "euler0": (0.0, 0.2617993877991494, 0.0),
            "nu0": _EMPTY_NU6,
            "current": (0.0, 0.0, 0.0),
            "thrust_n": 0.0,
            "thrust_profile": None,
            "stop_on_event": False,
            "drag_on": True,
            "max_points": _MAX_POINTS,
        },
        "controller": None,
    },
]

_BY_KEY = {s["key"]: s for s in SCENARIOS}


def list_scenarios() -> list[dict[str, Any]]:
    """Senaryo listesinin sig (kopyalanabilir) hali."""
    return [dict(s) for s in SCENARIOS]


def get_scenario(key: str | None) -> dict[str, Any] | None:
    """Anahtardan senaryo; bilinmeyen anahtar ValueError (API 422)."""
    if key is None or key == "":
        return None
    try:
        return _BY_KEY[str(key)]
    except KeyError:
        valid = ", ".join(sorted(_BY_KEY))
        raise ValueError(
            f"bilinmeyen senaryo: {key} (gecerli: {valid})") from None

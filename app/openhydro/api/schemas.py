"""API istek/yanit semalari (pydantic v2).

Slider sinirlari burada tanimlanir; cekirdek dogrulamasi (BodyParams,
Fin, DragParams ...) hala gecerlidir ve ihlalinde API 422 dondurur.
Tum birimler SI; acilar radyan (UI dereceye cevirir).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .validation import FiniteModel

from openhydro.core.materials import MATERIAL_NAMES

_SSG01 = json.loads((Path(__file__).resolve().parents[1] / "design" /
                     "ssg01_reference.json").read_text(encoding="utf-8"))

# Broad numerical service envelope, not the SSG-01 calibrated mission range.
Position = Annotated[float, Field(ge=-1_000_000, le=1_000_000)]
Angle = Annotated[float, Field(ge=-2 * math.pi, le=2 * math.pi)]
Velocity = Annotated[float, Field(ge=-100, le=100)]
Current = Annotated[float, Field(ge=-20, le=20)]


class ComponentIn(FiniteModel):
    name: str = "eleman"
    mass_kg: float = Field(ge=0.0, le=100.0)
    x_m: float = Field(ge=-5.0, le=5.0)
    y_m: float = Field(default=0.0, ge=-2.0, le=2.0)
    z_m: float = Field(default=0.0, ge=-2.0, le=2.0)
    material: str = Field(default="generic")
    mass_override_kg: float | None = Field(default=None, ge=0.0, le=100.0)
    cg_override_m: tuple[float, float, float] | None = None

    @field_validator("material")
    @classmethod
    def _known_material(cls, v: str) -> str:
        if v not in MATERIAL_NAMES:
            raise ValueError(f"bilinmeyen malzeme: {v}")
        return v


class FinIn(FiniteModel):
    chord_m: float = Field(gt=0.0, le=1.0)
    span_m: float = Field(gt=0.0, le=1.0)
    x_m: float = Field(ge=-5.0, le=5.0)
    phi_deg: float = Field(default=0.0, ge=-360.0, le=360.0)
    h_m: float = Field(default=0.0, ge=0.0, le=1.0)
    cd: float = Field(default=1.1, gt=0.0, le=5.0)
    cl_alpha: float | None = Field(default=None, gt=0.0)
    cd_axial: float = Field(default=0.02, gt=0.0, le=1.0)
    thickness_m: float = Field(default=0.002, gt=0.0, le=0.05)
    material: str = Field(default="generic")
    taper: float = Field(default=1.0, ge=0.0, le=1.0)
    sweep_deg: float = Field(default=0.0, ge=-75.0, le=75.0)

    @field_validator("material")
    @classmethod
    def _known_material(cls, v: str) -> str:
        if v not in MATERIAL_NAMES:
            raise ValueError(f"bilinmeyen malzeme: {v}")
        return v


class DesignIn(FiniteModel):
    """Tasarim ekranindaki tum girdiler (slider + eleman listeleri)."""
    L: float = Field(default=_SSG01["L"], ge=0.15, le=3.0)
    D_max: float = Field(default=_SSG01["D_max"], ge=0.03, le=0.50)
    nose_ratio: float = Field(default=_SSG01["nose_ratio"], ge=0.0, le=1.0)
    tail_ratio: float = Field(default=_SSG01["tail_ratio"], ge=0.0, le=1.0)
    nose_shape: float = Field(default=_SSG01["nose_shape"], ge=1.0, le=6.0)
    tail_shape: float = Field(default=_SSG01["tail_shape"], ge=1.0, le=6.0)
    base_radius: float = Field(default=_SSG01["base_radius"], ge=0.0, le=0.25)
    shell_density_kg_m3: float = Field(default=_SSG01["shell_density_kg_m3"], ge=400.0, le=3000.0)
    wall_thickness_m: float = Field(default=_SSG01["wall_thickness_m"], ge=0.0005, le=0.03)
    shell_mass_kg: float | None = Field(default=None, gt=0.0, le=100.0)
    roughness_m: float = Field(default=50e-6, ge=0.0, le=0.005)
    cd_x: float = Field(default=_SSG01["cd_x"], gt=0.0, le=5.0)
    cd_n: float = Field(default=_SSG01["cd_n"], gt=0.0, le=5.0)
    rho: float = Field(default=_SSG01["rho"], ge=900.0, le=1100.0)
    # itki sistemi (propulziyon) — UI paneli; fizik cekirdegini degistirmez.
    motor_tipi: str = Field(default=_SSG01["motor_tipi"])
    itki_max_n: float = Field(default=_SSG01["itki_max_n"], ge=0.0, le=500.0)
    motor_guc_w: float = Field(default=_SSG01["motor_guc_w"], ge=0.0, le=5000.0)
    motor_verim: float = Field(default=_SSG01["motor_verim"], gt=0.0, le=1.0)
    batarya_wh: float = Field(default=_SSG01["batarya_wh"], ge=0.0, le=5000.0)
    propeller_diameter_m: float = Field(default=_SSG01["propeller_diameter_m"], gt=0.01, le=0.5)
    propeller_hub_diameter_m: float = Field(default=_SSG01["propeller_hub_diameter_m"], gt=0.005, le=0.2)
    propeller_blades: int = Field(default=_SSG01["propeller_blades"], ge=2, le=8)
    propeller_pitch_m: float = Field(default=_SSG01["propeller_pitch_m"], gt=0.005, le=0.5)
    motor_max_rpm: float = Field(default=_SSG01["motor_max_rpm"], gt=100.0, le=30000.0)
    motor_max_torque_nm: float = Field(default=_SSG01["motor_max_torque_nm"], gt=0.001, le=20.0)
    propeller_enabled: bool = _SSG01["propeller_enabled"]
    propeller_rotation_direction: Literal[-1, 1] = 1
    propeller_enclosure: str = Field(default=_SSG01["propeller_enclosure"], pattern="^(open|guard|duct)$")
    propeller_guard_radial_clearance_m: float = Field(default=_SSG01["propeller_guard_radial_clearance_m"], gt=0.001, le=0.05)
    propeller_guard_rod_radius_m: float = Field(default=_SSG01["propeller_guard_rod_radius_m"], gt=0.0005, le=0.02)
    propeller_guard_rod_count: int = Field(default=_SSG01["propeller_guard_rod_count"], ge=4, le=16)
    propeller_guard_axial_length_m: float = Field(default=_SSG01["propeller_guard_axial_length_m"], gt=0.01, le=0.3)
    propeller_duct_length_m: float = Field(default=_SSG01["propeller_duct_length_m"], gt=0.005, le=0.2)
    propeller_duct_exit_ratio: float = Field(default=_SSG01["propeller_duct_exit_ratio"], ge=1.0, le=1.5)
    components: list[ComponentIn] = Field(default_factory=lambda: [ComponentIn(**x) for x in _SSG01["components"]], max_length=50)
    fins: list[FinIn] = Field(default_factory=lambda: [FinIn(**x) for x in _SSG01["fins"]], max_length=8)

    @field_validator("propeller_rotation_direction", mode="before")
    @classmethod
    def _strict_rotation_direction(cls, value):
        if type(value) is not int or value not in (-1, 1):
            raise ValueError("propeller_rotation_direction must be integer +1 or -1")
        return value

    @model_validator(mode="after")
    def _default_glider_propeller_flag(self):
        if ("propeller_enabled" not in self.model_fields_set
                and str(self.motor_tipi).lower() == "suzulme"):
            self.propeller_enabled = False
        return self


class GeometryOut(BaseModel):
    volume_m3: float
    wetted_area_m2: float
    lateral_area_m2: float
    base_area_m2: float
    max_diameter_m: float
    ld_ratio: float
    cb_x_m: float


class MassBudgetRow(BaseModel):
    name: str
    mass_kg: float
    material: str
    x_m: float
    overridden: bool


class MassOut(BaseModel):
    mass_kg: float
    shell_mass_kg: float
    fin_mass_kg: float = 0.0
    fins_excluded_unknown_density: int = 0
    neutral_mass_kg: float
    cg_m: list[float]
    cb_m: list[float]
    inertia_diag_kg_m2: list[float]
    budget: list[MassBudgetRow] = Field(default_factory=list)
    model_scope: dict


class HydrostaticOut(BaseModel):
    weight_n: float
    buoyancy_n: float
    net_force_n: float
    equilibrium_margin: float
    gm_submerged_m: float
    gm_stable: bool
    draft_m: float | None


class HydrodynamicsOut(BaseModel):
    added_mass_diag_kg: list[float]
    munk_kg: float


class SurfaceOut(BaseModel):
    roughness_m: float


class StabilityOut(BaseModel):
    u0_mps: float
    xcp_pitch_m: float | None
    xcp_yaw_m: float | None
    caliber_pitch: float | None
    caliber_yaw: float | None
    stable_pitch: bool | None
    stable_yaw: bool | None


class PropellerPointOut(BaseModel):
    thrust_n: float
    rpm: float
    advance_ratio: float
    power_w: float
    ct: float
    cq: float
    torque_nm: float | None = None
    useful_power_w: float | None = None
    shaft_power_w: float | None = None


class PropulsionOut(BaseModel):
    type: str
    diameter_m: float
    hub_diameter_m: float
    pitch_m: float
    blades: int
    max_rpm: float
    motor_power_w: float
    motor_efficiency: float
    rotation_direction: Literal[-1, 1] = 1
    operating_speed_mps: float
    full_throttle: PropellerPointOut


class PropertiesOut(BaseModel):
    geometry: GeometryOut
    mass: MassOut
    hydrostatic: HydrostaticOut
    hydrodynamics: HydrodynamicsOut
    surface: SurfaceOut = Field(default_factory=lambda: SurfaceOut(roughness_m=50e-6))
    stability: StabilityOut | None = None
    propulsion: PropulsionOut | None = None


class SimulateIn(FiniteModel):
    """Simulasyon istegi: spec + baslangic kosullari + sure kontrolleri."""
    spec: DesignIn = Field(default_factory=DesignIn)
    duration: float = Field(default=10.0, gt=0.0, le=600.0)
    dt: float = Field(default=0.005, gt=0.0, le=0.01)
    p0: tuple[Position, Position, Position] = (0.0, 0.0, 0.0)
    euler0: tuple[Angle, Angle, Angle] = (0.0, 0.0, 0.0)
    nu0: tuple[Velocity, Velocity, Velocity, Velocity, Velocity, Velocity] = (0.0,) * 6
    current: tuple[Current, Current, Current] = (0.0, 0.0, 0.0)
    thrust_n: float = Field(default=0.0, ge=-100.0, le=100.0)
    thrust_profile: list[tuple[float, float]] | None = Field(
        default=None, max_length=200,
        description="Itki egrisi [(t_s, T_N)]; verilirse thrust_n yok sayilir")
    stop_on_event: bool = False
    drag_on: bool = True
    max_points: int = Field(default=600, ge=10, le=5000)
    scenario: str | None = Field(
        default=None,
        description="Gorev senaryosu anahtari (openhydro/core/scenarios.py); "
                    "verilirse senaryo degerleri ve kontroloru uygulanir")
    scenario_duration_s: float | None = Field(default=None, gt=0.0, le=600.0)

    @model_validator(mode="after")
    def _work_budget(self):
        # Bound integration work, not just the downsampled response. Scenario
        # overrides must be accounted for before estimating the actual work.
        from openhydro.core.scenarios import get_scenario

        scenario = get_scenario(self.scenario)
        if self.scenario_duration_s is not None and scenario is None:
            raise ValueError("scenario_duration_s icin bir gorev senaryosu secilmeli")
        overrides = scenario["overrides"] if scenario else {}
        duration = self.scenario_duration_s or overrides.get("duration", self.duration)
        dt = overrides.get("dt", self.dt)
        if dt < duration / 120_000:
            raise ValueError("istek en fazla 120000 integrasyon adimi icerebilir")
        steps = math.ceil(duration / dt)
        multiplier, limit = 1, 120_000
        if isinstance(self, DispersionIn):
            if self.scenario or self.thrust_profile is not None or self.stop_on_event:
                raise ValueError("dagilim senaryo/thrust_profile/stop_on_event desteklemiyor")
            multiplier, limit = self.n_runs, 240_000
        elif isinstance(self, UpdateIn):
            # Finite-difference Jacobians can evaluate once per parameter in
            # addition to the nominal residual evaluation.
            multiplier, limit = 80 * (len(self.params) + 1) + 4, 1_000_000
        elif isinstance(self, SweepIn) and self.mode == "simulate":
            multiplier, limit = self.count, 240_000
        if steps * multiplier > limit:
            raise ValueError(f"toplu islem adim butcesi asildi ({limit})")
        return self

    @field_validator("thrust_profile")
    @classmethod
    def _sorted_profile(cls, v):
        if v is None:
            return v
        if len(v) < 2:
            raise ValueError("thrust_profile en az 2 nokta olmali")
        if any(abs(p[1]) > 100.0 for p in v):
            raise ValueError("thrust_profile itki degerleri [-100, 100] N araliginda olmali")
        ts = [float(p[0]) for p in v]
        if any(t < 0.0 for t in ts):
            raise ValueError("thrust_profile zamanlari negatif olamaz")
        if any(b < a for a, b in zip(ts, ts[1:])):
            raise ValueError("thrust_profile zamana gore sirali olmali")
        return v


class SimulateOut(FiniteModel):
    t: list[float]
    eta: list[list[float]]
    quat: list[list[float]]
    nu: list[list[float]]
    energy: list[float]
    meta: dict

    @model_validator(mode="after")
    def _series_shape(self):
        n = len(self.t)
        if not 2 <= n <= 5001 or len(self.energy) != n:
            raise ValueError("eksik veya asiri uzun simulasyon serisi")
        for rows, width in ((self.eta, 6), (self.quat, 4), (self.nu, 6)):
            if len(rows) != n or any(len(row) != width for row in rows):
                raise ValueError("simulasyon serisi boyutlari eslesmiyor")
        if self.t[0] < 0 or any(b <= a for a, b in zip(self.t, self.t[1:])):
            raise ValueError("simulasyon zamanlari artan olmali")
        return self


class CompareIn(SimulateIn):
    """Deney karsilastirma istegi: simulasyon girdileri + deney CSV metni."""
    csv: str = Field(min_length=1, max_length=4_000_000)


class MetricOut(BaseModel):
    rmse: float
    nrmse: float | None
    r2: float | None


class CompareOut(BaseModel):
    """Karsilastirma ciktisi: kanallar, seriler, metrikler, model hatasi."""
    channels: list[str]
    exp: dict
    sim: dict
    metrics: dict[str, MetricOut]
    model_error_pct: float | None
    overlap: dict
    meta: dict


class UpdateIn(CompareIn):
    """Guncelleme istegi: kestirilecek parametreler + yontem + held-out.

    method: 'least_squares' (scipy TRF, varsayilan) | 'coordinate'.
    holdout_csv: opsiyonel ikinci deney; arama `csv` (egitim) uzerinde
    yapilir, once/sonra metrik/seriler held-out uzerinden raporlanir.
    """
    params: list[str] = Field(
        default_factory=lambda: ["cd_x", "cd_n"], max_length=4)
    method: str = "least_squares"
    holdout_csv: str | None = Field(default=None, max_length=4_000_000)


class UpdateOut(BaseModel):
    """Once/sonra guncelleme ciktisi: degerler, hatalar, seriler, arama izi.

    error_* held-out (varsa) uzerinden; error_*_train_pct egitim hatasi
    (yalnizca holdout verildiginde dolu).
    """
    params: list[str]
    method: str
    holdout: bool
    before: dict[str, float]
    after: dict[str, float]
    error_before_pct: float
    error_after_pct: float
    error_before_train_pct: float | None = None
    error_after_train_pct: float | None = None
    n_evals: int
    trace: list[dict]
    exp: dict
    sim_before: dict
    sim_after: dict
    metrics_before: dict[str, MetricOut]
    metrics_after: dict[str, MetricOut]
    meta: dict


class DispersionIn(SimulateIn):
    """Dagilim kosusu istegi: n Monte-Carlo tekrari (tohumlu, tekrarlanabilir)."""
    n_runs: int = Field(default=60, ge=10, le=200)
    seed: int = Field(default=0, ge=0, le=2 ** 31 - 1)


class SurrogatePredictIn(FiniteModel):
    """Vekil tahmin istegi: spec + itki -> 8 hedef (simulasyonsuz)."""
    spec: DesignIn = Field(default_factory=DesignIn)
    thrust_n: float = Field(default=0.2, ge=0.0, le=100.0)


class SurrogatePredictOut(BaseModel):
    """Vekil tahmin ciktisi: hedefler + guven bandi + OOD + meta."""
    targets: dict[str, float]
    lo: dict[str, float]
    hi: dict[str, float]
    ood: list[str]
    in_range: bool
    meta: dict


class SweepIn(SimulateIn):
    """Parametre tarama istegi (Faz 2d): tek alani [start, stop] araliginda tarar.

    SimulateIn alanlari (duration, dt, thrust_n, ...) yalnizca mode=simulate
    icin kullanilir; mode=properties'te yalnizca ozellikler hesaplanir.
    """
    param: str = "L"
    start: float = 0.5
    stop: float = 1.5
    count: int = Field(default=11, ge=2, le=60)
    mode: str = "properties"


class SweepColumn(BaseModel):
    key: str
    label: str
    unit: str


class SweepColumnMeta(BaseModel):
    """Kolon anahtari -> okunabilir etiket + birim (additive ek alan)."""
    label: str
    unit: str


class SweepOut(BaseModel):
    """Tarama ciktisi: sutun tanimlari + duz satirlar (value + metrikler)."""
    param: str
    mode: str
    columns: list[SweepColumn]
    rows: list[dict]
    meta: dict
    column_meta: dict[str, SweepColumnMeta] = {}


class ProjectOut(BaseModel):
    """Proje JSON'u: spec + hesaplanan ozellikler (Faz 2 disa aktarim)."""
    format: str
    version: int
    spec: dict
    properties: PropertiesOut


class ProfileOut(BaseModel):
    """Govde profil kesiti (canli 3B onizleme)."""
    x: list[float]
    r: list[float]
    L: float
    D_max: float

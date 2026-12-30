"""Parametreli tasarim specifikasyonu: UI/API <-> cekirdek koprusu.

DesignSpec, tasarim ekranindaki slider/elemanlarin JSON karsiligidir.
Fizik hesabi burada yeniden yazilmaz: govde, kutle, hidrostatik ve
hidrodinamik degerleri cekirdek fonksiyonlardan (core.*) uretilir.
Tum birimler SI.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from ..core.geometry import BodyParams, RevolutionBody
from ..core.hydrodynamics import (DragParams, Fin, added_mass_matrix,
                                  pressure_center)
from ..core.hydrostatic import (
    RHO_SEAWATER,
    buoyancy_n,
    draft_for_mass,
    metacentric_height_submerged,
    neutral_buoyancy_mass_kg,
    weight_n,
)
from ..core.mass import Component, mass_properties
from ..core.propulsion import PropellerSpec, operating_point


@dataclass(frozen=True)
class DesignSpec:
    # govde profili (BodyParams ile ayni anlam)
    L: float = 0.90
    D_max: float = 0.12
    nose_ratio: float = 0.30
    tail_ratio: float = 0.25
    nose_shape: float = 2.0
    tail_shape: float = 1.0
    base_radius: float = 0.015
    # kabuk (3B baski)
    shell_density_kg_m3: float = 1240.0
    wall_thickness_m: float = 0.003
    shell_mass_kg: float | None = None  # None -> geometrik kabuk kutlesi
    # yuzey puruzlulugu (m): bugun fizigi etkilemez, kaydedilir + CFD
    # duvar fonksiyonuna girer (docs/cfd_case0.md). 3B baski ~20-100 um.
    roughness_m: float = 50e-6
    # surukleme katsayilari (cd_n: Case-5 CFD kalibrasyonu, 2 govde + 2 hiz)
    cd_x: float = 0.30
    cd_n: float = 0.45
    # su yogunlugu (tank: taze su ~998, deniz suyu 1025)
    rho: float = RHO_SEAWATER
    # itki sistemi (propulziyon): UI paneli + simulasyon varsayilan itkisi.
    # Fizik cekirdegini degistirmez; kaydedilir/aktarilir (proje JSON, preset).
    motor_tipi: str = "suzulme"
    itki_max_n: float = 10.0
    motor_guc_w: float = 50.0
    motor_verim: float = 0.55
    batarya_wh: float = 90.0
    propeller_diameter_m: float = 0.075
    propeller_hub_diameter_m: float = 0.024
    propeller_blades: int = 3
    propeller_pitch_m: float = 0.060
    motor_max_rpm: float = 3600.0
    motor_max_torque_nm: float = 0.25
    propeller_enabled: bool = False
    propeller_rotation_direction: int = 1
    propeller_enclosure: str = "open"  # open | guard | duct
    propeller_guard_radial_clearance_m: float = 0.010
    propeller_guard_rod_radius_m: float = 0.003
    propeller_guard_rod_count: int = 6
    propeller_guard_axial_length_m: float = 0.100
    propeller_duct_length_m: float = 0.045
    propeller_duct_exit_ratio: float = 1.05
    # ic elemanlar (nokta kutlesi) ve kanatciklar
    components: tuple[Component, ...] = field(default_factory=tuple)
    fins: tuple[Fin, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for name in ("L", "D_max", "nose_ratio", "tail_ratio", "nose_shape",
                     "tail_shape", "base_radius", "shell_density_kg_m3",
                     "wall_thickness_m", "roughness_m", "cd_x", "cd_n", "rho",
                     "itki_max_n", "motor_guc_w", "motor_verim", "batarya_wh",
                     "propeller_diameter_m", "propeller_hub_diameter_m",
                     "propeller_pitch_m", "motor_max_rpm", "motor_max_torque_nm",
                     "propeller_guard_radial_clearance_m", "propeller_guard_rod_radius_m",
                     "propeller_guard_axial_length_m", "propeller_duct_length_m",
                     "propeller_duct_exit_ratio"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} sonlu olmali (SI birimleri)")
        if self.shell_mass_kg is not None and not math.isfinite(self.shell_mass_kg):
            raise ValueError("shell_mass_kg sonlu olmali")
        for name in ("propeller_blades", "propeller_guard_rod_count", "propeller_rotation_direction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(float(value)) or int(value) != value:
                raise ValueError(f"{name} tam sayi olmali")
        if self.propeller_rotation_direction not in (-1, 1):
            raise ValueError("propeller_rotation_direction +1 veya -1 olmali")
        if self.propeller_hub_diameter_m <= 0.0 or self.propeller_pitch_m <= 0.0:
            raise ValueError("pervane gobek capi ve hatvesi pozitif olmali")
        if self.rho <= 0.0:
            raise ValueError("rho sifirdan buyuk olmali")
        if self.shell_density_kg_m3 <= 0.0:
            raise ValueError("shell_density_kg_m3 sifirdan buyuk olmali")
        if self.wall_thickness_m <= 0.0:
            raise ValueError("wall_thickness_m sifirdan buyuk olmali")
        if self.shell_mass_kg is not None and self.shell_mass_kg <= 0.0:
            raise ValueError("shell_mass_kg sifirdan buyuk olmali")
        if self.roughness_m < 0.0:
            raise ValueError("roughness_m negatif olamaz")
        if self.itki_max_n < 0.0:
            raise ValueError("itki_max_n negatif olamaz")
        if not 0.0 < self.motor_verim <= 1.0:
            raise ValueError("motor_verim (0, 1] araliginda olmali")
        if self.motor_guc_w < 0.0:
            raise ValueError("motor_guc_w negatif olamaz")
        if self.batarya_wh < 0.0:
            raise ValueError("batarya_wh negatif olamaz")
        if self.propeller_diameter_m <= self.propeller_hub_diameter_m:
            raise ValueError("pervane capi gobek capindan buyuk olmali")
        if self.propeller_blades < 2 or self.propeller_blades > 8:
            raise ValueError("pervane kanat sayisi 2-8 araliginda olmali")
        if self.motor_max_rpm <= 0.0 or self.motor_max_torque_nm <= 0.0:
            raise ValueError("motor devir ve torku pozitif olmali")
        if self.propeller_enclosure not in {"open", "guard", "duct"}:
            raise ValueError("propeller_enclosure open, guard veya duct olmali")
        if self.propeller_guard_radial_clearance_m <= 0.0 or self.propeller_guard_rod_radius_m <= 0.0:
            raise ValueError("pervane koruma boyutlari pozitif olmali")
        if self.propeller_guard_rod_count < 4 or self.propeller_guard_rod_count > 16:
            raise ValueError("koruyucu cubuk sayisi 4-16 araliginda olmali")
        if self.propeller_guard_axial_length_m <= 0.0 or self.propeller_guard_axial_length_m > 0.3:
            raise ValueError("kafes eksenel uzunlugu gecersiz")
        if self.propeller_duct_length_m <= 0.0 or self.propeller_duct_exit_ratio < 1.0:
            raise ValueError("duct boyutlari gecersiz")

    # ------------------------------------------------------------------ #
    #  Cekirdek nesneleri
    # ------------------------------------------------------------------ #
    def body_params(self) -> BodyParams:
        return BodyParams(
            L=self.L, D_max=self.D_max, nose_ratio=self.nose_ratio,
            tail_ratio=self.tail_ratio, nose_shape=self.nose_shape,
            tail_shape=self.tail_shape, base_radius=self.base_radius,
        )

    def body(self) -> RevolutionBody:
        return RevolutionBody(self.body_params())

    def component_list(self) -> list[Component]:
        return list(self.components)

    def fin_list(self) -> list[Fin]:
        return list(self.fins)

    def drag_params(self) -> DragParams:
        return DragParams(cd_x=self.cd_x, cd_n=self.cd_n)

    # ------------------------------------------------------------------ #
    #  JSON
    # ------------------------------------------------------------------ #
    def to_dict(self) -> dict:
        d = {
            "L": self.L, "D_max": self.D_max,
            "nose_ratio": self.nose_ratio, "tail_ratio": self.tail_ratio,
            "nose_shape": self.nose_shape, "tail_shape": self.tail_shape,
            "base_radius": self.base_radius,
            "shell_density_kg_m3": self.shell_density_kg_m3,
            "wall_thickness_m": self.wall_thickness_m,
            "shell_mass_kg": self.shell_mass_kg,
            "roughness_m": self.roughness_m,
            "cd_x": self.cd_x, "cd_n": self.cd_n, "rho": self.rho,
            "motor_tipi": self.motor_tipi,
            "itki_max_n": self.itki_max_n,
            "motor_guc_w": self.motor_guc_w,
            "motor_verim": self.motor_verim,
            "batarya_wh": self.batarya_wh,
            "propeller_diameter_m": self.propeller_diameter_m,
            "propeller_hub_diameter_m": self.propeller_hub_diameter_m,
            "propeller_blades": self.propeller_blades,
            "propeller_pitch_m": self.propeller_pitch_m,
            "motor_max_rpm": self.motor_max_rpm,
            "motor_max_torque_nm": self.motor_max_torque_nm,
            "propeller_enabled": self.propeller_enabled,
            "propeller_rotation_direction": self.propeller_rotation_direction,
            "propeller_enclosure": self.propeller_enclosure,
            "propeller_guard_radial_clearance_m": self.propeller_guard_radial_clearance_m,
            "propeller_guard_rod_radius_m": self.propeller_guard_rod_radius_m,
            "propeller_guard_rod_count": self.propeller_guard_rod_count,
            "propeller_guard_axial_length_m": self.propeller_guard_axial_length_m,
            "propeller_duct_length_m": self.propeller_duct_length_m,
            "propeller_duct_exit_ratio": self.propeller_duct_exit_ratio,
            "components": [
                {"name": c.name, "mass_kg": c.mass_kg, "x_m": c.x_m,
                 "y_m": c.y_m, "z_m": c.z_m, "material": c.material,
                 "mass_override_kg": c.mass_override_kg,
                 "cg_override_m": (None if c.cg_override_m is None
                                   else [float(v) for v in c.cg_override_m])}
                for c in self.components
            ],
            "fins": [
                {"chord_m": f.chord_m, "span_m": f.span_m, "x_m": f.x_m,
                 "phi_deg": f.phi_deg, "h_m": f.h_m, "cd": f.cd,
                 "cd_axial": f.cd_axial, "thickness_m": f.thickness_m,
                 "material": f.material, "taper": f.taper,
                  "sweep_deg": f.sweep_deg, "cl_alpha": f.cl_alpha}
                for f in self.fins
            ],
        }
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DesignSpec":
        for name in ("propeller_blades", "propeller_guard_rod_count", "propeller_rotation_direction"):
            if name in d:
                value = d[name]
                if (isinstance(value, bool) or not math.isfinite(float(value))
                        or int(value) != float(value)):
                    raise ValueError(f"{name} tam sayi olmali")
        comps = tuple(
            Component(name=c["name"], mass_kg=float(c["mass_kg"]),
                      x_m=float(c["x_m"]), y_m=float(c.get("y_m", 0.0)),
                      z_m=float(c.get("z_m", 0.0)),
                      material=str(c.get("material", "generic")),
                      mass_override_kg=(
                          None if c.get("mass_override_kg") is None
                          else float(c["mass_override_kg"])),
                      cg_override_m=(
                          None if c.get("cg_override_m") is None
                          else (float(c["cg_override_m"][0]),
                                float(c["cg_override_m"][1]),
                                float(c["cg_override_m"][2]))))
            for c in d.get("components", [])
        )
        fins = tuple(
            Fin(chord_m=float(f["chord_m"]), span_m=float(f["span_m"]),
                x_m=float(f["x_m"]), phi_deg=float(f.get("phi_deg", 0.0)),
                h_m=float(f.get("h_m", 0.0)), cd=float(f.get("cd", 1.1)),
                cd_axial=float(f.get("cd_axial", 0.02)),
                thickness_m=float(f.get("thickness_m", 0.002)),
                material=str(f.get("material", "generic")),
                taper=float(f.get("taper", 1.0)),
                sweep_deg=float(f.get("sweep_deg", 0.0)),
                cl_alpha=None if f.get("cl_alpha") is None else float(f["cl_alpha"]))
            for f in d.get("fins", [])
        )
        return cls(
            L=float(d.get("L", 0.90)), D_max=float(d.get("D_max", 0.12)),
            nose_ratio=float(d.get("nose_ratio", 0.30)),
            tail_ratio=float(d.get("tail_ratio", 0.25)),
            nose_shape=float(d.get("nose_shape", 2.0)),
            tail_shape=float(d.get("tail_shape", 1.0)),
            base_radius=float(d.get("base_radius", 0.015)),
            shell_density_kg_m3=float(d.get("shell_density_kg_m3", 1240.0)),
            wall_thickness_m=float(d.get("wall_thickness_m", 0.003)),
            shell_mass_kg=(None if d.get("shell_mass_kg") is None
                           else float(d["shell_mass_kg"])),
            roughness_m=float(d.get("roughness_m", 50e-6)),
            cd_x=float(d.get("cd_x", 0.30)), cd_n=float(d.get("cd_n", 0.45)),
            rho=float(d.get("rho", RHO_SEAWATER)),
            motor_tipi=str(d.get("motor_tipi", "suzulme")),
            itki_max_n=float(d.get("itki_max_n", 10.0)),
            motor_guc_w=float(d.get("motor_guc_w", 50.0)),
            motor_verim=float(d.get("motor_verim", 0.55)),
            batarya_wh=float(d.get("batarya_wh", 90.0)),
            propeller_diameter_m=float(d.get("propeller_diameter_m", 0.075)),
            propeller_hub_diameter_m=float(d.get("propeller_hub_diameter_m", 0.024)),
            propeller_blades=int(d.get("propeller_blades", 3)),
            propeller_pitch_m=float(d.get("propeller_pitch_m", 0.060)),
            motor_max_rpm=float(d.get("motor_max_rpm", 3600.0)),
            motor_max_torque_nm=float(d.get("motor_max_torque_nm", 0.25)),
            propeller_enabled=bool(d.get("propeller_enabled", False)),
            propeller_rotation_direction=int(d.get("propeller_rotation_direction", 1)),
            propeller_enclosure=str(d.get("propeller_enclosure", "open")),
            propeller_guard_radial_clearance_m=float(d.get("propeller_guard_radial_clearance_m", 0.010)),
            propeller_guard_rod_radius_m=float(d.get("propeller_guard_rod_radius_m", 0.003)),
            propeller_guard_rod_count=int(d.get("propeller_guard_rod_count", 6)),
            propeller_guard_axial_length_m=float(d.get("propeller_guard_axial_length_m", 0.100)),
            propeller_duct_length_m=float(d.get("propeller_duct_length_m", 0.045)),
            propeller_duct_exit_ratio=float(d.get("propeller_duct_exit_ratio", 1.05)),
            components=comps, fins=fins,
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, s: str) -> "DesignSpec":
        return cls.from_dict(json.loads(s))

    # ------------------------------------------------------------------ #
    #  Hesaplanan ozellikler (tasarim ekraninin deger paneli)
    # ------------------------------------------------------------------ #
    def properties(self, u0_mps: float = 0.3) -> dict:
        """Tasarim degerlerini toplar; hicbir hesap yeniden yazilmaz.

        Donus: geometri, kutle (+ kutle butcesi), hidrostatik (W, B, W-B,
        GM, denge cizmesi), hidrodinamik (eklenik kucul kosegeni, Munk),
        yuzey (puruzluluk) ve stabilite (basinc merkezi + kalibre)
        alt sozlukleri. u0_mps: CP/stall hesabinin referans hizi.
        """
        body = self.body()
        geo = body.properties()
        mp = mass_properties(
            body,
            shell_density_kg_m3=self.shell_density_kg_m3,
            wall_thickness_m=self.wall_thickness_m,
            shell_mass_kg=self.shell_mass_kg,
            components=self.component_list(),
            fins=self.fin_list(),
        )
        w = weight_n(mp.mass_kg)
        b = buoyancy_n(mp.volume_m3, self.rho)
        # NED: kg = CG'nin CB ustundeki yuksekligi (cg_z asagi pozitif)
        kg_m = -float(mp.cg_m[2])
        gm_sub = metacentric_height_submerged(kb_m=0.0, kg_m=kg_m)
        try:
            draft_m: float | None = draft_for_mass(body, mp.mass_kg, self.rho)
        except ValueError:
            draft_m = None
        a = added_mass_matrix(body, self.rho, cg_x=None,
                              fins=self.fin_list())
        a_diag = [float(a[i, i]) for i in range(6)]
        cgx = float(mp.cg_m[0])
        cp = pressure_center(body, self.drag_params(), self.fin_list(),
                             self.rho, u0_mps)

        def _caliber(xcp) -> float | None:
            if xcp is None:
                return None
            return (float(xcp) - cgx) / self.D_max

        cal_p, cal_y = _caliber(cp["xcp_pitch_m"]), _caliber(cp["xcp_yaw_m"])
        prop = PropellerSpec(
            rotation_direction=self.propeller_rotation_direction,
            diameter_m=self.propeller_diameter_m,
            hub_diameter_m=self.propeller_hub_diameter_m,
            pitch_m=self.propeller_pitch_m,
            blades=self.propeller_blades,
            max_rpm=self.motor_max_rpm,
            motor_power_w=self.motor_guc_w,
            motor_efficiency=self.motor_verim,
            motor_max_torque_nm=self.motor_max_torque_nm,
            max_thrust_n=self.itki_max_n,
        )
        prop_point = operating_point(u0_mps, 1.0, self.rho, prop)
        return {
            "geometry": {
                "volume_m3": float(geo.volume_m3),
                "wetted_area_m2": float(geo.wetted_area_m2),
                "lateral_area_m2": float(geo.lateral_area_m2),
                "base_area_m2": float(geo.base_area_m2),
                "max_diameter_m": float(geo.max_diameter_m),
                "ld_ratio": float(self.L / self.D_max),
                "cb_x_m": float(geo.cb_x_m),
            },
            "mass": {
                "mass_kg": float(mp.mass_kg),
                "shell_mass_kg": float(mp.shell_mass_kg),
                "fin_mass_kg": float(mp.fin_mass_kg),
                "fins_excluded_unknown_density": int(
                    mp.fins_excluded_unknown_density),
                "neutral_mass_kg": float(
                    neutral_buoyancy_mass_kg(mp.volume_m3, self.rho)),
                "cg_m": [float(v) for v in mp.cg_m],
                "cb_m": [float(v) for v in mp.cb_m],
                "inertia_diag_kg_m2": [
                    float(mp.inertia_cg_kg_m2[i, i]) for i in range(3)
                ],
                "budget": [
                    {"name": c.name, "mass_kg": float(c.effective_mass_kg),
                     "material": c.material,
                     "x_m": float(c.effective_pos_m[0]),
                     "overridden": bool(c.mass_override_kg is not None
                                        or c.cg_override_m is not None)}
                    for c in self.components
                ],
                "model_scope": {
                    "status": "provisional_incomplete_assembly",
                    "included": ["gövde kabuğu modeli", "components listesindeki noktasal kütleler", "malzeme yoğunluğu bilinen finlerin katı levha kütlesi ve analitik ataleti"],
                    "excluded": ["pervane ve şaft kütlesi/ataleti", "koruyucu kafes kütlesi/ataleti", "gövde dışı parçaların net yer değiştirme hacmi", "fin-gövde birleşimindeki gerçek iç kabuk/örtüşme düzeltmesi"],
                    "warning_tr": "Kütle modeli hâlâ tam montaj için geçicidir. Yoğunluğu tanımlı finler homojen levha olarak yaklaşık eklenir; malzemesi generic/bilinmeyen finler eklenmez. Kafes, pervane, şaft ve birleşim düzeltmeleri eksiktir. CG, atalet, nötr yüzerlik ve GM nihai montaj değerleri değildir.",
                },
            },
            "hydrostatic": {
                "weight_n": float(w),
                "buoyancy_n": float(b),
                "net_force_n": float(b - w),
                "equilibrium_margin": float(abs(b - w) / w),
                "gm_submerged_m": float(gm_sub),
                "gm_stable": bool(gm_sub > 0.0),
                "draft_m": (None if draft_m is None else float(draft_m)),
            },
            "hydrodynamics": {
                "added_mass_diag_kg": a_diag,
                "munk_kg": float(a_diag[2] - a_diag[0]),
            },
            "surface": {
                "roughness_m": float(self.roughness_m),
            },
            "stability": {
                "u0_mps": float(u0_mps),
                "xcp_pitch_m": cp["xcp_pitch_m"],
                "xcp_yaw_m": cp["xcp_yaw_m"],
                "caliber_pitch": cal_p,
                "caliber_yaw": cal_y,
                "stable_pitch": (None if cal_p is None else bool(cal_p > 0.0)),
                "stable_yaw": (None if cal_y is None else bool(cal_y > 0.0)),
            },
            "propulsion": {
                "type": self.motor_tipi,
                "diameter_m": float(self.propeller_diameter_m),
                "hub_diameter_m": float(self.propeller_hub_diameter_m),
                "pitch_m": float(self.propeller_pitch_m),
                "blades": int(self.propeller_blades),
                "max_rpm": float(self.motor_max_rpm),
                "motor_power_w": float(self.motor_guc_w),
                "motor_efficiency": float(self.motor_verim),
                "rotation_direction": self.propeller_rotation_direction,
                "operating_speed_mps": float(u0_mps),
                "full_throttle": prop_point,
            },
        }

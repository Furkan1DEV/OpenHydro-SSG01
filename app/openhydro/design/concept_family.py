"""SSG-01 build-oriented concept screening, NOT CFD or a mission validator.

Flooded fairing volume is never counted as sealed displacement. All component
properties below are design allocations, not measured hardware specifications.
Coordinates: x aft from nose, z down; this is a drawing convention, not 6-DOF x.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import atan, degrees, log10, pi, radians, sin, sqrt

import numpy as np
from scipy.integrate import simpson

from ..core.hydrodynamics import Fin
from ..core.propulsion import PropellerSpec, operating_point, operating_point_for_thrust

G = 9.80665
SOURCE = "analytical_concept_screening_uncalibrated_v1"
PROP = PropellerSpec()  # provisional CT/CQ map, not a purchased motor


@dataclass(frozen=True)
class Concept:
    geometry_id: str
    size: str
    profile: str
    body_length_m: float
    diameter_m: float
    nose_ratio: float
    tail_ratio: float
    nose_exponent: float
    fin_chord_m: float
    fin_span_m: float

    @property
    def assembly_length_m(self):
        return self.body_length_m + 0.100

    @property
    def tube_center_m(self):
        return 0.47 * self.body_length_m

    def radius(self, x):
        """Elliptic/superelliptic nose + cylinder + C2 quintic boat-tail.

        Tail ends in a 36 mm motor mount, not a mathematical sharp pole.
        """
        x = np.asarray(x, dtype=float)
        L, R = self.body_length_m, self.diameter_m / 2
        xn, xt = self.nose_ratio * L, self.tail_ratio * L
        t = np.clip(x / xn, 0, 1)
        n = self.nose_exponent
        nose = R * np.maximum(0, 1 - (1 - t)**n)**(1/n)
        u = np.clip((x - (L - xt)) / xt, 0, 1)
        smooth = 10*u**3 - 15*u**4 + 6*u**5
        r = np.where(x < xn, nose, np.where(x > L-xt, R-(R-.018)*smooth, R))
        return np.where((x < 0) | (x > L), 0, r)

    def fin(self):
        return Fin(self.fin_chord_m, self.fin_span_m, 0.0, taper=.6,
                   thickness_m=.004)


def family():
    """Frozen 5 x 3 matrix; no model fitting or ML labels are generated."""
    sizes = [("compact", .62, .12), ("small", .68, .13),
             ("balanced", .74, .14), ("payload", .80, .15),
             ("endurance", .88, .16)]
    profiles = [("short_nose", .16, .28, 2.0),
                ("balanced", .21, .32, 2.0),
                ("long_nose", .27, .35, 2.5)]
    result = []
    for i, (name, L, D) in enumerate(sizes):
        for j, (profile, nr, tr, ne) in enumerate(profiles):
            result.append(Concept(f"G{3*i+j+1:02d}", name, profile, L, D,
                                  nr, tr, ne, .120+.005*i, .085+.004*i))
    return result


def geometry(c: Concept):
    x = np.linspace(0, c.body_length_m, 4001)
    r = c.radius(x)
    volume = float(simpson(pi*r*r, x=x))
    cb = float(simpson(x*pi*r*r, x=x)/volume)
    # Frustum sum handles the rounded nose endpoint without a singular derivative.
    area = float(np.sum(pi*(r[1:]+r[:-1])*np.hypot(np.diff(x), np.diff(r))))
    return {"envelope_volume_m3": volume, "fairing_wetted_area_m2": area,
            "envelope_centroid_x_m": cb}


def hardware_budget(c: Concept, geo):
    """Concept allocations: mass, actual displaced volume, x, z, status.

    The sealed module is 110 OD x 420 overall, 380 mm tube + two 20 mm
    closure allocations. Caps require a separate mechanical design review.
    """
    L, xc = c.body_length_m, c.tube_center_m
    tube_mass = pi*(.055**2-.052**2)*.380*2700
    skin_volume = geo["fairing_wetted_area_m2"]*.002
    fin_volume = 4*c.fin().area_m2*.004
    rows = []
    def add(name, mass, displacement, x, z=0):
        rows.append(dict(name=name, mass_kg=mass, displaced_volume_m3=displacement,
                         x_m=x, z_m=z, status="design_allocation_not_measurement"))
    # Sealed volume assigned only once; battery/electronics are INSIDE it.
    add("sealed_tube", tube_mass, pi*.055**2*.420, xc)
    add("two_closures_and_seals", .40, 0, xc)
    add("90Wh_battery_envelope", 1.00, 0, xc-.070, .010)
    add("electronics_camera_and_navigation", .45, 0, xc+.050)
    add("internal_tray", .20, 0, xc, .020)
    add("fairing_2mm_flooded", skin_volume*1200, skin_volume,
        geo["envelope_centroid_x_m"])
    add("four_fins_4mm", fin_volume*1500, fin_volume, .82*L)
    add("four_external_sealed_servos", .48, .00032, .76*L)
    add("external_wet_motor_and_mount", .40, .00018, L+.025)
    add("propeller_and_guard", .18, .00008, L+.070)
    add("external_frame", .25, .00010, xc, .025)
    add("cables_connectors_and_sensors", .22, .00008, xc)
    add("unallocated_mass_reserve", .30, 0, xc)
    return rows


def hydrostatics(c, geo, rho):
    rows = hardware_budget(c, geo)
    mass0 = sum(r["mass_kg"] for r in rows)
    vol0 = sum(r["displaced_volume_m3"] for r in rows)
    # Same foam in both waters, sized in fresh water for a 250 g trim allowance.
    # Target: weight = 99.7% of buoyancy (0.3% positive buoyancy).
    foam_rho, ballast_rho = 100.0, 7800.0
    foam = max(0., (mass0+.250-.997*998*(vol0+.250/ballast_rho)) /
               (.997*998-foam_rho))
    rows.append(dict(name="depth_rated_foam_allocation", mass_kg=foam*foam_rho,
                     displaced_volume_m3=foam, x_m=.73*c.body_length_m, z_m=-.030,
                     status="density_and_depth_rating_unverified"))
    m = mass0 + foam*foam_rho
    v = vol0 + foam
    ballast = max(0., (.997*rho*v-m)/(1-.997*rho/ballast_rho))
    rows.append(dict(name="removable_trim_ballast", mass_kg=ballast,
                     displaced_volume_m3=ballast/ballast_rho,
                     x_m=c.tube_center_m, z_m=.040,
                     status="calculated_allocation_not_measured"))
    mass = sum(r["mass_kg"] for r in rows)
    volume = sum(r["displaced_volume_m3"] for r in rows)
    cbx = sum(r["displaced_volume_m3"]*r["x_m"] for r in rows)/volume
    cbz = sum(r["displaced_volume_m3"]*r["z_m"] for r in rows)/volume
    cgx0 = sum(r["mass_kg"]*r["x_m"] for r in rows)/mass
    # 1 kg battery slides +/- 40 mm; report uncorrectable trim, never hide it.
    requested_slide = (cbx-cgx0)*mass
    slide = float(np.clip(requested_slide, -.040, .040))
    for row in rows:
        if row["name"] == "90Wh_battery_envelope":
            row["x_m"] += slide
    cgx = sum(r["mass_kg"]*r["x_m"] for r in rows)/mass
    cgz = sum(r["mass_kg"]*r["z_m"] for r in rows)/mass
    # Full module plus 2 mm radial assembly clearance; sampled station check.
    stations = np.linspace(c.tube_center_m-.210, c.tube_center_m+.210, 1001)
    clearance = float(np.min(c.radius(stations))-.055-.002)
    # Annular free volume is a preliminary capacity bound, not 3-D packing proof.
    free = max(0., geo["envelope_volume_m3"]-pi*.055**2*.420
               -geo["fairing_wetted_area_m2"]*.002-.0005)
    foam_capacity = .55*free
    return dict(mass_kg=mass, displaced_volume_m3=volume, foam_volume_m3=foam,
                foam_capacity_bound_m3=foam_capacity, ballast_kg=ballast,
                positive_buoyancy_n=(rho*volume-mass)*G,
                cg_x_m=cgx, cb_x_m=cbx, bg_m=cgz-cbz,
                battery_slide_m=slide, residual_trim_m=cgx-cbx,
                tube_radial_clearance_m=clearance,
                tube_fit=clearance >= 0, foam_capacity_ok=foam <= foam_capacity,
                trim_ok=abs(cgx-cbx) <= .002,
                components=rows)


def drag(c, geo, speed, rho, nu, multiplier=1.0):
    if speed == 0:
        return 0.0
    re = speed*c.body_length_m/nu
    cf = .075/(log10(re)-2)**2  # ITTC-1957 smooth turbulent friction line
    slenderness = c.body_length_m/c.diameter_m
    # Explicit heuristic form factor. Not fitted to old STEP CFD.
    form = 1 + 1.5/slenderness**1.5 + 7/slenderness**3
    tail_penalty = {"short_nose": 1.15, "balanced": 1., "long_nose": .95}[c.profile]
    fin_area = 4*c.fin().area_m2
    equivalent_area = (cf*form*tail_penalty*geo["fairing_wetted_area_m2"]
                       + .020*fin_area + .00065)
    return .5*rho*speed**2*equivalent_area*multiplier


def condition(c, geo, hs, water, rho, nu, ground_speed, head_current, depth):
    water_speed = ground_speed + head_current
    resistance = drag(c, geo, water_speed, rho, nu)
    resistance_high = drag(c, geo, water_speed, rho, nu, 1.8)
    op = operating_point_for_thrust(water_speed, resistance, rho, PROP)
    op_high = operating_point_for_thrust(water_speed, resistance_high, rho, PROP)
    maxop = operating_point(water_speed, 1., rho, PROP)
    fin = c.fin()
    delta = radians(15)  # screening limit; no stall assertion
    q = .5*rho*water_speed**2
    lift = q*fin.area_m2*fin.lift_slope()*sin(delta)
    # 0.6 lift multiplier is an ASSUMED sensitivity, not a confidence interval.
    lever = max(.001, .82*c.body_length_m-hs["cg_x_m"])
    roll_arm = float(c.radius([.82*c.body_length_m])[0])+fin.span_m*.5
    roll_capacity = 4*.6*lift*roll_arm
    roll_fraction = op_high["torque_nm"]/max(roll_capacity, 1e-12)
    usable_fraction = max(0., 1-roll_fraction)
    pitch_capacity = 2*.6*lift*lever*usable_fraction
    restoring = (rho*hs["displaced_volume_m3"]*G*hs["bg_m"]*sin(radians(10))
                 + hs["mass_kg"]*G*abs(hs["residual_trim_m"]))
    dive_force = 2*.6*lift*usable_fraction-hs["positive_buoyancy_n"]
    fin_force = 2*.6*lift*usable_fraction
    radius_proxy = (1.2*hs["mass_kg"]*water_speed**2/fin_force
                          if fin_force > 0 else None)
    power = op["power_w"]+10.0  # provisional 10 W hotel load
    high_power = op_high["power_w"]+10.
    pressure = rho*G*depth
    return dict(geometry_id=c.geometry_id, source=SOURCE, water=water,
                depth_m=depth, ground_speed_mps=ground_speed,
                head_current_mps=head_current, water_speed_mps=water_speed,
                within_water_speed_envelope=water_speed <= 1.20+1e-12,
                pressure_gauge_pa=pressure, endcap_force_n=pressure*pi*.055**2,
                drag_n=resistance, drag_high_n=resistance_high,
                max_provisional_thrust_n=maxop["thrust_n"],
                thrust_margin_high_n=maxop["thrust_n"]-resistance_high,
                rpm=op["rpm"], shaft_torque_nm=op["torque_nm"],
                electrical_total_w=power, electrical_high_w=high_power,
                usable_energy_wh=90*.8,
                endurance_energy_only_h=(90*.8/power
                    if op["thrust_n"] >= resistance*(1-1e-8) else None),
                endurance_high_energy_only_h=(90*.8/high_power
                    if maxop["thrust_n"] >= resistance_high else None),
                thrust_balance_feasible=op["thrust_n"] >= resistance*(1-1e-8),
                roll_allocation_fraction_high=roll_fraction,
                pitch_authority_low_nm=pitch_capacity,
                pitch10_restoring_nm=restoring,
                pitch10_margin_nm=pitch_capacity-restoring,
                dive_force_margin_low_n=dive_force,
                turn_radius_fin_only_proxy_m=radius_proxy,
                fully_submerged_model_valid_at_depth=depth >= 1.,
                pressure_certified=False, mission_validated=False,
                cfd_accepted=False, ml_label_eligible=False)


def screen():
    candidates, conditions = [], []
    for c in family():
        geo = geometry(c)
        fresh = hydrostatics(c, geo, 998.)
        sea = hydrostatics(c, geo, 1025.)
        candidate = {**asdict(c), "assembly_length_m": c.assembly_length_m,
                     **geo, "fresh": fresh, "sea": sea,
                     "actual_assembly_mass_kg": None,
                     "production_released": False}
        candidates.append(candidate)
        for water, rho, nu, hs in [("fresh", 998., 1.004e-6, fresh),
                                    ("sea", 1025., 1.05366e-6, sea)]:
            for speed in [.30, .60, .90, 1.20]:
                for current in [0., .20, .40]:
                    for depth in [0., 15., 30.]:
                        conditions.append(condition(c, geo, hs, water, rho, nu,
                                                    speed, current, depth))
    return candidates, conditions

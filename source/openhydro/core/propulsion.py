"""Provisional, explainable motor/propeller operating-point model.

This is not a propeller CFD model or a calibrated open-water map. It uses an
explicit low-fidelity CT/CQ map:

    T = rho * n^2 * D^4 * CT(J)
    Q = rho * n^2 * D^5 * CQ(J)
    J = |U| / (n D)

The requested throttle defines an upper RPM. If the mapped load exceeds the
motor torque, electrical-input-power, or configured thrust limit, actual RPM
is reduced and all outputs are recalculated from the same CT/CQ operating
point. ``power_w`` is electrical input power; ``torque_nm`` and RPM determine
shaft power through P_shaft = 2 pi n Q.

This provisional map represents forward inflow only: advance ratio uses the
magnitude of vehicle speed and thrust is constrained nonnegative. Astern
propeller operation is outside the model.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi


@dataclass(frozen=True)
class PropellerSpec:
    diameter_m: float = 0.075
    hub_diameter_m: float = 0.024
    pitch_m: float = 0.060
    blades: int = 3
    max_rpm: float = 3600.0
    motor_power_w: float = 75.0
    motor_efficiency: float = 0.55
    motor_max_torque_nm: float = 0.25
    max_thrust_n: float = 6.0
    # Sign of propeller spin about body +x; the hull reaction torque is opposite.
    rotation_direction: int = 1

    def __post_init__(self) -> None:
        for name in ("diameter_m", "hub_diameter_m", "pitch_m", "max_rpm",
                     "motor_power_w", "motor_efficiency", "motor_max_torque_nm",
                     "max_thrust_n"):
            if not isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite (SI units)")
        if not 0.0 < self.hub_diameter_m < self.diameter_m:
            raise ValueError("diameter_m must exceed positive hub_diameter_m")
        if self.pitch_m <= 0.0 or self.max_rpm <= 0.0:
            raise ValueError("pitch_m and max_rpm must be positive")
        if not 0.0 < self.motor_efficiency <= 1.0:
            raise ValueError("motor_efficiency must be in (0, 1]")
        if min(self.motor_power_w, self.motor_max_torque_nm, self.max_thrust_n) < 0.0:
            raise ValueError("motor power, torque and thrust limits cannot be negative")
        if (isinstance(self.blades, bool) or not isfinite(float(self.blades))
                or int(self.blades) != self.blades or not 2 <= self.blades <= 8):
            raise ValueError("blades must be an integer in [2, 8]")
        if (isinstance(self.rotation_direction, bool)
                or not isinstance(self.rotation_direction, int)
                or self.rotation_direction not in (-1, 1)):
            raise ValueError("rotation_direction must be +1 or -1")


def _validate_inputs(speed_mps: float, command: float, rho: float) -> None:
    if not all(isfinite(float(value)) for value in (speed_mps, command, rho)):
        raise ValueError("speed, command and rho must be finite")
    if rho <= 0.0:
        raise ValueError("rho must be positive [kg/m^3]")


def unchecked_operating_point_for_diagnostics(speed_mps: float, throttle: float, rho: float,
                    prop: PropellerSpec) -> dict[str, float]:
    """Historical unchecked map, for explicit diagnostics only, not simulation.

    Throttle is treated as a requested fraction of maximum RPM. The motor is
    assumed able to run at any lower RPM; a speed/torque motor curve, ESC
    dynamics, and propeller calibration are not available in this model.
    ``motor_power_w`` is the electrical input rating, so available shaft power
    is ``motor_power_w * motor_efficiency``.
    """
    _validate_inputs(speed_mps, throttle, rho)
    throttle = max(0.0, min(1.0, float(throttle)))
    rpm_requested = throttle * max(0.0, float(prop.max_rpm))
    D = max(float(prop.diameter_m), float(prop.hub_diameter_m) * 1.01)
    efficiency = max(1e-6, min(1.0, float(prop.motor_efficiency)))
    rho = max(0.0, float(rho))
    speed = abs(float(speed_mps))
    max_torque = max(0.0, float(prop.motor_max_torque_nm))
    max_electrical_power = max(0.0, float(prop.motor_power_w))
    max_shaft_power = max_electrical_power * efficiency
    max_thrust = max(0.0, float(prop.max_thrust_n))

    if rpm_requested <= 1e-9 or D <= 0.0:
        return {"thrust_n": 0.0, "rpm": 0.0, "advance_ratio": 0.0,
                "power_w": 0.0, "ct": 0.0, "cq": 0.0,
                "torque_nm": 0.0, "useful_power_w": 0.0,
                "shaft_power_w": 0.0}

    pd = float(prop.pitch_m) / D
    zfac = (max(0.0, float(prop.blades)) / 3.0) ** 0.35

    def loads(rpm: float) -> tuple[float, float, float, float, float, float]:
        n = rpm / 60.0
        J = speed / (n * D) if n > 1e-12 else float("inf")
        ct = max(0.0, (0.115 + 0.025 * (pd - 0.8)) * zfac - 0.080 * J)
        cq = max(0.0, (0.020 + 0.006 * (pd - 0.8)) * zfac - 0.010 * J)
        thrust = rho * n * n * D**4 * ct
        torque = rho * n * n * D**5 * cq
        shaft_power = 2.0 * pi * n * torque
        return J, ct, cq, thrust, torque, shaft_power

    def feasible(rpm: float) -> bool:
        _, _, _, thrust, torque, shaft_power = loads(rpm)
        tolerance = 1e-12
        return (torque <= max_torque + tolerance
                and shaft_power <= max_shaft_power + tolerance
                and thrust <= max_thrust + tolerance)

    # The provisional map's load is nondecreasing over its positive-load
    # branch. Bisection selects the greatest feasible RPM not exceeding the
    # throttle request; it does not independently scale force or torque.
    rpm = rpm_requested
    if not feasible(rpm):
        lo, hi = 0.0, rpm_requested
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if feasible(mid):
                lo = mid
            else:
                hi = mid
        rpm = lo

    J, ct, cq, thrust, torque, shaft_power = loads(rpm)
    electrical_power = shaft_power / efficiency
    useful_power = max(0.0, float(speed_mps)) * thrust
    return {"thrust_n": float(thrust), "rpm": float(rpm),
            "advance_ratio": float(J), "power_w": float(electrical_power),
            "ct": float(ct), "cq": float(cq),
            "torque_nm": float(torque), "useful_power_w": float(useful_power),
            "shaft_power_w": float(shaft_power)}


def operating_point(speed_mps: float, throttle: float, rho: float,
                    prop: PropellerSpec) -> dict[str, float]:
    """Evaluate the provisional map and reject impossible motoring power.

    No loads are repaired/clipped to pass the energy inequality. A pass is not
    calibration, actual hardware validation or production-label authorization.
    The local import avoids a cycle with the independent diagnostic wrappers.
    """
    from .propulsion_energy_guard import validate_forward_point

    point = unchecked_operating_point_for_diagnostics(speed_mps, throttle, rho, prop)
    validate_forward_point(point)
    return point


def operating_point_for_thrust(speed_mps: float, requested_thrust_n: float,
                               rho: float, prop: PropellerSpec) -> dict[str, float]:
    """Invert the provisional CT map to meet a requested force, within limits.

    The speed controller requests thrust in newtons. This helper converts that
    force request to RPM fraction before calling ``operating_point``; throttle
    is never treated as a linear thrust fraction. The map's positive-load
    branch is monotone, so the closed-form CT inversion is valid below the
    motor-limited maximum. Returned thrust can be lower than requested when
    RPM, motor torque, input power, or the configured thrust limit is reached.
    """
    _validate_inputs(speed_mps, requested_thrust_n, rho)
    target = max(0.0, float(requested_thrust_n))
    max_rpm = max(0.0, float(prop.max_rpm))
    if target <= 0.0 or max_rpm <= 0.0:
        return operating_point(speed_mps, 0.0, rho, prop)

    maximum = operating_point(speed_mps, 1.0, rho, prop)
    if target >= maximum["thrust_n"]:
        return maximum

    diameter = max(float(prop.diameter_m), float(prop.hub_diameter_m) * 1.01)
    density = max(0.0, float(rho))
    if diameter <= 0.0 or density <= 0.0:
        return operating_point(speed_mps, 0.0, rho, prop)
    pitch_ratio = float(prop.pitch_m) / diameter
    blade_factor = (max(0.0, float(prop.blades)) / 3.0) ** 0.35
    ct_zero_advance = (0.115 + 0.025 * (pitch_ratio - 0.8)) * blade_factor
    a = density * diameter**4 * ct_zero_advance
    b = density * diameter**3 * 0.080 * abs(float(speed_mps))
    if a <= 0.0:
        return operating_point(speed_mps, 0.0, rho, prop)
    rev_per_second = (b + (b*b + 4.0*a*target) ** 0.5) / (2.0*a)
    throttle = min(1.0, max(0.0, (60.0 * rev_per_second) / max_rpm))
    return operating_point(speed_mps, throttle, rho, prop)

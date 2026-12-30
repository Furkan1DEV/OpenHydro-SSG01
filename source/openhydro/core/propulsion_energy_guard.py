"""Necessary energy gate for the provisional forward propulsion map.

No map calibration, thrust rescaling, efficiency clipping or alternate solver.
Passing this necessary power balance is NOT sufficient physical validity, a
T200 performance claim, nor permission to generate production training data.
The public operating-point function now calls validate_forward_point. Explicit
unchecked historical diagnostics remain available to reproduce past failures.
"""
from dataclasses import fields
from numbers import Integral

from .propulsion import PropellerSpec, operating_point, operating_point_for_thrust
from .rigid_assembly_checked import _number


class InvalidPropulsionEnergy(ValueError):
    """A returned point violates necessary motoring power balance or finiteness."""


def _validate_spec(prop):
    if not isinstance(prop, PropellerSpec):
        raise ValueError('Explicit PropellerSpec scenario required')
    for field in fields(prop):
        value = getattr(prop, field.name)
        if field.name in ('blades', 'rotation_direction'):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f'{field.name} must be a non-Boolean integer')
        else:
            _number(value, field.name)
    # Recheck even if a frozen dataclass was constructed through an unsafe path.
    PropellerSpec(**{f.name: getattr(prop, f.name) for f in fields(prop)})


def validate_forward_point(point):
    """Check the returned loads, not the truth of a propeller map or its inputs.

    Fixed numerical tolerance: max(1e-12 W, 1e-10 times the compared powers).
    No derived or calibrated propeller efficiency is returned. At rest useful
    power is zero, which does NOT imply zero thrust or propeller efficiency.
    """
    required = ('thrust_n', 'rpm', 'advance_ratio', 'power_w', 'ct', 'cq',
                'torque_nm', 'useful_power_w', 'shaft_power_w')
    if not isinstance(point, dict) or set(point) != set(required):
        raise InvalidPropulsionEnergy('Exact historical operating-point fields required')
    for name in required:
        try:
            value = _number(point[name], name)
        except ValueError as exc:
            raise InvalidPropulsionEnergy(str(exc)) from exc
        if value < 0:
            raise InvalidPropulsionEnergy('Forward motoring outputs must be nonnegative: '+name)
    shaft, useful, electrical = (point[k] for k in ('shaft_power_w', 'useful_power_w', 'power_w'))
    tolerance = max(1e-12, 1e-10 * max(shaft, useful))
    input_tolerance = max(1e-12, 1e-10 * max(shaft, electrical))
    if useful > shaft + tolerance:
        raise InvalidPropulsionEnergy('Useful power T*U exceeds shaft power 2*pi*n*Q; provisional map rejected, not clipped')
    if shaft > electrical + input_tolerance:
        raise InvalidPropulsionEnergy('Shaft power exceeds electrical input power')
    return dict(necessary_energy_gate_passed=True, power_tolerance_w=tolerance,
                electrical_power_tolerance_w=input_tolerance,
                shaft_minus_useful_power_w=shaft-useful,
                electrical_minus_shaft_power_w=electrical-shaft,
                propeller_map_calibrated=False, actual_T200_performance_validated=False,
                engineering_release=False, solver_authorized=False, production_ML_authorized=False,
                scope='Necessary forward motoring power inequality only; not a calibrated map, momentum/disk limit, hardware validation or label-generation authorization.')


def _evaluate(speed_mps, command, rho, prop, *, inverse):
    _validate_spec(prop)
    speed, value, density = (_number(v, n) for v, n in
                            ((speed_mps, 'forward speed'), (command, 'command'), (rho, 'density')))
    if speed < 0:
        raise ValueError('Astern/negative inflow is outside this forward energy gate')
    if density <= 0:
        raise ValueError('Density must be positive')
    if value < 0 or (not inverse and value > 1):
        raise ValueError('Nonnegative thrust request or throttle in [0,1] required; no implicit clipping')
    function = operating_point_for_thrust if inverse else operating_point
    try:
        point = function(speed, value, density, prop)
    except (OverflowError, ZeroDivisionError) as exc:
        raise InvalidPropulsionEnergy('Unrepresentable historical operating point') from exc
    check = validate_forward_point(point)
    return dict(operating_point=point, energy_check=check,
                historical_map_modified=False, load_clipping_applied=False,
                production_ML_authorized=False)


def energy_checked_operating_point(speed_mps, throttle, rho, prop):
    return _evaluate(speed_mps, throttle, rho, prop, inverse=False)


def energy_checked_thrust_request(speed_mps, requested_thrust_n, rho, prop):
    return _evaluate(speed_mps, requested_thrust_n, rho, prop, inverse=True)

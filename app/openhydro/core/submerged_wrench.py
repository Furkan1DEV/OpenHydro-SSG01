"""Opt-in fully submerged static wrench at an explicit reference point.

Uniform fluid, rigid fixed displacement, right-handed SI frame. No waterplane,
added mass, flooding prediction, structural pressure check or stability release.
No CAD/profile-to-dynamics frame conversion is inferred. Physical loads, unlike
the historical EOM restoring term g(eta), have gravity pointing downward.
"""
from fractions import Fraction

import numpy as np

from .rigid_assembly import validate_rotation
from .rigid_assembly_checked import _array, _number, _output


def submerged_static_wrench(*, mass_kg, cg_m, displacement_m3, cb_m,
                            reference_m, density_kg_m3, gravity_m_s2,
                            body_to_ned, frame_id):
    """Return actual weight/buoyancy loads and their negative EOM term.

    All positions share the declared body frame and origin; body_to_ned maps
    body vectors into north/east/down. Its third row is world down in body.
    A complete input is only an algebraic scenario, not actual installed trim.
    Explicit zero volume is allowed; unknown volume/CG/CB is never set to zero.
    """
    if not isinstance(frame_id, str) or not frame_id.strip():
        raise ValueError('An explicit common right-handed frame ID is required')
    values = {}
    for name, value in [('mass', mass_kg), ('displacement', displacement_m3),
                        ('density', density_kg_m3), ('gravity', gravity_m_s2)]:
        if value is None:
            raise ValueError(f'Unknown {name}; no physical value is inferred')
        number = _number(value, name)
        if number < 0 or (name != 'displacement' and number == 0):
            raise ValueError(f'{name} must be positive (explicit displacement may be zero)')
        values[name] = number
    positions = [_array(v, (3,), name) for v, name in
                 [(cg_m, 'CG [m]'), (cb_m, 'CB [m]'), (reference_m, 'reference [m]')]]
    rotation = validate_rotation(_array(body_to_ned, (3, 3), 'body-to-NED rotation'))
    # Exact rational arithmetic of the supplied binary64 values prevents
    # avoidable intermediate overflow/cancellation; no measurement precision claim.
    dec = Fraction.from_float
    mass, volume, rho, gravity = (dec(values[k]) for k in ('mass', 'displacement', 'density', 'gravity'))
    weight, buoyancy = mass * gravity, rho * volume * gravity
    down = [dec(float(x)) for x in rotation[2]]
    cg, cb, origin = [[dec(float(x)) for x in p] for p in positions]
    fg = [weight * x for x in down]
    fb = [-buoyancy * x for x in down]
    force = [fg[i] + fb[i] for i in range(3)]

    def moment_at(point, load):
        d = [point[i] - origin[i] for i in range(3)]
        return [d[1]*load[2] - d[2]*load[1],
                d[2]*load[0] - d[0]*load[2],
                d[0]*load[1] - d[1]*load[0]]

    mg, mb = moment_at(cg, fg), moment_at(cb, fb)
    moment = [mg[i] + mb[i] for i in range(3)]
    actual = [_output(x, 'static wrench') for x in [*force, *moment]]
    return dict(frame_id=frame_id, reference_m=positions[2].tolist(),
                weight_n=_output(weight, 'weight'), buoyancy_n=_output(buoyancy, 'buoyancy'),
                down_in_body=[float(x) for x in down],
                gravity_force_n=[_output(x, 'gravity force') for x in fg],
                buoyancy_force_n=[_output(x, 'buoyancy force') for x in fb],
                physical_wrench_n_nm=actual,
                eom_restoring_term_n_nm=[-x for x in actual],
                engineering_release=False, physical_validation=False,
                installed_trim_accepted=False, frame_mapping_authenticated=False,
                solver_authorized=False, production_ML_authorized=False,
                scope='Fully submerged rigid uniform-fluid algebra only. No waterplane, dynamic stability, pressure strength, actual CG/CB or CAD-frame identity validation.')

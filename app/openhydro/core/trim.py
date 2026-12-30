"""Constrained steady-motion trim for the existing provisional 6-DOF model.

This solves force balance, not calibration. No ideal heave/pitch actuator is
introduced: four fins and the configured single propeller supply the loads.
World z is positive down; the requested speed is body-relative surge, not
total path speed. Constant attitude and yaw rate imply constant body rates.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from scipy.optimize import least_squares

from . import dynamics as dyn
from .hydrodynamics import added_mass_matrix, controlled_fin_wrench, drag_wrench, fin_wrench
from .hydrostatic import G0, restoring_wrench
from .mass import mass_properties
from .propulsion import PropellerSpec, operating_point


def model(spec):
    body, fins = spec.body(), spec.fin_list()
    if len(fins) != 4:
        raise ValueError("Trim requires exactly four physical fins")
    mp = mass_properties(
        body, shell_density_kg_m3=spec.shell_density_kg_m3,
        wall_thickness_m=spec.wall_thickness_m, shell_mass_kg=spec.shell_mass_kg,
        components=spec.component_list(), fins=fins,
    )
    prop = PropellerSpec(
        diameter_m=spec.propeller_diameter_m, hub_diameter_m=spec.propeller_hub_diameter_m,
        pitch_m=spec.propeller_pitch_m, blades=spec.propeller_blades,
        max_rpm=spec.motor_max_rpm, motor_power_w=spec.motor_guc_w,
        motor_efficiency=spec.motor_verim, motor_max_torque_nm=spec.motor_max_torque_nm,
        max_thrust_n=spec.itki_max_n, rotation_direction=spec.propeller_rotation_direction,
    )
    rg = dyn.r_g_from_mass_properties(mp)
    rb = dyn.rigid_body_mass_matrix(mp.mass_kg, rg, dyn.inertia_body_frame(mp.inertia_cg_kg_m2))
    added = added_mass_matrix(body, spec.rho, fins=fins)
    return dict(spec=spec, body=body, fins=fins, mass=mp, prop=prop, rg=rg,
                rigid=rb, added=added, total=rb + added)


def neutral_ballast_candidate(spec, ballast_index):
    """Analytic mass/moment solution, not a measured ballast calibration.

    Change only one *internal* component's mass and longitudinal location.
    Preserve its vertical location and align total longitudinal CG with CB.
    The production model counts body displacement, not appendage displacement.
    """
    if not 0 <= ballast_index < len(spec.components):
        raise ValueError('Explicit existing ballast component index required')
    original = model(spec)['mass']
    ballast = spec.components[ballast_index]
    old_mass = ballast.effective_mass_kg
    fixed_mass = original.mass_kg - old_mass
    target_mass = spec.rho * original.volume_m3
    new_mass = target_mass - fixed_mass
    if new_mass <= 0:
        raise ValueError('Cannot neutralize: fixed mass exceeds displaced water mass')
    fixed_moment = original.mass_kg*original.cg_m[0] - old_mass*ballast.effective_pos_m[0]
    new_x = (target_mass*original.cb_m[0] - fixed_moment)/new_mass
    if not 0 < new_x < spec.L:
        raise ValueError('Required ballast lies outside body length')
    # Clear effective overrides explicitly so saved mass/position is truthful.
    comps = list(spec.components)
    pos = ballast.effective_pos_m
    comps[ballast_index] = replace(ballast, mass_kg=new_mass, x_m=new_x,
                                    y_m=float(pos[1]), z_m=float(pos[2]),
                                    mass_override_kg=None, cg_override_m=None)
    candidate = replace(spec, components=tuple(comps))
    return candidate, dict(component_index=ballast_index, component_name=ballast.name,
                           old_mass_kg=old_mass, new_mass_kg=new_mass,
                           delta_mass_kg=new_mass-old_mass,
                           old_x_m=float(pos[0]), new_x_m=new_x,
                           physical_fit_verified=False, measured=False)


def fin_angles(fins, horizontal, vertical):
    angles = []
    for fin in fins:
        phi = float(fin.phi_deg) % 360
        sign = 1.0 if phi < 180 else -1.0
        is_vertical = phi < 45 or phi > 315 or 135 < phi < 225
        angles.append(-sign * (vertical if is_vertical else horizontal))
    return np.asarray(angles)


def physical_actuation(m, nu, controls):
    """Increment beyond zero-deflection drag: propeller + actual fin loads."""
    throttle, dh, dv = controls
    angles = fin_angles(m['fins'], dh, dv)
    base = sum((fin_wrench(nu, f, m['spec'].rho) for f in m['fins']), np.zeros(6))
    load = controlled_fin_wrench(nu, m['fins'], angles, m['spec'].rho) - base
    op = operating_point(float(nu[0]), float(throttle), m['spec'].rho, m['prop'])
    load[0] += op['thrust_n']
    load[3] -= m['prop'].rotation_direction * op['torque_nm']
    return load, op


def balance(m, x, surge, yaw_rate):
    """x = roll, pitch, sway, heave, throttle, horizontal fin, vertical fin."""
    roll, pitch, v, w, throttle, dh, dv = x
    rates = yaw_rate * np.array([-np.sin(pitch), np.sin(roll)*np.cos(pitch),
                                np.cos(roll)*np.cos(pitch)])
    nu = np.r_[surge, v, w, rates]
    spec, mp = m['spec'], m['mass']
    # Match the production controller's axial-inflow convention. Oblique
    # inflow propeller performance remains an uncalibrated approximation.
    actuation, op = physical_actuation(m, nu, [throttle, dh, dv])
    angles = fin_angles(m['fins'], dh, dv)
    hyd = drag_wrench(nu, m['body'], spec.drag_params(), rho=spec.rho, fins=m['fins'])
    restoring = restoring_wrench(m['rg'], mp.mass_kg*G0, spec.rho*mp.volume_m3*G0, roll, pitch)
    coriolis = (dyn.rigid_body_coriolis_n(mp.mass_kg, m['rg'], m['rigid'][3:, 3:], nu)
                + dyn.added_mass_coriolis_n(m['added'], nu))
    residual = hyd + actuation - restoring - coriolis
    q = dyn.quat_from_euler(roll, pitch, 0.)
    rotation = np.eye(3) + 2*q[0]*dyn.skew(q[1:]) + 2*dyn.skew(q[1:])@dyn.skew(q[1:])
    return dict(residual=residual, nu=nu, quat=q, world_velocity=rotation@nu[:3],
                actuation=actuation, fin_angles=angles, operating_point=op)


def solve_trim(m, surge, *, vertical_speed=0., yaw_rate=0., max_nfev=180):
    if not (math.isfinite(surge) and surge > 0 and np.isfinite([vertical_speed, yaw_rate]).all()):
        raise ValueError("Finite forward surge and finite path commands required")
    limit = math.radians(20.)
    lo = [-math.radians(30), -math.radians(25), -.4*surge, -.4*surge, 0., -limit, -limit]
    hi = [math.radians(30), math.radians(25), .4*surge, .4*surge, 1., limit, limit]
    scales = np.array([1., 1., 1., .1, .1, .1])

    def fun(x):
        b = balance(m, x, surge, yaw_rate)
        return np.r_[b['residual']/scales, (b['world_velocity'][2]-vertical_speed)/.1]

    initial = [0., 0., 0., 0., .4, 0., 0.]
    result = least_squares(fun, initial, bounds=(lo, hi), max_nfev=max_nfev,
                           xtol=1e-11, ftol=1e-11, gtol=1e-11, x_scale='jac')
    b = balance(m, result.x, surge, yaw_rate)
    acceleration = np.linalg.solve(m['total'], b['residual'])
    # Independent public-kernel evaluation at the solved state. No controller,
    # current, virtual heave actuator, or quaternion projection is used.
    rhs = dyn._make_deriv(m['body'], m['mass'], rho=m['spec'].rho,
                         drag_params=m['spec'].drag_params(), fins=m['fins'],
                         current=np.zeros(3), tau=lambda t: b['actuation'], controller=None)
    state = np.r_[[0., 0., 5.], b['quat'], b['nu']]
    actual_acceleration = rhs(0., state)[7:13]
    kernel_error = float(np.max(np.abs(actual_acceleration-acceleration)))
    # Low-angle screening only; this is not a calibrated fin stall boundary.
    local_angles = []
    for f, delta in zip(m['fins'], b['fin_angles']):
        velocity = b['nu'][:3] + np.cross(b['nu'][3:], f.centroid())
        # fin_wrench uses a rotated normal; compute incidence against it.
        span = f.span_dir()
        normal = f.normal()*np.cos(delta) + np.cross(span, f.normal())*np.sin(delta)
        local_angles.append(float(np.arctan2(-np.dot(velocity, normal), abs(velocity[0]))))
    force_ok = bool(np.max(np.abs(b['residual'][:3])) <= 1e-5)
    moment_ok = bool(np.max(np.abs(b['residual'][3:])) <= 1e-6)
    path_error = float(b['world_velocity'][2]-vertical_speed)
    low_angle = max(abs(a) for a in local_angles) <= math.radians(15.)
    return dict(surge_m_s=surge, requested_vertical_speed_m_s=vertical_speed,
                requested_yaw_rate_rad_s=yaw_rate, optimizer_success=bool(result.success),
                nfev=int(result.nfev), unknowns=result.x.tolist(), state=state.tolist(),
                residual_force_n=b['residual'][:3].tolist(), residual_moment_nm=b['residual'][3:].tolist(),
                acceleration=acceleration.tolist(), kernel_acceleration_error=kernel_error,
                path_vertical_error_m_s=path_error, world_velocity_m_s=b['world_velocity'].tolist(),
                fin_angles_rad=b['fin_angles'].tolist(), fin_incidence_rad=local_angles,
                operating_point=b['operating_point'], active_bounds=result.active_mask.tolist(),
                numerical_trim_pass=bool(result.success and force_ok and moment_ok and abs(path_error)<=1e-6 and kernel_error<=1e-9),
                low_angle_screen_pass=bool(low_angle), calibrated=False,
                mission_success=False, physical_validation=False)

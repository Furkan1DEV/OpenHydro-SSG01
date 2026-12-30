"""Versioned G17 allocation audits; never hardware/mission certification.

Frozen concept sources are read, not edited. SI units; drawing x aft, z down.
The floodable fairing's void is deliberately excluded from displacement.
"""
from copy import deepcopy
from math import pi, sin, radians, sqrt, log10

import numpy as np
from scipy.optimize import linprog

from .concept_family import G
from ..core.propulsion import PropellerSpec, operating_point_for_thrust


def rebalance(budget, rho, positive_fraction=.003, ballast_z=.03, tray_z=.0445):
    """Solve ballast mass and battery position, retaining allocated wet volumes.

    Positive fraction is (rho*V-m)/(rho*V), NOT a measured buoyancy reserve.
    The flooded steel ballast displaces m/7800. No silent position clipping.
    """
    if not 0 < positive_fraction < .1 or rho <= 0:
        raise ValueError('rho>0 and 0<positive_fraction<0.1 required')
    rows=deepcopy(budget['components'])
    ballast=next(r for r in rows if r['name']=='removable_trim_ballast')
    battery=next(r for r in rows if r['name']=='90Wh_battery_envelope')
    tray=next(r for r in rows if r['name']=='internal_tray')
    tray['z_m']=tray_z
    others=[r for r in rows if r is not ballast]
    m=sum(r['mass_kg'] for r in others)
    v=sum(r['displaced_volume_m3'] for r in others)
    ballast_mass=((1-positive_fraction)*rho*v-m)/(1-(1-positive_fraction)*rho/7800)
    if ballast_mass < 0:
        raise ValueError('negative ballast: sealed-volume design must change')
    ballast.update(mass_kg=ballast_mass,displaced_volume_m3=ballast_mass/7800,z_m=ballast_z)
    mass=sum(r['mass_kg'] for r in rows)
    volume=sum(r['displaced_volume_m3'] for r in rows)
    cb=np.array([sum(r['displaced_volume_m3']*r[k] for r in rows)/volume
                 for k in ['x_m','z_m']])
    battery['x_m']=float((mass*cb[0]-sum(r['mass_kg']*r['x_m'] for r in rows if r is not battery))/battery['mass_kg'])
    cg=np.array([sum(r['mass_kg']*r[k] for r in rows)/mass for k in ['x_m','z_m']])
    length=ballast_mass/(7800*.040*.025)
    return dict(components=rows,mass_kg=mass,displaced_volume_m3=volume,
                cg_x_m=float(cg[0]),cg_z_m=float(cg[1]),cb_x_m=float(cb[0]),
                cb_z_m=float(cb[1]),bg_m=float(cg[1]-cb[1]),
                positive_buoyancy_n=(rho*volume-mass)*G,
                positive_mass_reserve_kg=rho*volume-mass,
                battery_center_x_m=battery['x_m'],
                battery_module_axial_fit=(.213 <= battery['x_m']-.075
                                         and battery['x_m']+.075 <= .587),
                ballast_mass_kg=ballast_mass,ballast_length_m=length,
                ballast_module_gap_m=.190-(.120+length/2),
                positive_fraction=positive_fraction,ballast_z_m=ballast_z,
                actual_mass_kg=None,hardware_verified=False)


def load_case(info, h, rho, speed, lift_factor=.4, extra_drag_area=.001):
    """Same independent finite-wing proxy, with explicit roll/pitch/heave coupling."""
    if speed <= 0 or rho <= 0 or not 0 < lift_factor <= 1 or extra_drag_area < 0:
        raise ValueError('invalid analytical load case')
    p=info['parameters']; span=p['fin_span_m']; chord=p['fin_chord_m']
    area=span*chord*.8; ar=span**2/area
    slope=2*pi*ar/(2+sqrt(4+ar**2))
    arm=info['fin_root_radius_m']+span*(1+2*.6)/(3*(1+.6))
    lever=.82*p['body_length_m']-h['cg_x_m']
    nu=1.004e-6 if rho < 1010 else 1.05366e-6
    cf=.075/(log10(speed*p['body_length_m']/nu)-2)**2
    slender=p['body_length_m']/p['diameter_m']
    drag_area=cf*(1+1.5/slender**1.5+7/slender**3)*info['geometry']['fairing_wetted_area_m2']+.020*4*area+.00065
    drag=.5*rho*speed**2*(1.8*drag_area+extra_drag_area)
    op=operating_point_for_thrust(speed,drag,rho,PropellerSpec())
    force=.5*rho*speed**2*area*slope*sin(radians(15))*lift_factor
    vertical=2*max(0.,force-op['torque_nm']/(4*arm))
    restoring=rho*h['displaced_volume_m3']*G*h['bg_m']*sin(radians(10))
    # One explicit local tangential-force map, coordinates x aft/y right/z down.
    A=np.array([[1.,0.,-1.,0.],[-lever,0.,lever,0.],
                [0.,-lever,0.,lever],[arm,arm,arm,arm]])
    # Level submerged hover is incompatible with zero pitch moment using fins alone.
    request=np.array([-h['positive_buoyancy_n'],0.,0.,op['torque_nm']])
    lp=linprog(np.zeros(4),A_eq=A,b_eq=request,bounds=[(-force,force)]*4,method='highs')
    return dict(speed_mps=speed,fin_force_limit_n=force,resistance_n=drag,
                motor_thrust_n=op['thrust_n'],motor_input_power_w=op['power_w'],
                motor_torque_nm=op['torque_nm'],pitch10_margin_nm=vertical*lever-restoring,
                dive_force_margin_n=vertical-h['positive_buoyancy_n'],
                hinge_load_bound_nm=force*chord/2,
                thrust_margin_n=op['thrust_n']-drag,
                level_fin_only_equilibrium_feasible=bool(lp.success),
                level_fin_only_lp_status=int(lp.status),
                level_required_pitch_moment_nm=lever*h['positive_buoyancy_n'],
                mission_validated=False)


def primitive_covariance(kind, dimensions):
    """Covariance about a uniform primitive's centre; all dimensions in metres."""
    d=np.asarray(dimensions,float)
    if np.any(~np.isfinite(d)) or np.any(d<=0):
        raise ValueError('positive finite dimensions required')
    if kind=='box' and len(d)==3:
        return np.diag(d*d/12)
    if kind=='annulus_x' and len(d)==3:
        length,outer,inner=d
        if inner>=outer:
            raise ValueError('inner radius must be smaller')
        return np.diag([length*length/12,(outer*outer+inner*inner)/4,
                        (outer*outer+inner*inner)/4])
    raise ValueError('unsupported primitive')


def tensor_from_elements(elements):
    """Independent parallel-axis summation with explicit finite-size covariances."""
    mass=sum(e['mass_kg'] for e in elements)
    if mass<=0:
        raise ValueError('positive assembly mass required')
    cg=sum(e['mass_kg']*np.array(e['center_m']) for e in elements)/mass
    tensor=np.zeros((3,3))
    for e in elements:
        m=e['mass_kg']; cov=np.array(e['covariance_m2']); d=np.array(e['center_m'])-cg
        tensor+=m*((np.trace(cov)+d@d)*np.eye(3)-cov-np.outer(d,d))
    return dict(mass_kg=mass,cg_m=cg.tolist(),inertia_cg_kg_m2=tensor.tolist(),
                eigenvalues_kg_m2=np.linalg.eigvalsh(tensor).tolist(),
                hardware_verified=False)

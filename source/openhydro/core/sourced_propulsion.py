"""Opt-in forward open-water table for ONE declared hardware combination.

No fitting, extrapolation, scaling to another density/diameter or substitution
into the historical simulator. Rectangular RPM/speed interpolation is algebra,
not calibration acceptance. Useful power is checked again after interpolation.
"""
from __future__ import annotations

import math

import numpy as np

from openhydro.design.physical_inventory import checked_source, flag, number

HARDWARE_FIELDS = ('motor_id', 'propeller_id', 'esc_id', 'supply_voltage_v', 'diameter_m')
ROW_FIELDS = ('speed_mps', 'rpm', 'thrust_n', 'torque_nm', 'electrical_power_w')


def _power_check(speed, rpm, thrust, torque, electrical):
    shaft = 2 * math.pi * (rpm / 60) * torque
    useful = thrust * speed
    if not math.isfinite(shaft) or not math.isfinite(useful):
        raise ValueError('Power calculation overflow')
    if useful > shaft * (1 + 1e-9) or shaft > electrical * (1 + 1e-9):
        raise ValueError('Useful <= shaft <= electrical power required; no clipping')
    return shaft


def evaluate_propulsion_table(data, *, source_root):
    if data.get('schema') != 'ssg01.sourced_propulsion.v1':
        raise ValueError('Explicit sourced propulsion schema required')
    blockers = []
    hardware = data.get('hardware')
    if not isinstance(hardware, dict) or set(hardware) != set(HARDWARE_FIELDS):
        raise ValueError('Complete hardware identity fields required, unknowns may be null')
    for key, value in hardware.items():
        if value is None:
            blockers.append('hardware:' + key)
        elif key in ('supply_voltage_v', 'diameter_m'):
            number(value, key, positive=True)
        elif not isinstance(value, str) or not value.strip():
            raise ValueError('Hardware IDs must be nonempty text')
    if not flag(data.get('hardware_match_reviewed'), 'hardware_match_reviewed'):
        blockers.append('hardware_match_reviewed')
    if data.get('hardware_source') is None:
        blockers.append('hardware_source')
    else:
        checked_source(data['hardware_source'], source_root)
    rho = data.get('rho_kg_m3')
    if rho is None:
        blockers.append('rho_kg_m3')
    else:
        number(rho, 'rho_kg_m3', positive=True)
    rows = data.get('rows')
    if not isinstance(rows, list):
        raise ValueError('rows must be a list; an empty list records missing data')
    pairs, rpms, speeds = set(), set(), set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != set(ROW_FIELDS) | {'source'}:
            raise ValueError('Five SI row values and source required')
        values = {key: number(row[key], key) for key in ROW_FIELDS}
        u, rpm, thrust, torque, power = (values[k] for k in ROW_FIELDS)
        if min(u, thrust) < 0 or min(rpm, torque, power) <= 0:
            raise ValueError('Forward table requires speed/thrust >= 0 and RPM/torque/power > 0')
        checked_source(row['source'], source_root)
        _power_check(u, rpm, thrust, torque, power)
        pair = (rpm, u)
        if pair in pairs:
            raise ValueError('Duplicate RPM/speed point; resolve replicates explicitly')
        pairs.add(pair)
        rpms.add(rpm)
        speeds.add(u)
    if len(rpms) < 2 or len(speeds) < 2 or len(pairs) != len(rpms) * len(speeds):
        blockers.append('complete_rectangular_RPM_speed_grid_minimum_2x2')
    return dict(input_complete=not blockers, blockers=blockers, row_count=len(rows),
                rpm_range=[min(rpms), max(rpms)] if rpms else None,
                speed_range_mps=[min(speeds), max(speeds)] if speeds else None,
                calibration_accepted=False, engineering_release=False, accepted_for_ml=False,
                scope='Declared single-hardware table; source hashes do not authenticate measurements')


def interpolate_propulsion_table(data, *, speed_mps, rpm, hardware, rho_kg_m3, source_root):
    """Revalidate sources on each call; reject mismatched hardware/out-of-range queries."""
    audit = evaluate_propulsion_table(data, source_root=source_root)
    if not audit['input_complete']:
        raise ValueError('Incomplete source-bound propulsion table')
    if not isinstance(hardware, dict) or set(hardware) != set(HARDWARE_FIELDS):
        raise ValueError('Explicit query hardware identity required')
    for key in HARDWARE_FIELDS:
        if key in ('supply_voltage_v', 'diameter_m'):
            number(hardware[key], key, positive=True)
        elif not isinstance(hardware[key], str) or not hardware[key].strip():
            raise ValueError('Explicit query hardware IDs required')
        if hardware[key] != data['hardware'][key]:
            raise ValueError('Query hardware mismatch; cross-hardware scaling is forbidden')
    rho = number(rho_kg_m3, 'rho_kg_m3', positive=True)
    if rho != data['rho_kg_m3']:
        raise ValueError('Density mismatch; no implicit scaling')
    u, n = number(speed_mps, 'speed_mps'), number(rpm, 'rpm')
    speeds = sorted({row['speed_mps'] for row in data['rows']})
    rpms = sorted({row['rpm'] for row in data['rows']})

    def bracket(axis, value):
        if not axis[0] <= value <= axis[-1]:
            raise ValueError('Outside measured grid; extrapolation is forbidden')
        index = min(max(int(np.searchsorted(axis, value, side='right')) - 1, 0), len(axis) - 2)
        low, high = axis[index:index + 2]
        return low, high, (value - low) / (high - low)

    u0, u1, a = bracket(speeds, u)
    n0, n1, b = bracket(rpms, n)
    lookup = {(row['rpm'], row['speed_mps']): row for row in data['rows']}
    nodes = [(lookup[n0, u0], (1-a)*(1-b)), (lookup[n0, u1], a*(1-b)),
             (lookup[n1, u0], (1-a)*b), (lookup[n1, u1], a*b)]
    result = {key: sum(row[key] * weight for row, weight in nodes)
              for key in ('thrust_n', 'torque_nm', 'electrical_power_w')}
    shaft = _power_check(u, n, result['thrust_n'], result['torque_nm'], result['electrical_power_w'])
    return dict(speed_mps=u, rpm=n, **result, shaft_power_w=shaft,
                useful_power_w=result['thrust_n'] * u, calibration_accepted=False,
                accepted_for_ml=False, method='bilinear RPM/speed; no extrapolation')

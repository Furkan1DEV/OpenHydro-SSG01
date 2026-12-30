"""Offline evidence intake. Missing measurements never become engineering release.

This module does not connect to hardware, run CFD, or generate training labels.
The thresholds here are review inputs, not supplier specifications.
"""
from __future__ import annotations

import math


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name}: finite positive value required')
    return float(value)


def storage_helix_envelope(length_mm, *, turns, pitch_mm, cable_diameter_mm=6.4):
    """Geometric surplus-length envelope only; no endpoints, placement or release.

    L = n sqrt((2 pi R)^2 + p^2). Neither R nor p is a supplier limit.
    Axial span includes cable thickness. Transitions consume additional length
    and must be designed separately; this is not a complete 600 mm harness.
    """
    length = _positive(length_mm, 'length_mm')
    pitch = _positive(pitch_mm, 'pitch_mm')
    diameter = _positive(cable_diameter_mm, 'cable_diameter_mm')
    if isinstance(turns, bool) or not isinstance(turns, int) or turns < 1:
        raise ValueError('turns: positive integer required')
    if pitch <= diameter:
        raise ValueError('pitch must exceed cable diameter for separated turns')
    if length <= turns * pitch:
        raise ValueError('surplus too short for this helical family')
    radius = math.sqrt((length / turns) ** 2 - pitch ** 2) / (2 * math.pi)
    if radius <= diameter / 2:
        raise ValueError('helix curvature envelope smaller than cable radius')
    curvature_radius = (radius ** 2 + (pitch / (2 * math.pi)) ** 2) / radius
    return {'centerline_radius_mm': radius, 'local_curvature_radius_mm': curvature_radius,
            'outer_diameter_mm': 2 * radius + diameter, 'axial_span_mm': turns * pitch + diameter,
            'length_mm': length, 'turns': turns, 'pitch_mm': pitch,
            'placed_in_CAD': False, 'transition_lengths_included': False,
            'supplier_bend_accepted': False, 'full_harness_release': False}


def electrical_coordination(measured):
    """Necessary scalar coordination checks, never a complete fuse/BMS release.

    Time-current curves, selectivity, fault energy, mechanical isolation and
    expert review cannot be inferred from nameplate currents alone.
    """
    keys = ('load_continuous_A', 'load_peak_A', 'wire_derated_A', 'contact_derated_A',
            'bms_continuous_A', 'fuse_nominal_A', 'fuse_dc_voltage_V',
            'bus_max_V', 'fuse_breaking_A', 'prospective_short_A',
            'temperature_limit_C', 'measured_hotspot_C', 'ambient_C',
            'test_duration_s', 'required_test_duration_s')
    missing = [key for key in keys if measured.get(key) is None]
    if missing:
        return {'status': 'BLOCKED_MISSING_MEASUREMENTS', 'missing': missing,
                'scalar_checks_pass': False, 'energization_release': False}
    v = {}
    for key in keys:
        value = measured[key]
        if key.endswith('_C'):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('finite temperature required')
            v[key] = value
        else:
            v[key] = _positive(value, key)
    checks = {
        'load_within_fuse_nominal': v['load_continuous_A'] <= v['fuse_nominal_A'],
        'fuse_within_derated_path': v['fuse_nominal_A'] <= min(v['wire_derated_A'], v['contact_derated_A']),
        'load_within_BMS_continuous': v['load_continuous_A'] <= v['bms_continuous_A'],
        'DC_voltage_rating': v['fuse_dc_voltage_V'] >= v['bus_max_V'],
        'DC_interrupting_capacity': v['fuse_breaking_A'] >= v['prospective_short_A'],
        'hotspot_below_limit': v['ambient_C'] <= v['measured_hotspot_C'] <= v['temperature_limit_C'],
        'duration_covered': v['test_duration_s'] >= v['required_test_duration_s'],
        'peak_not_below_continuous': v['load_peak_A'] >= v['load_continuous_A'],
    }
    return {'status': 'SCALAR_SCREEN_ONLY', 'checks': checks, 'scalar_checks_pass': all(checks.values()),
            'time_current_curve_review_required': True, 'inrush_and_BMS_trip_review_required': True,
            'energization_release': False}


def production_gate(*, full_mass_properties_accepted, propulsion_calibration_accepted,
                    fin_calibration_accepted, geometry_frozen, mesh_topology_accepted,
                    wall_model_accepted, geometry_fidelity_accepted, residuals_accepted,
                    mesh_sensitivity_accepted, unopened_geometry_holdout_locked):
    """Every prerequisite must be an explicit boolean, never truthy text or NaN."""
    flags = locals().copy()
    if any(type(value) is not bool for value in flags.values()):
        raise ValueError('prerequisites require explicit booleans')
    blocked = [key for key, accepted in flags.items() if not accepted]
    return {'prerequisites_pass': not blocked, 'blocked_by': blocked,
            'production_generation_authorized': not blocked,
            'solver_started': False, 'labels_generated': 0}

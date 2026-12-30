"""Source-bound four-fin intake, not a CAD or hydrodynamic acceptance test.

Positions and axes are in one explicitly described right-handed SI datum.
An exposed-planform centroid is never relabelled as a centre of pressure.
"""
from __future__ import annotations

import math

import numpy as np

from .physical_inventory import checked_source, flag, number, vector


def evaluate_fin_contract(data, *, source_root):
    if data.get('schema') != 'ssg01.fin_contract.v1':
        raise ValueError('Explicit fin contract schema required')
    blockers = []
    for field in ('datum_description', 'positive_rotation_convention'):
        value = data.get(field)
        if value is None:
            blockers.append(field)
        elif not isinstance(value, str) or not value.strip():
            raise ValueError(f'{field}: nonempty text required')
    for field in ('geometry_source', 'datum_source'):
        if data.get(field) is None:
            blockers.append(field)
        else:
            checked_source(data[field], source_root)
    if not flag(data.get('installation_reviewed'), 'installation_reviewed'):
        blockers.append('installation_reviewed')
    fins = data.get('fins')
    if not isinstance(fins, list) or len(fins) != 4:
        raise ValueError('Exactly four fin records required')
    ids, members = set(), set()
    fields = ('moving_members', 'hinge_point_m', 'hinge_axis_unit',
              'deflection_limits_deg', 'zero_reference', 'servo_linkage',
              'exposed_planform_area_m2', 'exposed_planform_centroid_m')
    diagnostics = []
    for fin in fins:
        name = fin.get('fin_id')
        if not isinstance(name, str) or not name.strip() or name in ids:
            raise ValueError('Unique nonempty fin IDs required')
        ids.add(name)
        sources = fin.get('sources')
        if not isinstance(sources, dict) or set(sources) != set(fields):
            raise ValueError('Separate source bindings required for every fin input')
        missing, values = [], {}
        for key in fields:
            raw = fin.get(key)
            if raw is None:
                missing.append(key)
            elif key == 'moving_members':
                if (not isinstance(raw, list) or not raw or
                        any(not isinstance(x, str) or not x.strip() for x in raw) or
                        len(set(raw)) != len(raw) or members.intersection(raw)):
                    raise ValueError('Moving CAD members must be nonempty and disjoint')
                members.update(raw)
            elif key in ('hinge_point_m', 'hinge_axis_unit', 'exposed_planform_centroid_m'):
                values[key] = vector(raw, key)
                if key == 'hinge_axis_unit' and not math.isclose(
                        float(np.linalg.norm(values[key])), 1, rel_tol=0, abs_tol=1e-10):
                    raise ValueError('Hinge axis must be a supplied unit vector')
            elif key == 'deflection_limits_deg':
                if not isinstance(raw, list) or len(raw) != 2:
                    raise ValueError('Two deflection limits required')
                low, high = (number(x, key) for x in raw)
                if not -180 <= low <= 0 <= high <= 180 or low == high:
                    raise ValueError('Ordered physical limits must include the declared zero')
            elif key == 'exposed_planform_area_m2':
                values[key] = number(raw, key, positive=True)
            elif not isinstance(raw, str) or not raw.strip():
                raise ValueError(f'{key}: nonempty text required')
            if sources[key] is None:
                missing.append('source:' + key)
            else:
                checked_source(sources[key], source_root)
        if missing:
            blockers.append(dict(fin_id=name, missing=missing))
        diagnostics.append(dict(fin_id=name, centre_of_pressure_m=None,
                                centre_of_pressure_accepted=False))
    return dict(input_complete=not blockers, blockers=blockers, fins=diagnostics,
                CAD_motion_clearance_accepted=False, hydrodynamic_model_accepted=False,
                engineering_release=False, physical_validation=False,
                scope='Source-identified declared inputs only; no CAD sweep or force-centre inference')

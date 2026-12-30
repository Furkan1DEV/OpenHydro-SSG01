"""Opt-in installed-BOM algebra with the independent strict mass aggregator.

This does not replace the hash-bound historical parser or authenticate evidence.
CSV values use explicit SI units and a common installed world frame.
"""
import csv
import math
from pathlib import Path

from openhydro.core.rigid_assembly import RigidPart
from openhydro.core.rigid_assembly_checked import aggregate_parts_checked
from .installed_bom import NUMERIC, REQUIRED

OPTIONAL_METADATA = {'cad_body_count', 'evidence_class'}


def evaluate_installed_bom_checked(path: Path, expected_component_paths):
    expected = list(expected_component_paths)
    if not expected or any(not isinstance(x, str) or not x.strip() for x in expected) or len(set(expected)) != len(expected):
        raise ValueError('Nonempty unique candidate component paths required')
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if (len(headers) != len(set(headers)) or not set(REQUIRED) <= set(headers)
                or set(headers) - set(REQUIRED) - OPTIONAL_METADATA):
            raise ValueError('Unique required BOM columns and only known metadata allowed')
        rows = list(reader)
    if any(None in row or any(v is None for v in row.values()) for row in rows):
        raise ValueError('Malformed BOM row')
    paths = [row['component_path'] for row in rows]
    if len(set(paths)) != len(paths) or set(paths) != set(expected):
        raise ValueError('BOM component identities must exactly match candidate inventory')
    blockers, parts = [], []
    for row in rows:
        for key in ('material_verified', 'installation_verified'):
            if row[key] not in ('true', 'false'):
                raise ValueError('Verification flags must be literal true or false')
        values = {}
        for key in NUMERIC:
            if row[key].strip():
                value = float(row[key])
                if not math.isfinite(value):
                    raise ValueError('Finite SI BOM numbers required')
                values[key] = value
        if 'actual_mass_kg' in values and values['actual_mass_kg'] <= 0:
            raise ValueError('Positive installed mass required')
        missing = [k for k in (*NUMERIC, 'mass_source') if not row[k].strip()]
        unverified = [k for k in ('material_verified', 'installation_verified') if row[k] != 'true']
        if missing or unverified:
            blockers.append(dict(component_path=row['component_path'], missing=missing, unverified=unverified))
        else:
            tensor = [[values['own_Ixx_kg_m2'], values['own_Ixy_kg_m2'], values['own_Ixz_kg_m2']],
                      [values['own_Ixy_kg_m2'], values['own_Iyy_kg_m2'], values['own_Iyz_kg_m2']],
                      [values['own_Ixz_kg_m2'], values['own_Iyz_kg_m2'], values['own_Izz_kg_m2']]]
            parts.append(RigidPart(row['component_path'], values['actual_mass_kg'],
                                  [values['installed_cg_x_m'], values['installed_cg_y_m'], values['installed_cg_z_m']],
                                  tensor, row['mass_source']))
    result = dict(input_complete=not blockers, blockers=blockers, total_mass_kg=None,
                  cg_m=None, inertia_at_cg_kg_m2=None, engineering_release=False,
                  physical_validation=False, solver_authorized=False,
                  production_ML_authorized=False, source_authority_authenticated=False,
                  scope='Strict SI algebra only; declared material/installation/provenance are not authenticated. No CAD-external completeness or dynamics frame mapping.')
    if not blockers:
        aggregate = aggregate_parts_checked(parts)
        result.update(total_mass_kg=aggregate.mass_kg, cg_m=aggregate.cg_m.tolist(),
                      inertia_at_cg_kg_m2=aggregate.inertia_at_cg_kg_m2.tolist())
    return result

"""Strict SI installed-BOM parser using the existing rigid assembly algebra.

Each row is one group, already expressed in the common CAD world frame.
Off-diagonal entries are signed tensor entries (NOT unsigned products).
An algebraically complete input remains an unreviewed estimate, never release.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

from openhydro.core.rigid_assembly import RigidPart, aggregate_parts

NUMERIC = ('actual_mass_kg','installed_cg_x_m','installed_cg_y_m','installed_cg_z_m',
           'own_Ixx_kg_m2','own_Iyy_kg_m2','own_Izz_kg_m2',
           'own_Ixy_kg_m2','own_Ixz_kg_m2','own_Iyz_kg_m2')
REQUIRED = ('component_path','mass_source','material_verified','installation_verified',*NUMERIC)


def evaluate_installed_bom(path: Path, expected_component_paths):
    """Missing values block totals; no partial mass is presented as complete."""
    expected = set(expected_component_paths)
    if not expected:
        raise ValueError('Nonempty candidate component inventory required')
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if len(headers)!=len(set(headers)) or not set(REQUIRED)<=set(headers):
            raise ValueError('Missing or duplicate BOM column names')
        rows = list(reader)
    paths = [r['component_path'] for r in rows]
    if len(set(paths))!=len(paths) or set(paths)!=expected:
        raise ValueError('BOM component identities must exactly match candidate inventory')
    blockers = []
    parts = []
    for row in rows:
        if None in row or any(v is None for v in row.values()):
            raise ValueError('Malformed BOM row')
        name = row['component_path']
        for key in ('material_verified','installation_verified'):
            if row[key] not in ('true','false'):
                raise ValueError('Verification flags must be literal true or false')
        missing = [k for k in (*NUMERIC,'mass_source') if not row[k].strip()]
        flags = [k for k in ('material_verified','installation_verified') if row[k]!='true']
        values = {}
        for k in NUMERIC:
            if row[k].strip():
                v = float(row[k])
                if not math.isfinite(v):
                    raise ValueError('Finite SI BOM numbers required')
                values[k] = v
        if 'actual_mass_kg' in values and values['actual_mass_kg']<=0:
            raise ValueError('Positive installed mass required')
        if missing or flags:
            blockers.append(dict(component_path=name,missing=missing,unverified=flags))
            continue
        v = values
        tensor = [[v['own_Ixx_kg_m2'],v['own_Ixy_kg_m2'],v['own_Ixz_kg_m2']],
                  [v['own_Ixy_kg_m2'],v['own_Iyy_kg_m2'],v['own_Iyz_kg_m2']],
                  [v['own_Ixz_kg_m2'],v['own_Iyz_kg_m2'],v['own_Izz_kg_m2']]]
        parts.append(RigidPart(name,v['actual_mass_kg'],
            [v['installed_cg_x_m'],v['installed_cg_y_m'],v['installed_cg_z_m']],tensor,row['mass_source']))
    if blockers:
        return dict(input_complete=False,blockers=blockers,total_mass_kg=None,
            cg_m=None,inertia_at_cg_kg_m2=None,engineering_release=False,
            physical_validation=False)
    result = aggregate_parts(parts)
    return dict(input_complete=True,blockers=[],total_mass_kg=result.mass_kg,
        cg_m=result.cg_m.tolist(),inertia_at_cg_kg_m2=result.inertia_at_cg_kg_m2.tolist(),
        engineering_release=False,physical_validation=False,
        scope='Algebraic installed-BOM estimate; declared provenance/installation require independent review')

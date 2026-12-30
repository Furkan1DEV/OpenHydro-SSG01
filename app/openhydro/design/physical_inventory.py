"""Explicit physical inventory and fully submerged static force/moment estimates.

Independent successor to the frozen v27 CSV reader: permits non-CAD hardware,
requires reviewed completeness, validates supplied tensors even when other
fields are missing, and never converts declarations into engineering release.
All positions and tensors are in one declared right-handed Fusion world frame.
No inferred CAD-to-dynamics sign flip and no volume inferred from body sums.
"""
from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
import re

import numpy as np

from openhydro.core.rigid_assembly import RigidPart, aggregate_parts, validate_inertia

FRAME = 'fusion_world_m'


def number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{name}: finite number required')
    if positive and value <= 0:
        raise ValueError(f'{name}: positive number required')
    return float(value)


def vector(value, name):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f'{name}: three finite coordinates required')
    return np.array([number(v, name) for v in value])


def flag(value, name):
    if type(value) is not bool:
        raise ValueError(f'{name}: JSON boolean required')
    return value


def checked_source(value, root):
    """Hash identity/provenance check, not proof of the source's scientific truth."""
    if not isinstance(value, dict) or set(value) != {'path', 'sha256', 'locator'}:
        raise ValueError('Source needs path, sha256, and page/measurement locator')
    name, expected, locator = value['path'], value['sha256'], value['locator']
    if (not isinstance(name, str) or not name.strip() or '\\' in name or ':' in name
            or name.startswith('/') or '..' in name.split('/')):
        raise ValueError('Source must be a safe relative path')
    if not isinstance(expected, str) or re.fullmatch('[a-f0-9]{64}', expected) is None:
        raise ValueError('Source SHA-256 required')
    if not isinstance(locator, str) or not locator.strip():
        raise ValueError('Source page/measurement locator required')
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size == 0:
        raise ValueError('Missing/empty/escaping source file')
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Source content hash mismatch')


def evaluate_inventory(data, expected_cad_paths, *, source_root):
    """Null is unknown. Complete declared inventory still needs human review.

    Each item carries total installed group mass and own inertia, not per-unit
    values multiplied by CAD body counts. Distinct items may cover disjoint CAD
    groups or no CAD group (wires, seals, connectors etc.). Coverage alone is not
    evidence of full physical completeness; inventory_reviewed is also required.
    """
    if data.get('schema') != 'ssg01.physical_inventory.v1' or data.get('frame') != FRAME:
        raise ValueError('Explicit schema and common Fusion world SI frame required')
    reviewed = flag(data.get('inventory_reviewed'), 'inventory_reviewed')
    expected_list = list(expected_cad_paths)
    expected = set(expected_list)
    if not expected or len(expected) != len(expected_list) or any(not isinstance(v, str) or not v.strip() for v in expected):
        raise ValueError('Nonempty unique CAD inventory required')
    items = data.get('items')
    if not isinstance(items, list) or not items:
        raise ValueError('Nonempty item inventory required')
    blockers = []
    if not reviewed:
        blockers.append(dict(item_id=None, missing=['reviewed_complete_physical_inventory']))
    seen_ids = set()
    covered = set()
    parts = []
    source_count = 0
    for item in items:
        name = item.get('item_id')
        if not isinstance(name, str) or not name.strip() or name in seen_ids:
            raise ValueError('Nonempty unique physical item IDs required')
        seen_ids.add(name)
        paths = item.get('cad_paths')
        if (not isinstance(paths, list) or any(not isinstance(p, str) or p not in expected for p in paths)
                or len(set(paths)) != len(paths) or covered.intersection(paths)):
            raise ValueError('CAD groups must be known and covered at most once')
        covered.update(paths)
        installed = flag(item.get('installation_reviewed'), 'installation_reviewed')
        missing = []
        if not installed:
            missing.append('installation_reviewed')
        fields = ['mass_kg', 'cg_m', 'own_inertia_kg_m2']
        values = {}
        for key in fields:
            raw = item.get(key)
            if raw is None:
                missing.append(key)
            elif key == 'mass_kg':
                values[key] = number(raw, key, positive=True)
            elif key == 'cg_m':
                values[key] = vector(raw, key)
            else:
                if (not isinstance(raw, list) or len(raw) != 3 or any(not isinstance(r, list) or len(r) != 3 for r in raw)):
                    raise ValueError('Own inertia must be a 3x3 SI tensor')
                for row in raw:
                    for v in row:
                        number(v, key)
                values[key] = validate_inertia(raw)
        sources = item.get('sources')
        if not isinstance(sources, dict) or set(sources) != set(fields):
            raise ValueError('Separate provenance records for mass, installed CG and own inertia required')
        for key in fields:
            if sources[key] is None:
                missing.append('source:' + key)
            else:
                checked_source(sources[key], source_root)
                source_count += 1
        if missing:
            blockers.append(dict(item_id=name, missing=missing))
        else:
            parts.append(RigidPart(name, values['mass_kg'], values['cg_m'],
                values['own_inertia_kg_m2'], 'hash-identified declared sources; independent review required'))
    if covered != expected:
        raise ValueError('Every visible CAD group must be covered exactly once')
    result = dict(frame=FRAME, input_complete=not blockers, blockers=blockers,
        physical_item_count=len(items), extra_non_CAD_item_count=sum(not i['cad_paths'] for i in items),
        covered_CAD_group_count=len(covered), verified_source_bindings=source_count,
        total_mass_kg=None, cg_m=None, inertia_at_cg_kg_m2=None,
        engineering_release=False, physical_validation=False,
        scope='Declared physical inventory algebra; review flags and source hashes are not physical validation')
    if not blockers:
        total = aggregate_parts(parts)
        # Prevent overflow from becoming an apparent complete inventory result.
        number(total.mass_kg, 'aggregate mass', positive=True)
        vector(total.cg_m.tolist(), 'aggregate CG')
        result.update(total_mass_kg=total.mass_kg, cg_m=total.cg_m.tolist(),
            inertia_at_cg_kg_m2=total.inertia_at_cg_kg_m2.tolist())
    return result


def submerged_static_balance(inventory, displacement, *, source_root):
    """Fully submerged rigid configuration; return force/moment about actual CG.

    Gravity direction is explicitly supplied in Fusion coordinates. No floating
    waterplane/metacentre formula, pressure strength, automatic trim or dynamic
    stability conclusion. Displacement must exclude water-connected voids and
    avoid overlap/double counting across sealed and material volumes.
    """
    if displacement.get('frame') != FRAME or inventory.get('frame') != FRAME:
        raise ValueError('Same explicit SI frame required')
    reviewed = flag(displacement.get('displacement_reviewed'), 'displacement_reviewed')
    complete = flag(inventory.get('input_complete'), 'input_complete')
    missing = []
    rho, g, down = (displacement.get(key) for key in
                    ('rho_kg_m3', 'gravity_m_s2', 'gravity_direction_unit'))
    if rho is None:
        missing.append('rho_kg_m3')
    else:
        rho = number(rho, 'water density', positive=True)
    if g is None:
        missing.append('gravity_m_s2')
    else:
        g = number(g, 'gravity', positive=True)
    if down is None:
        missing.append('gravity_direction_unit')
    else:
        down = vector(down, 'gravity direction')
        if not math.isclose(float(np.linalg.norm(down)), 1, rel_tol=0, abs_tol=1e-10):
            raise ValueError('Explicit unit gravity direction required')
    if not complete:
        missing.append('complete_mass_CG_inertia_inventory')
    if not reviewed:
        missing.append('reviewed_net_water_excluding_displacement')
    volume = displacement.get('net_water_excluding_volume_m3')
    cb = displacement.get('cb_m')
    if volume is None:
        missing.append('net_water_excluding_volume_m3')
    else:
        volume = number(volume, 'displacement volume', positive=True)
    if cb is None:
        missing.append('cb_m')
    else:
        cb = vector(cb, 'CB')
    source = displacement.get('source')
    if source is None:
        missing.append('displacement_source')
    else:
        checked_source(source, source_root)
    result = dict(input_complete=not missing, missing=missing, frame=FRAME,
        net_force_N=None, moment_about_CG_Nm=None, neutral_mass_kg=None,
        neutral_mass_minus_actual_mass_kg=None, engineering_release=False,
        static_or_dynamic_stability_accepted=False, physical_validation=False)
    if not missing:
        mass = number(inventory['total_mass_kg'], 'total mass', positive=True)
        cg = vector(inventory['cg_m'], 'CG')
        neutral_mass = rho * volume
        force = (mass - neutral_mass) * g * down
        moment = np.cross(cb - cg, -neutral_mass * g * down)
        number(neutral_mass, 'neutral mass', positive=True)
        result.update(net_force_N=vector(force.tolist(), 'net force').tolist(),
            moment_about_CG_Nm=vector(moment.tolist(), 'moment').tolist(),
            neutral_mass_kg=neutral_mass,
            neutral_mass_minus_actual_mass_kg=neutral_mass - mass)
    return result

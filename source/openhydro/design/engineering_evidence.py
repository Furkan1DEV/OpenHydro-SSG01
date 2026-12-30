"""Versioned CAD facts, never inferred hardware or solver permission.

No material, mass, buoyancy or hydrodynamic coefficient is guessed. A source
hash confirms identity only. Unverified Fusion materials remain diagnostic.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = 'data/design/SSG01_V27_TECHNICAL_20261120/'
PREVIOUS = 'data/design/SSG01_H01_WET_DRY_NOSE_20261119/'
BINDINGS = {
    BASE+'completion.json': '48a3ebe33609311a876be25432654102b83c718e9116939af77da38c0a4cd864',
    BASE+'cad_inventory.json': '33fca907e1d26ca03d199c100ed84edb21d7e8c119397a5292b916d985c0411b',
    BASE+'readback.json': '8b144a841a2448bdd7fe32badac3e5e029b018e580c301aed6433694be23a0de',
    BASE+'rotor_sampling.json': 'bd9ea4bc46f978ae24c49b70ad53b3c951bdd333326707f67659ae8908d04e3d',
    PREVIOUS+'architecture_audit.json': '1a63141f8139c24eae0ab6c8fced10cb3c0f466a62a0c8d7d5bc9ae30b4de513',
}


def _verified(relative, expected):
    path = ROOT / relative
    raw = path.read_bytes()
    if not raw or sha256(raw).hexdigest() != expected:
        raise ValueError('Engineering evidence hash mismatch: '+relative)
    return raw


def summarize_inventory(inventory):
    """Geometric inventory only; sum of bodies is NOT union or displacement."""
    bodies = inventory['bodies']
    visible = [b for b in bodies if b['visible'] is True]
    if not visible:
        raise ValueError('Nonempty visible geometry required')
    for b in visible:
        v = b['volume_mm3']
        if isinstance(v, bool) or not isinstance(v, (int,float)) or not math.isfinite(v) or v <= 0:
            raise ValueError('Finite positive CAD volume required')
        lo, hi = b['bounds']['min_mm'], b['bounds']['max_mm']
        if len(lo) != 3 or len(hi) != 3 or any(
            not math.isfinite(x) or not math.isfinite(y) or y < x for x,y in zip(lo,hi)):
            raise ValueError('Invalid CAD bounds')
    lo = [min(b['bounds']['min_mm'][i] for b in visible) for i in range(3)]
    hi = [max(b['bounds']['max_mm'][i] for b in visible) for i in range(3)]
    return dict(native_body_count=len(bodies), visible_body_count=len(visible),
        visible_envelope_mm=[b-a for a,b in zip(lo,hi)],
        bounds_mm=dict(min=lo,max=hi),
        visible_material_assignments=dict(Counter(b['assigned_material_name'] for b in visible)),
        visible_summed_body_volume_mm3=sum(b['volume_mm3'] for b in visible),
        summed_body_volume_is_union=False, summed_body_volume_is_displacement=False)


def load_engineering_evidence():
    records = {name:json.loads(_verified(name,h)) for name,h in BINDINGS.items()}
    completion = records[BASE+'completion.json']
    readback = records[BASE+'readback.json']
    inventory = records[BASE+'cad_inventory.json']
    rotor = records[BASE+'rotor_sampling.json']
    prior = records[PREVIOUS+'architecture_audit.json']
    _verified(BASE+'v27.f3d',completion['candidate_f3d_sha256'])
    _verified(PREVIOUS+'v26.f3d',completion['source_f3d_sha256'])
    if readback['archive_sha256'] != completion['candidate_f3d_sha256'] or readback['reference_fix_verified'] is not True:
        raise ValueError('Independent readback mismatch')
    if completion['source_archive_unchanged'] is not True or completion['physical_vehicle_accepted'] is not False:
        raise ValueError('Unexpected engineering evidence scope')
    summary = summarize_inventory(inventory)
    samples = rotor['samples']
    if not samples or any(not math.isfinite(s['max_sampled_radius_mm']) or s['max_sampled_radius_mm'] <= 0 for s in samples):
        raise ValueError('Rotor samples missing or invalid')
    return dict(snapshot_date='2026-11-20', status='CAD_REFERENCE_CORRECTED_NOT_ENGINEERING_RELEASE',
        candidate='H01_v27', parent_candidate='H01_v26', preserved_design_base='H01_v15',
        verified_scope='Pinned F3D, independent readback and CAD records; not live CAD or installed hardware.',
        source_hashes_verified=True, **summary,
        joint_count=readback['joint_count'],user_parameter_count=readback['user_parameter_count'],
        dependent_references=dict(nose_start_mm=readback['parameters']['ref_nose_x']['value_mm'],
            assembly_length_mm=readback['parameters']['ref_assembly_length']['value_mm']),
        parameter_driver_verified=True, full_parametric_design=False,
        rotor=dict(body=rotor['body'],candidate_swept_diameter_mm=2*max(s['max_sampled_radius_mm'] for s in samples),
            refinement_radius_spread_mm=max(s['max_sampled_radius_mm'] for s in samples)-min(s['max_sampled_radius_mm'] for s in samples),
            catalog_nominal_diameter_mm=rotor['catalog_nominal_diameter_mm'],
            continuous_extremum_certified=False,installed_clearance_accepted=False,
            identification=rotor['identification']),
        component_records=len(inventory['components']),
        missing_actual_mass_components=[c['path'] for c in inventory['components'] if c['visible'] and c['actual_mass_kg'] is None and c['native_body_count']>0],
        actual_mass_kg=None,actual_cg_m=None,actual_inertia_kg_m2=None,
        accepted_displacement_m3=None,accepted_cb_m=None,
        material_assignments_verified=False,
        empty_rear_port_axes_mm=[p['center_mm'] for p in prior['rear_unoccupied_centerline_ports']],
        open_engineering_gates=[k for k,v in prior['engineering_gates'].items() if v is not True],
        strict_STEP_fidelity_accepted=False,common_geometry_promoted=False,
        final_vehicle_release=False,energization_release=False,
        solver_authorized=False,production_ML_authorized=False,new_CFD_ML_labels=0)


def require_candidate_analysis(evidence, operation):
    """No implicit CAD→dynamics/CFD promotion; these diagnostics cannot authorize."""
    if operation not in ('vehicle_dynamics','CFD_solver','production_ML','energization'):
        raise ValueError('Unknown candidate operation')
    candidate = evidence.get('candidate','unknown')
    raise ValueError(f'{candidate} {operation} blocked: reviewed geometry/physical inputs and explicit authorization required')

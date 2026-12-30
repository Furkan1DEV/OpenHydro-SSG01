"""Frozen H01 evidence summary. No CAD execution, solver or hardware control."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = 'data/design/SSG01_H01_COMPLETION_20261119/'
GATE = BASE + 'v21_progress_gate.json'
GATE_SHA256 = '308e8e2404fc813d5ef21832cbde46dbd4d6fa0fd132fcaee03a10409f0f7d5f'
# This is an allowlist, not paths supplied by the client or receipt.
SOURCES = (
    BASE + 'SSG01_H01_v21_20261119T130244Z.json',
    BASE + 'v21_roundtrip.json',
    BASE + 'v21_channel_volume_addendum.json',
    BASE + 'v21_external_continuous_clearance.json',
    BASE + 'v21_electrical_scenarios.json',
)


def load_hardware_evidence() -> dict:
    raw = (ROOT / GATE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != GATE_SHA256:
        raise ValueError('H01 frozen receipt hash mismatch')
    gate = json.loads(raw)
    hashes = {row['file'].replace('\\', '/'): row['sha256'] for row in gate['evidence']}
    for relative in SOURCES:
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != hashes[relative]:
            raise ValueError('H01 source hash mismatch')
    return {
        'snapshot_date': '2026-11-19',
        'status': gate['status'],
        'source_hashes_verified': True,
        'verified_scope': 'Frozen receipt and five primary JSON records; not a fresh CAD or hardware audit.',
        'main_preserved_candidate': gate['main_preserved_candidate'],
        'short_route_candidate': gate['short_route_candidate'],
        'scoped_digital_checks': gate['scoped_digital_checks'],
        'open_engineering_gates': [k for k, passed in gate['engineering_gates'].items() if not passed],
        'unallocated_600mm_lengths_mm': gate['unallocated_600mm_lengths_mm'],
        'actual_mass_CG_inertia': gate['actual_mass_CG_inertia'],
        'accepted_CB_mm': gate['accepted_CB_mm'],
        'channel_volume_balance_accepted': gate['channel_volume_balance_accepted'],
        'final_vehicle_release': gate['final_vehicle_release'],
        'energization_release': gate['energization_release'],
        'common_geometry_promoted': gate['common_geometry_promoted'],
        'new_CFD_ML_labels': gate['new_CFD_ML_labels'],
    }

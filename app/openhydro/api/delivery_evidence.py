"""Read-only, hash-checked delivery results; never trains or launches a solver."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT/'data/validation/SSG01_DELIVERY_EVIDENCE_20261118/freeze.json'


def load_delivery_evidence() -> dict:
    freeze = json.loads(FREEZE.read_text(encoding='utf-8'))
    sources = {}
    # Do not deserialize joblib or expose arbitrary filesystem paths. Read
    # exactly the two JSON records admitted by the frozen evidence receipt.
    for key, relative in {
        'ml': 'data/surrogate/SSG01_DIVE_SPECIFIC_LOGO_20261118/metrics.json',
        'cfd': 'data/cfd/SSG01_CLOSED_CAVITY_GLOBAL_20261118/reference_water_analysis/study_results.json',
    }.items():
        expected = next((value for name, value in freeze['source_sha256'].items()
                         if name.replace('\\', '/') == relative), None)
        raw = (ROOT/relative).read_bytes()
        if expected is None or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('Frozen evidence source hash mismatch')
        sources[key] = json.loads(raw)
    ml = sources['ml']
    return {
        'status': freeze['status'], 'source_hashes_verified': True,
        'ml': {'rows': ml['dive_rows'], 'geometries': ml['geometries'],
            'label_source': ml['label_source'], 'scope': ml['scope'],
            'scores': {name: {k: row[k] for k in ['mae_m', 'rmse_m', 'r2']}
                       for name, row in ml['scores'].items()}},
        'historical_cfd': [{'water': name,
            'total_drag_N': r['total_drag_N'], 'cd': r['cd_common_reference'],
            'speed_mps': r['condition']['U_m_s'],
            'yplus_band_area_fraction': r['yplus_area_fraction_30_300'],
            'saved_numerical_gates_pass': all(r['gates'].values())}
            for name, r in sources['cfd'].items()],
        'limits': [
            'ML labels are Python 6-DOF archive outputs, not CFD or experimental measurements.',
            'Archive generator versions differ; this is exploratory, not an unopened holdout.',
            'The conditional median remains the lower-MAE baseline; no automatic deployment.',
            'CFD values belong only to the historical L15 single mesh, not the new rejected candidate.',
            'New mesh acceptance, physical calibration and CFD-ML labels remain incomplete.',
        ],
        'new_training_labels': 0, 'automatic_model_deployment': False,
    }

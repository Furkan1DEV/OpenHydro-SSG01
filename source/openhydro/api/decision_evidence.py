"""Serve the versioned, read-only design-selection replay."""
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / 'data/validation/SSG01_DECISIONS_20261206_v1'
RECEIPT_SHA256 = '22a4a6cf987caa2484f35c8362e30a1963dda17fccbf3d31491ef0572cf9958c'


def load_decision_evidence() -> dict:
    receipt = (EVIDENCE / 'receipt.json').read_bytes()
    if hashlib.sha256(receipt).hexdigest() != RECEIPT_SHA256:
        raise ValueError('Decision evidence receipt identity mismatch')
    manifest = json.loads(receipt)
    payload = (EVIDENCE / 'summary.json').read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest['output_sha256']['summary.json']:
        raise ValueError('Decision evidence summary identity mismatch')
    return {**json.loads(payload), 'snapshot_hash_verified': True}

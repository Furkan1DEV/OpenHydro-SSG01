"""Explicit, hash-pinned relocation, never a search-by-name or seal rewrite."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def resolve_protected_file(original, expected_sha256, *, relocations=None):
    """Missing original may use an explicit relocation with identical SHA-256.

    An existing but changed original is NEVER hidden by a good relocated copy.
    Does not patch old manifests or imply all other protected files still match.
    """
    if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or any(c not in '0123456789abcdef' for c in expected_sha256)):
        raise ValueError('Lowercase SHA-256 digest required')
    original = Path(original)
    if original.exists():
        candidate = original
    else:
        replacement = (relocations or {}).get(str(original))
        if replacement is None:
            raise FileNotFoundError(original)
        candidate = Path(replacement)
    if not candidate.is_file() or sha256_file(candidate) != expected_sha256:
        raise ValueError(f'Protected input changed or missing: {candidate}')
    return candidate

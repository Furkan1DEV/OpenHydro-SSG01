"""Opt-in, strict rational mass aggregation; never supplies missing hardware data.

Separate from the hash-bound historical helper. Inputs use kg, m, kg*m^2 in
one declared right-handed frame; off-diagonals are signed tensor entries.
Rational arithmetic starts from the exact binary64 input, not extra measurement
precision. Output remains an algebraic estimate, not engineering acceptance.
"""
from __future__ import annotations

from fractions import Fraction
import math
from numbers import Real

import numpy as np

from .rigid_assembly import AssemblyProperties, IncompleteMassProperties, RigidPart


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} requires real numbers, not Boolean/text/complex values')
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f'{name} is outside finite binary64 range') from exc
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _array(value, shape, name):
    try:
        # Inspect elements before dtype coercion can silently turn True into 1.
        raw = np.asarray(value, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} requires shape {shape}') from exc
    if raw.shape != shape:
        raise ValueError(f'{name} requires shape {shape}')
    return np.array([_number(x, name) for x in raw.flat]).reshape(shape)


def _inertia(value):
    tensor = _array(value, (3, 3), 'own inertia')
    scale = float(np.max(np.abs(tensor)))
    if scale == 0:
        return tensor  # Explicit caller-supplied point-mass approximation only.
    with np.errstate(under='ignore'):
        unit = tensor / scale
    if not np.allclose(unit, unit.T, rtol=0, atol=1e-10):
        raise ValueError('own inertia must be symmetric')
    # Exact average avoids overflow AND halving away subnormal entries.
    symmetric = np.array([[float((Fraction.from_float(float(tensor[i, j])) +
                                  Fraction.from_float(float(tensor[j, i]))) / 2)
                           for j in range(3)] for i in range(3)])
    principal = np.linalg.eigvalsh(unit * 0.5 + unit.T * 0.5)
    if principal[0] < -1e-10 or principal[2] > principal[0] + principal[1] + 1e-10:
        raise ValueError('own inertia is not physically realizable')
    return symmetric


def _output(value, name):
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} cannot be represented as nonzero finite binary64') from exc
    if not math.isfinite(result) or (value != 0 and result == 0):
        raise ValueError(f'{name} cannot be represented as nonzero finite binary64')
    return result


def aggregate_parts_checked(parts) -> AssemblyProperties:
    """Independent rational parallel-axis sum, with strict numeric/type checks.

    No implicit frame mapping, mass, density, volume or intrinsic inertia.
    A supplied zero tensor is an explicit approximation, never a default.
    Does not change the historical helper, installed-BOM CLI, API or CAD state.
    """
    parts = list(parts)
    if not parts:
        raise ValueError('assembly must contain at least one part')
    if any(not isinstance(p, RigidPart) for p in parts):
        raise ValueError('RigidPart records required')
    names = [p.name for p in parts]
    if any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError('part names must be nonempty text')
    if len(set(names)) != len(names):
        raise ValueError('part names must be unique')
    if any(p.mass_kg is None or p.cg_m is None or p.own_inertia_kg_m2 is None for p in parts):
        raise IncompleteMassProperties('unknown mass/CG/own inertia; no partial total')
    records = []
    for p in parts:
        if not isinstance(p.evidence, str) or not p.evidence.strip():
            raise ValueError('mass-property evidence must be nonempty text')
        mass = _number(p.mass_kg, 'mass')
        if mass <= 0:
            raise ValueError('mass must be positive')
        cg = _array(p.cg_m, (3,), 'CG')
        tensor = _inertia(p.own_inertia_kg_m2)
        records.append((mass, cg, tensor))
    dec = Fraction.from_float
    rows = [(dec(m), [dec(float(x)) for x in c], [[dec(float(x)) for x in row] for row in t])
            for m, c, t in records]
    total_mass = sum((m for m, _, _ in rows), Fraction(0))
    anchor = rows[0][1]
    offset = [sum((m * (c[i] - anchor[i]) for m, c, _ in rows),
                  Fraction(0)) / total_mass for i in range(3)]
    centre = [anchor[i] + offset[i] for i in range(3)]
    total = [[Fraction(0) for _ in range(3)] for _ in range(3)]
    for m, c, tensor in rows:
        d = [(c[i] - anchor[i]) - offset[i] for i in range(3)]
        for i in range(3):
            for j in range(3):
                shift = sum((d[k] * d[k] for k in range(3) if k != i), Fraction(0)) if i == j else -d[i] * d[j]
                total[i][j] += tensor[i][j] + m * shift
    mass = _output(total_mass, 'total mass')
    cg = np.array([_output(x, 'assembly CG') for x in centre])
    tensor = np.array([[_output(x, 'assembly inertia') for x in row] for row in total])
    _inertia(tensor)  # Postcondition on the rounded output, without repairing it.
    return AssemblyProperties(mass, cg, tensor, tuple((p.name, p.evidence) for p in parts))

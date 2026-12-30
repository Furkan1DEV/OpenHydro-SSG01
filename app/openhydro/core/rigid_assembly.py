"""SI rigid-assembly mass properties with explicit, fail-closed intrinsic inertia.

No implicit H01-to-dynamics axis mapping. Inputs share one right-handed frame.
Catalog/scenario mass properties remain scenarios even when algebra is complete.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


class IncompleteMassProperties(ValueError):
    """A total must not silently treat unknown mass, centre or own inertia as zero."""


def _array(value, shape, name):
    array=np.array(value,dtype=float,copy=True)
    if array.shape!=shape or not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite with shape {shape}')
    return array


def validate_rotation(rotation):
    """Return a proper orthonormal rotation; reflections are not body rotations."""
    r=_array(rotation,(3,3),'rotation')
    if not np.allclose(r.T@r,np.eye(3),atol=1e-10,rtol=0) or not np.isclose(np.linalg.det(r),1,atol=1e-10,rtol=0):
        raise ValueError('rotation must be orthonormal and right-handed (det=+1)')
    return r


def validate_inertia(inertia):
    """Symmetric PSD tensor satisfying principal-moment triangle inequalities."""
    tensor=_array(inertia,(3,3),'intrinsic inertia [kg m^2]')
    scale=max(float(np.max(np.abs(tensor))),1e-12)
    tol=scale*1e-10
    if not np.allclose(tensor,tensor.T,atol=tol,rtol=0):
        raise ValueError('inertia must be symmetric')
    tensor=(tensor+tensor.T)/2
    principal=np.linalg.eigvalsh(tensor)
    if principal[0]<-tol or principal[2]>principal[0]+principal[1]+tol:
        raise ValueError('inertia is not physically realizable')
    return tensor


@dataclass(frozen=True)
class RigidPart:
    name: str
    mass_kg: float | None
    cg_m: Sequence[float] | None
    own_inertia_kg_m2: Sequence[Sequence[float]] | None
    evidence: str


@dataclass(frozen=True)
class AssemblyProperties:
    mass_kg: float
    cg_m: np.ndarray
    inertia_at_cg_kg_m2: np.ndarray
    evidence: tuple[tuple[str,str],...]


def transform_part(part: RigidPart, rotation, translation_m) -> RigidPart:
    """Rigid transform: centre R*c+t; own tensor R*I*R.T. Unknowns remain None."""
    r=validate_rotation(rotation);t=_array(translation_m,(3,),'translation [m]')
    c=None if part.cg_m is None else (r@_array(part.cg_m,(3,),'cg [m]')+t).tolist()
    inertia=None if part.own_inertia_kg_m2 is None else (r@validate_inertia(part.own_inertia_kg_m2)@r.T).tolist()
    return RigidPart(part.name,part.mass_kg,c,inertia,part.evidence)


def aggregate_parts(parts: Sequence[RigidPart]) -> AssemblyProperties:
    """Strict assembly total. Every part needs mass, CG, own tensor and provenance.

    A zero own tensor is allowed ONLY if explicitly supplied by the caller as a
    point-mass approximation. This method never inserts one for missing values.
    """
    if not parts:raise ValueError('assembly must contain at least one part')
    names=[p.name for p in parts]
    if len(set(names))!=len(names) or any(not n.strip() for n in names):
        raise ValueError('part names must be nonempty and unique')
    missing=[p.name for p in parts if p.mass_kg is None or p.cg_m is None or p.own_inertia_kg_m2 is None]
    if missing:raise IncompleteMassProperties('unknown mass/CG/own inertia: '+', '.join(missing))
    masses=[];centres=[];tensors=[]
    for p in parts:
        mass=float(p.mass_kg)
        if not np.isfinite(mass) or mass<=0:raise ValueError('mass [kg] must be finite and positive')
        if not p.evidence.strip():raise ValueError('mass-property evidence is required')
        masses.append(mass);centres.append(_array(p.cg_m,(3,),'cg [m]'))
        tensors.append(validate_inertia(p.own_inertia_kg_m2))
    mass=float(sum(masses));cg=np.average(centres,axis=0,weights=masses);total=np.zeros((3,3))
    for m,c,tensor in zip(masses,centres,tensors):
        d=c-cg;total+=tensor+m*(np.dot(d,d)*np.eye(3)-np.outer(d,d))
    return AssemblyProperties(mass,cg,validate_inertia(total),tuple((p.name,p.evidence) for p in parts))

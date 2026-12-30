"""Opt-in SI frame bridge, with explicit proper rotation and moment references.

p_target = R_target_from_source * p_source + source_origin_in_target_m.
Names and evidence are declarations, NOT authenticated CAD/dynamics mappings.
No fit, unit conversion, reflection repair, geometry promotion or simulation.
"""
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .rigid_assembly import RigidPart, validate_rotation
from .rigid_assembly_checked import _array, _inertia, _output, aggregate_parts_checked
from .submerged_wrench import submerged_static_wrench


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'Explicit nonempty {name} required')


def _exact(values):
    return [Fraction.from_float(float(x)) for x in values]


def _cross(a, b):
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]


def _result(values, name):
    return np.array([_output(x, name) for x in values])


@dataclass(frozen=True, init=False)
class ExplicitFrameMap:
    """Immutable declared mapping: both frames right-handed, all positions in m.

    Arrays are stored as tuples to prevent accidental mutation after validation.
    No default identity or implicit unit scale; even identity must be supplied.
    """
    source_frame: str
    target_frame: str
    rotation: tuple
    source_origin_in_target_m: tuple
    evidence: str

    def __init__(self, *, source_frame, target_frame, rotation,
                 source_origin_in_target_m, evidence):
        for value, name in ((source_frame, 'source frame'), (target_frame, 'target frame'),
                            (evidence, 'mapping evidence declaration')):
            _text(value, name)
        r = validate_rotation(_array(rotation, (3, 3), 'proper frame rotation'))
        t = _array(source_origin_in_target_m, (3,), 'source origin in target [m]')
        if source_frame == target_frame and (not np.array_equal(r, np.eye(3)) or np.any(t != 0)):
            raise ValueError('Same frame ID cannot declare a nonidentity map')
        object.__setattr__(self, 'source_frame', source_frame)
        object.__setattr__(self, 'target_frame', target_frame)
        object.__setattr__(self, 'rotation', tuple(tuple(float(x) for x in row) for row in r))
        object.__setattr__(self, 'source_origin_in_target_m', tuple(float(x) for x in t))
        object.__setattr__(self, 'evidence', evidence)

    def _rotate_exact(self, values):
        return [sum((Fraction.from_float(r)*v for r, v in zip(row, values)), Fraction(0))
                for row in self.rotation]

    def _point_exact(self, values):
        return [v+t for v, t in zip(self._rotate_exact(values), _exact(self.source_origin_in_target_m))]

    def point(self, source_point_m):
        return _result(self._point_exact(_exact(_array(source_point_m, (3,), 'source point [m]'))), 'target point')

    def vector(self, source_vector):
        return _result(self._rotate_exact(_exact(_array(source_vector, (3,), 'source vector'))), 'target vector')

    def inertia_at_cg(self, source_tensor):
        """Rotate own-CG tensor only: R I R.T, no origin shift of intrinsic inertia."""
        tensor = _inertia(source_tensor)
        rows = [_exact(row) for row in tensor]
        r = [_exact(row) for row in self.rotation]
        rotated = [[sum((r[i][k]*rows[k][l]*r[j][l] for k in range(3) for l in range(3)), Fraction(0))
                    for j in range(3)] for i in range(3)]
        result = np.array([[_output(x, 'target intrinsic inertia') for x in row] for row in rotated])
        _inertia(result)
        return result

    def part(self, source_part):
        if not isinstance(source_part, RigidPart):
            raise ValueError('RigidPart required')
        # Validate every physical field first; never turn unknown into a zero.
        aggregate_parts_checked([source_part])
        return RigidPart(source_part.name, source_part.mass_kg, self.point(source_part.cg_m).tolist(),
                         self.inertia_at_cg(source_part.own_inertia_kg_m2).tolist(), source_part.evidence)

    def wrench(self, source_wrench_n_nm, *, source_reference_m, target_reference_m):
        """Rotate force, shift moment to an explicitly supplied target reference."""
        w = _exact(_array(source_wrench_n_nm, (6,), 'source wrench [N, N*m]'))
        source = _exact(_array(source_reference_m, (3,), 'source moment reference [m]'))
        target = _exact(_array(target_reference_m, (3,), 'target moment reference [m]'))
        force, moment = self._rotate_exact(w[:3]), self._rotate_exact(w[3:])
        lever = [a-b for a, b in zip(self._point_exact(source), target)]
        shift = _cross(lever, force)
        return _result([*force, *(a+b for a, b in zip(moment, shift))], 'target wrench')

    def twist(self, source_twist_m_s_rad_s, *, source_reference_m, target_reference_m):
        """Rigid-body velocity at the target reference; angular velocity is axial."""
        nu = _exact(_array(source_twist_m_s_rad_s, (6,), 'source twist [m/s, rad/s]'))
        source = _exact(_array(source_reference_m, (3,), 'source velocity reference [m]'))
        target = _exact(_array(target_reference_m, (3,), 'target velocity reference [m]'))
        velocity, omega = self._rotate_exact(nu[:3]), self._rotate_exact(nu[3:])
        lever = [a-b for a, b in zip(target, self._point_exact(source))]
        shift = _cross(omega, lever)
        return _result([*(a+b for a, b in zip(velocity, shift)), *omega], 'target twist')


def mapped_assembly_static_load(*, parts_in_source, mapping, cb_in_source_m,
                               displacement_m3, target_reference_m,
                               density_kg_m3, gravity_m_s2, target_to_ned):
    """Connect explicit mass assembly and static-load helpers, not a dynamics run.

    Parts and CB must share the declared source frame. CB/volume must be supplied
    independently; CAD solid sums are never used as displacement. The target
    attitude and moment reference are explicit. All release flags remain false.
    """
    if not isinstance(mapping, ExplicitFrameMap):
        raise ValueError('An explicit reviewed-input frame declaration is required')
    parts = list(parts_in_source)
    source = aggregate_parts_checked(parts)
    target = aggregate_parts_checked([mapping.part(p) for p in parts])
    cb = mapping.point(cb_in_source_m)
    static = submerged_static_wrench(mass_kg=target.mass_kg, cg_m=target.cg_m,
        displacement_m3=displacement_m3, cb_m=cb, reference_m=target_reference_m,
        density_kg_m3=density_kg_m3, gravity_m_s2=gravity_m_s2,
        body_to_ned=target_to_ned, frame_id=mapping.target_frame)
    return dict(source_frame=mapping.source_frame, target_frame=mapping.target_frame,
                mapping_evidence_declaration=mapping.evidence,
                source_mass_kg=source.mass_kg, target_mass_kg=target.mass_kg,
                source_cg_m=source.cg_m.tolist(), target_cg_m=target.cg_m.tolist(),
                target_inertia_at_cg_kg_m2=target.inertia_at_cg_kg_m2.tolist(),
                declared_cb_in_target_m=cb.tolist(), static_load=static,
                frame_mapping_authenticated=False, installed_trim_accepted=False,
                physical_validation=False, engineering_release=False,
                solver_authorized=False, production_ML_authorized=False,
                scope='Explicit SI mapping and algebra only; no CAD-frame identity, evidence authority, real inputs or dynamics acceptance.')

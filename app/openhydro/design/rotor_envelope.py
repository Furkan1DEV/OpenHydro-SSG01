"""Conservative all-angle AABB screening, not a rotor collision certificate.

Only a fixed axis parallel to world x is supported. Rotating a box about that
axis stays within [xmin,xmax] x [oy-R,oy+R] x [oz-R,oz+R]. Box separation is a
lower bound on solid separation. Overlapping boxes say nothing about contact.
No CAD, tolerance, physical installation or moving-part ownership is inferred.
"""
from __future__ import annotations

import math


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite non-Boolean number required')
    return float(value)


def vector(value):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError('Explicit three-coordinate list required')
    return [number(v) for v in value]


def box(value):
    if not isinstance(value, dict) or set(value) != {'min_mm', 'max_mm'}:
        raise ValueError('Explicit min_mm/max_mm AABB required')
    lo, hi = vector(value['min_mm']), vector(value['max_mm'])
    if any(a > b for a, b in zip(lo, hi)):
        raise ValueError('Reversed AABB')
    return lo, hi


def x_axis_envelope(bounds, *, axis_origin_mm, axis_direction):
    """Analytical enclosure for all 360 degrees; not a tight swept surface."""
    origin, direction = vector(axis_origin_mm), vector(axis_direction)
    if direction not in ([1., 0., 0.], [-1., 0., 0.]):
        raise ValueError('Only explicit world-x-parallel unit axes supported')
    lo, hi = box(bounds)
    radial_y = max(abs(lo[1]-origin[1]), abs(hi[1]-origin[1]))
    radial_z = max(abs(lo[2]-origin[2]), abs(hi[2]-origin[2]))
    radius = math.hypot(radial_y, radial_z)
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError('Finite positive radial enclosure required')
    result = dict(min_mm=[lo[0], origin[1]-radius, origin[2]-radius],
                  max_mm=[hi[0], origin[1]+radius, origin[2]+radius])
    box(result)  # Reject overflow even when all caller inputs were finite.
    return dict(bounds_mm=result, radius_AABB_bound_mm=radius,
                angle_domain_deg=[0, 360], envelope_is_exact_swept_geometry=False)


def box_distance(first, second):
    """Euclidean distance between closed boxes; overlap/touch returns zero."""
    alo, ahi = box(first)
    blo, bhi = box(second)
    gaps = [max(0., a-d, c-b) for a,b,c,d in zip(alo,ahi,blo,bhi)]
    distance = math.hypot(*gaps)
    return number(distance)


def screen_inventory(inventory, *, rotor_identity, axis_origin_mm,
                     axis_direction, calculation_allowance_mm):
    """Screen every other visible body as a stationary obstacle candidate.

    Treating all others as stationary is an assumption, not a mechanical parts
    classification. Close bodies may be intended shaft/hub/mating parts; none
    are automatically exempted. Ordinals count visible bodies within each path.
    """
    if not isinstance(rotor_identity, dict) or set(rotor_identity) != {'path', 'visible_ordinal', 'body_name'}:
        raise ValueError('Explicit rotor path/visible ordinal/name required')
    if (type(rotor_identity['visible_ordinal']) is not int or rotor_identity['visible_ordinal'] < 0
            or any(not isinstance(rotor_identity[k], str) or not rotor_identity[k].strip()
                   for k in ('path','body_name'))):
        raise ValueError('Invalid rotor identity')
    allowance = number(calculation_allowance_mm)
    if allowance < 0:
        raise ValueError('Nonnegative calculation allowance required')
    if not isinstance(inventory, dict) or not isinstance(inventory.get('bodies'), list):
        raise ValueError('Explicit CAD body inventory required')
    counters, catalog = {}, []
    for body in inventory['bodies']:
        if type(body.get('visible')) is not bool:
            raise ValueError('Explicit visible Boolean required')
        if not body['visible']:
            continue
        path, name = body.get('path'), body.get('name')
        if any(not isinstance(v, str) or not v.strip() for v in (path,name)):
            raise ValueError('Nonempty body path/name required')
        identity = dict(path=path, visible_ordinal=counters.get(path, 0), body_name=name)
        counters[path] = identity['visible_ordinal'] + 1
        box(body.get('bounds'))
        catalog.append((identity, body['bounds']))
    selected = [bounds for identity,bounds in catalog if identity == rotor_identity]
    if len(selected) != 1 or len(catalog) < 2:
        raise ValueError('One exact rotor and at least one obstacle required')
    envelope = x_axis_envelope(selected[0], axis_origin_mm=axis_origin_mm,
                               axis_direction=axis_direction)
    rows = []
    for identity, bounds in catalog:
        if identity == rotor_identity:
            continue
        distance = box_distance(envelope['bounds_mm'], bounds)
        margin = number(distance - allowance)
        rows.append(dict(**identity, obstacle_bounds_mm=bounds,
            box_separation_lower_bound_mm=distance,
            lower_bound_after_allowance_mm=margin,
            screening_status=('separated_under_declared_assumptions' if margin > 0
                              else 'needs_detailed_motion_and_contact_review'),
            collision_demonstrated=False, physical_clearance_accepted=False))
    separated = sum(r['lower_bound_after_allowance_mm'] > 0 for r in rows)
    return dict(status='ALL_ANGLE_AABB_SCREENING_ONLY', rotor_identity=rotor_identity,
        axis_origin_mm=vector(axis_origin_mm), axis_direction=vector(axis_direction),
        **envelope, calculation_allowance_mm=allowance,
        visible_body_count=len(catalog), obstacle_body_count=len(rows),
        separated_obstacle_count=separated, detailed_review_obstacle_count=len(rows)-separated,
        obstacles=rows, all_other_bodies_assumed_stationary=True,
        axis_is_installed_bearing_verification=False,
        calculation_allowance_is_certified_kernel_accuracy=False,
        floating_point_bounds_are_formally_outward_rounded=False,
        close_boxes_prove_collision=False, moving_group_ownership_verified=False,
        physical_clearance_accepted=False, manufacturing_tolerances_accepted=False,
        geometry_promoted=False, engineering_release=False,
        solver_authorized=False, production_ML_authorized=False, new_solver_runs=0, new_ML_labels=0)

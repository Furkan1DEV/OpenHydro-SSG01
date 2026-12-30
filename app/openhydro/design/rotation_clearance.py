"""Rigid-rotation distance bounds, not tolerances or installed-hardware approval.

For every point at radius <= R, rotation through delta moves it by at most
2 R sin(delta/2). A complete cyclic grid with largest gap h has a nearest
sample within h/2, so unsigned surface distance is bounded below by
min(sample distances) - 2 R sin(h/4). Initial noninterference must be checked
separately: unsigned surface separation alone does not exclude containment.
"""
from __future__ import annotations

import math


def cyclic_rotation_bound(samples, radius_bound_mm, *, calculation_allowance_mm):
    """A posteriori grid bound; incomplete angular domains are not inferred.

    The allowance is caller-supplied engineering bookkeeping, not a certified
    CAD-kernel error. Geometric clearance remains conditional on kernel output,
    a fixed axis, rigid bodies, and an independently checked initial state.
    """
    for name, value in [('radius', radius_bound_mm), ('allowance', calculation_allowance_mm)]:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'Finite nonnegative {name} required')
    if radius_bound_mm <= 0:
        raise ValueError('Positive radius bound required')
    rows = list(samples)
    if len(rows) < 3:
        raise ValueError('At least three distinct cyclic samples required')
    angles = []
    distances = []
    for row in rows:
        a, d = row['angle_deg'], row['distance_mm']
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (a, d)):
            raise ValueError('Finite numeric angle and distance required')
        if not 0 <= a < 360 or d < 0:
            raise ValueError('Angle in [0,360) and nonnegative distance required')
        angles.append(a)
        distances.append(d)
    if len(set(angles)) != len(angles):
        raise ValueError('Duplicate cyclic angle')
    angles.sort()
    gap = max(b-a for a, b in zip(angles, angles[1:] + [angles[0] + 360]))
    if gap > 180:
        raise ValueError('Largest cyclic gap exceeds 180 degrees')
    motion = 2 * radius_bound_mm * math.sin(math.radians(gap) / 4)
    lower = min(distances) - motion
    margin = lower - calculation_allowance_mm
    return dict(sample_count=len(rows), largest_cyclic_gap_deg=gap,
        radius_bound_mm=radius_bound_mm, max_motion_to_nearest_sample_mm=motion,
        minimum_sample_distance_mm=min(distances), geometric_lower_bound_mm=lower,
        calculation_allowance_mm=calculation_allowance_mm,
        lower_bound_after_allowance_mm=margin,
        positive_conditional_surface_bound=margin > 0,
        kernel_error_certified=False, physical_clearance_accepted=False,
        manufacturing_tolerance_accepted=False)

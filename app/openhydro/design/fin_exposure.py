"""Axisymmetric-hull planform exposure diagnostic, not a CAD Boolean repair.

Uses the same CB-referenced fin placement as fin_box_mesh. No force coefficient,
centroid, mass or historical dataset is changed. Thickness/hinge and moving-fin
intersection need separate CAD review before promoting a geometry contract.
"""
from __future__ import annotations

import numpy as np

from .mesh import fin_box_mesh


def fin_planform_exposure(body, fin, *, samples=200):
    if isinstance(samples, bool) or not isinstance(samples, int) or not 20 <= samples <= 1000:
        raise ValueError('samples must be an integer in [20, 1000]')
    corners, _ = fin_box_mesh(fin, body.properties().cb_x_m)
    root0, root1, tip0, tip1 = (.5*(corners[i]+corners[i+4]) for i in range(4))
    s = ((np.arange(samples)+.5)/samples)[:, None, None]
    t = ((np.arange(samples)+.5)/samples)[None, :, None]
    root, tip = (1-t)*root0+t*root1, (1-t)*tip0+t*tip1
    points = (1-s)*root+s*tip
    inside = (points[..., 0] >= 0) & (points[..., 0] <= body.params.L)
    inside &= np.hypot(points[..., 1], points[..., 2]) < body.radius(points[..., 0])
    weight = fin.chord_m*(1-s[..., 0])+fin.tip_chord_m*s[..., 0]
    area_weights = np.broadcast_to(weight, inside.shape)
    fraction = float(np.sum(area_weights[inside])/np.sum(area_weights))
    return dict(samples_per_axis=samples, inside_planform_fraction=fraction,
                exposed_planform_fraction=1-fraction,
                exposed_planform_area_estimate_m2=(1-fraction)*fin.area_m2,
                status='PLANFORM_SAMPLING_ONLY_NOT_CAD_ACCEPTANCE',
                force_model_corrected=False, geometry_promoted=False)

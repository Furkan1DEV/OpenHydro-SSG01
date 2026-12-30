"""Validate saved curve/p-curve samples without certifying continuous error."""
from collections import Counter
import math


def finite(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite non-Boolean number required')
    return float(value)


def integer(value, lower=1):
    if type(value) is not int or value < lower:
        raise ValueError('Integer count/index required')
    return value


def vector(value, size):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError('Vector dimension mismatch')
    return [finite(v) for v in value]


def summarize_shape(shape):
    face_count = integer(shape['face_count'])
    edge_count = integer(shape['unique_edge_count'])
    rows = shape['occurrences']
    if not isinstance(rows, list) or not rows:
        raise ValueError('Boundary occurrences required')
    face_ids, edge_ids, occurrence_ids = set(), set(), set()
    adjacency = Counter()
    maxima = {17: 0., 33: 0., 65: 0.}
    ranked = []
    tolerance_exceedances = 0
    for row in rows:
        fi, ei = integer(row['face_index']), integer(row['edge_index'])
        occurrence = integer(row['face_edge_occurrence'])
        if fi > face_count or ei > edge_count or (fi, occurrence) in occurrence_ids:
            raise ValueError('Occurrence identity/range mismatch')
        occurrence_ids.add((fi, occurrence))
        face_ids.add(fi)
        edge_ids.add(ei)
        adjacency[ei] += 1
        for flag in ('same_parameter_flag', 'same_range_flag'):
            if row[flag] is not True:
                raise ValueError('Equal-parameter comparison requires reader flags')
        if type(row['seam_on_face']) is not bool:
            raise ValueError('Seam flag must be Boolean')
        # This saved diagnostic contains no seams. Do not silently certify
        # both p-curve branches of a future seam using only this implementation.
        if row['seam_on_face']:
            raise ValueError('Seam branch coverage requires separate evidence')
        tol = finite(row['edge_tolerance_mm'])
        if tol <= 0 or finite(row['face_tolerance_mm']) <= 0:
            raise ValueError('Positive metadata tolerance required')
        domain = vector(row['curve_parameter_range'], 2)
        if domain != vector(row['pcurve_parameter_range'], 2) or domain[1] <= domain[0]:
            raise ValueError('Parameter ranges differ or are empty')
        samples = row['samples']
        if not isinstance(samples, list) or len(samples) != 65:
            raise ValueError('65 samples per occurrence required')
        distances = []
        for i, sample in enumerate(samples):
            if type(sample['index']) is not int or sample['index'] != i:
                raise ValueError('Sample index mismatch')
            expected = domain[1] if i == 64 else domain[0] + (domain[1]-domain[0])*i/64
            if finite(sample['parameter']) != expected:
                raise ValueError('Uniform nested parameter sample mismatch')
            vector(sample['uv'], 2)
            a = vector(sample['curve_point_mm'], 3)
            b = vector(sample['surface_point_mm'], 3)
            measured = math.dist(a, b)
            reported = finite(sample['distance_mm'])
            if reported < 0 or not math.isclose(measured, reported, rel_tol=1e-12, abs_tol=1e-14):
                raise ValueError('Saved distance does not match saved coordinates')
            distances.append(measured)
        for count, stride in ((17, 4), (33, 2), (65, 1)):
            maxima[count] = max(maxima[count], max(distances[::stride]))
        maximum = max(distances)
        tolerance_exceedances += int(maximum > tol)
        ranked.append(dict(face_index=fi, edge_index=ei, face_edge_occurrence=occurrence,
                           max_sampled_distance_mm=maximum, edge_tolerance_mm=tol))
    if face_ids != set(range(1, face_count+1)) or edge_ids != set(range(1, edge_count+1)):
        raise ValueError('Not all reported faces/edges covered')
    if any(count != 2 for count in adjacency.values()):
        raise ValueError('Closed two-incidence boundary coverage required')
    for fi in face_ids:
        values = sorted(occ for face, occ in occurrence_ids if face == fi)
        if values != list(range(1, len(values)+1)):
            raise ValueError('Missing face-edge occurrence ordinal')
    ranked.sort(key=lambda row: (-row['max_sampled_distance_mm'], row['face_index'], row['edge_index']))
    return dict(face_count=face_count, unique_edge_count=edge_count, occurrence_count=len(rows),
        sample_count=65*len(rows), all_edges_have_two_occurrences=True,
        nested_sample_maxima_mm={str(k): v for k, v in maxima.items()},
        occurrences_exceeding_own_edge_metadata_tolerance=tolerance_exceedances,
        ranked_occurrences=ranked, certified_continuous_error_bound=False,
        same_parameter_flags_prove_zero_error=False)


def summarize_boundary_probe(raw):
    if raw['status'] != 'SAMPLED_TRANSFERRED_BOUNDARY_CONSISTENCY_NOT_ACCEPTANCE':
        raise ValueError('Incomplete probe')
    for key in ('geometry_repaired', 'geometry_exported', 'strict_STEP_surface_fidelity_accepted',
                'certified_boundary_error_bound', 'native_F3D_read', 'solver_authorized',
                'production_ML_authorized'):
        if raw[key] is not False:
            raise ValueError('Probe cannot authorize acceptance or repair')
    if raw['units'] != 'mm' or raw['source_file_unchanged'] is not True:
        raise ValueError('Units/source guard failed')
    if type(raw['new_ML_labels']) is not int or raw['new_ML_labels'] != 0:
        raise ValueError('No ML labels authorized')
    before = raw['source_shape_tolerances_before_mm']
    after = raw['source_shape_tolerances_after_mm']
    if before != after:
        raise ValueError('Source tolerances changed')
    for kind in ('faces', 'edges', 'vertices'):
        if not isinstance(before[kind], list) or not before[kind]:
            raise ValueError('Source tolerance list required')
        if any(finite(v) <= 0 for v in before[kind]):
            raise ValueError('Positive source tolerance required')
    esc = summarize_shape(raw['ESC'])
    if len(before['faces']) != esc['face_count'] or len(before['edges']) != esc['unique_edge_count']:
        raise ValueError('Source tolerance inventory mismatch')
    box = summarize_shape(raw['analytic_box'])
    if box['face_count'] != 6 or box['unique_edge_count'] != 12 or box['nested_sample_maxima_mm']['65'] > 1e-12:
        raise ValueError('Analytic box control failed')
    return dict(status='SAMPLED_BOUNDARY_DIAGNOSIS_ONLY', ESC=esc, analytic_box=box,
        reader_processing_may_heal=True, native_STEP_fidelity_proved=False,
        certified_continuous_error_bound=False, geometry_repaired=False,
        geometry_promoted=False, solver_authorized=False, production_ML_authorized=False,
        new_solver_runs=0, new_ML_labels=0)

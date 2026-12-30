"""Conservative interpretation of Fusion temporary/persistent Boolean evidence.

No empty result is an exact equivalence certificate. In particular a reported
zero high-accuracy volume must not hide a nonempty body's volume exception.
This module never opens any geometry/solver acceptance gate.
"""
import math


def number(value, *, positive=False):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite non-Boolean number required')
    if value < 0 or (positive and value == 0):
        raise ValueError('Nonnegative/positive diagnostic value required')
    return float(value)


def classify_difference(result):
    """Classify observed output, never infer emptiness from invalid handles."""
    if not isinstance(result, dict):
        raise ValueError('Boolean result object required')
    if result.get('exception') or result.get('returned_success') is not True:
        return 'operation_failed_or_unresolved'
    for key in ('faces', 'edges', 'vertices', 'lumps'):
        if type(result.get(key)) is not int or result[key] < 0:
            return 'operation_failed_or_unresolved'
    if type(result.get('isSolid')) is not bool:
        return 'operation_failed_or_unresolved'
    if any(result.get(key) for key in ('volume_error', 'physical_properties_error')):
        return 'nonempty_volume_unresolved' if result['faces'] else 'operation_failed_or_unresolved'
    if 'volume' not in result:
        return 'operation_failed_or_unresolved'
    volume = number(result['volume'])
    if result['faces'] == 0:
        if (result['edges'] == result['vertices'] == result['lumps'] == 0
                and volume == 0 and result['isSolid'] is False):
            return 'observed_empty_at_kernel_tolerance'
        return 'inconsistent_empty_result'
    if result['lumps'] < 1 or result['isSolid'] is not True:
        return 'nonempty_not_a_measured_solid'
    if volume == 0:
        return 'nonempty_zero_reported_volume_unresolved'
    return 'nonempty_reported_volume_not_certified'


def _identity(record):
    if (not isinstance(record.get('path'), str) or not record['path']
            or type(record.get('ordinal')) is not int or record['ordinal'] < 0):
        raise ValueError('Nonempty path and nonnegative ordinal required')
    return record['path'], record['ordinal']


def summarize_solid_difference(inputs, controls, pairs, persistent):
    selected = [_identity(r) for r in inputs['selected_bodies']]
    if not selected or len(selected) != len(set(selected)):
        raise ValueError('Unique selected identities required')
    identical = controls['identical']
    if (identical['expected_volume_mm3'] != 0 or
            classify_difference(identical['result']) != 'observed_empty_at_kernel_tolerance'):
        raise ValueError('Identical-box empty control failed')
    control_volumes = {}
    for key, expected in [('half_overlap', 500), ('disjoint', 1000)]:
        row = controls[key]
        if (row['expected_volume_mm3'] != expected or
                classify_difference(row['result']) != 'nonempty_reported_volume_not_certified'):
            raise ValueError('Analytic box control failed')
        # This tolerance checks the analytic test fixture, NOT a CAD acceptance.
        measured = number(row['result']['volume'], positive=True)*1000
        if not math.isclose(measured, expected, rel_tol=0, abs_tol=1e-9):
            raise ValueError('Analytic box volume mismatch')
        control_volumes[key] = measured
    seen = set()
    observations = []
    empty_pairs = 0
    for row in pairs:
        identity = _identity(row)
        if identity in seen or identity not in selected:
            raise ValueError('Duplicate/unselected Boolean pair')
        seen.add(identity)
        if row['source_observables_unchanged'] is not True or row['before'] != row['after']:
            raise ValueError('Source observables changed')
        for side in ('native', 'step'):
            body = row['before'][side]
            if body['solid'] is not True:
                raise ValueError('Source is not a solid')
            number(body['very_high_volume_mm3'], positive=True)
        operations = row['operations']
        self_controls = {key: classify_difference(operations[key]) for key in ('native_self','step_self')}
        directions = {key: classify_difference(operations[key]) for key in ('native_minus_step','step_minus_native')}
        self_ok = all(v == 'observed_empty_at_kernel_tolerance' for v in self_controls.values())
        both_empty = self_ok and all(v == 'observed_empty_at_kernel_tolerance' for v in directions.values())
        empty_pairs += int(both_empty)
        observations.append(dict(path=identity[0], ordinal=identity[1], self_controls=self_controls,
            directions=directions, self_controls_observed_empty=self_ok,
            bidirectional_observed_empty=both_empty))
    if seen != set(selected):
        raise ValueError('Missing selected pair results')
    rechecks = {r['name']: r for r in persistent['cases']}
    if len(rechecks) != len(persistent['cases']):
        raise ValueError('Duplicate persistent recheck')
    for name, expected in [('analytic_half_overlap', 500), ('analytic_disjoint', 1000)]:
        r = rechecks[name]
        if r.get('exception') or r['returned_success'] is not True or r['source_observables_unchanged'] is not True:
            raise ValueError('Persistent analytic control failed')
        body = r['persistent_result']
        if body['isTemporary'] is not False or body['isValid'] is not True or body['isSolid'] is not True:
            raise ValueError('Analytic persistent solid missing')
        volume = number(body['very_high_volume_mm3'], positive=True)
        if not math.isclose(volume, expected, rel_tol=0, abs_tol=1e-9):
            raise ValueError('Persistent analytic volume mismatch')
    esc = rechecks['ESC_STEP_minus_native']
    if esc['source_observables_unchanged'] is not True:
        raise ValueError('ESC source observables changed')
    body = esc['persistent_result']
    # Attach success only for classification. The high-accuracy zero cannot
    # overrule volume_error, which has priority over any numeric value.
    esc_class = classify_difference(dict(body, returned_success=esc.get('returned_success'),
                                         exception=esc.get('exception')))
    bbox = body['bounds_mm']
    if any(not isinstance(bbox[k], list) or len(bbox[k]) != 3 for k in ('min_mm','max_mm')):
        raise ValueError('Three-dimensional residual bounds required')
    sizes = []
    for low, high in zip(bbox['min_mm'], bbox['max_mm']):
        if type(low) not in (int,float) or type(high) not in (int,float) or not math.isfinite(low+high) or high < low:
            raise ValueError('Invalid residual bounds')
        sizes.append(high-low)
    return dict(selected_pair_count=len(seen),bidirectional_observed_empty_pairs=empty_pairs,
        other_or_unresolved_pairs=len(seen)-empty_pairs,observations=observations,
        analytic_control_volume_mm3=control_volumes,
        ESC_persistent_residual=dict(classification=esc_class,faces=body['faces'],lumps=body['lumps'],
            bounds_size_mm=sizes,volume_error=body.get('volume_error'),
            reported_very_high_volume_mm3=body.get('very_high_volume_mm3'),
            reported_very_high_zero_is_accepted_volume=False),
        same_kernel_diagnostic_only=True,observed_empty_is_exact_equivalence=False,
        temporary_isValid_is_shape_quality_gate=False,
        temporary_physical_properties_zeros_are_trusted=False,
        semantic_mapping_certified=False,continuous_surface_error_bound_certified=False,
        strict_STEP_surface_fidelity_accepted=False,kernel_error_certified=False,
        geometry_promoted=False,solver_authorized=False,production_ML_authorized=False,
        physical_validation=False,new_ML_labels=0)

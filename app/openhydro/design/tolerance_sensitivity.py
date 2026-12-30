"""Interpret tolerance-metadata probes without accepting altered geometry.

A transition between sampled metadata values is NOT a measured critical
tolerance, shape error bound, or legitimate manufacturing/CFD acceptance rule.
"""
import math


def positive(value):
    if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
        raise ValueError('Positive finite non-Boolean metric required')
    return float(value)


def boolean(value):
    if type(value) is not bool:raise ValueError('Boolean validity required')
    return value


def checks(record):
    results=[]
    for name,exact in [('standard',False),('exact',True)]:
        row=record[name]
        if row['exact_method_requested'] is not exact:
            raise ValueError('Check method inconsistent')
        if row['exact_check_is_surface_fidelity_certificate'] is not False:
            raise ValueError('Exact BRepCheck is not surface fidelity')
        valid=boolean(row['valid'])
        if not isinstance(row['invalid_entities'],list):raise ValueError('Entity issue list required')
        if valid and row['invalid_entities']:raise ValueError('Valid check has invalid entities')
        results.append(valid)
    return tuple(results)


def summarize_tolerance_probe(raw):
    if raw['status']!='TOLERANCE_METADATA_SENSITIVITY_ONLY_NOT_REPAIR':
        raise ValueError('Incomplete sensitivity run')
    for key in ('source_tolerances_unchanged','source_file_unchanged'):
        if raw[key] is not True:raise ValueError('Source mutation detected')
    for key in ('geometry_repaired','geometry_exported','strict_STEP_surface_fidelity_accepted',
                'kernel_error_certified','solver_authorized','production_ML_authorized'):
        if raw[key] is not False:raise ValueError('Probe cannot authorize repair/export/release')
    if type(raw['new_ML_labels']) is not int or raw['new_ML_labels']!=0:
        raise ValueError('No labels authorized')
    initial=checks(raw['original'])
    original_max={key:max(positive(v) for v in raw['original']['tolerances_mm'][key])
                  for key in ('faces','edges','vertices')}
    trials=raw['trials']
    if not isinstance(trials,list) or len(trials)<2:raise ValueError('At least two trials required')
    ordered=[];seen=set();pass_both=[];fail_both=[];disagreements=[]
    for trial in trials:
        requested=positive(trial['requested_tolerance_mm'])
        if requested in seen:raise ValueError('Duplicate requested tolerance')
        if ordered and requested<=ordered[-1]:raise ValueError('Trials must be strictly ordered')
        seen.add(requested);ordered.append(requested)
        if trial['source_tolerance_metadata_unchanged'] is not True:
            raise ValueError('Trial mutated source tolerances')
        for kind in ('faces','edges','vertices'):
            values=trial['actual_tolerances_mm'][kind]
            if not isinstance(values,list) or not values:raise ValueError('Actual tolerances required')
            for value in values:
                if positive(value)!=requested:raise ValueError('Forced metadata did not match request')
        standard,exact=checks(trial)
        if standard and exact:pass_both.append(requested)
        elif not standard and not exact:fail_both.append(requested)
        else:disagreements.append(requested)
    control=raw['analytic_box_control']
    if checks(control)!=(True,True):raise ValueError('Analytic box control failed')
    dims=control['dimensions_mm']
    if not isinstance(dims,list) or len(dims)!=3:raise ValueError('3D box dimensions required')
    product=math.prod(positive(v) for v in dims)
    if not math.isclose(positive(control['volume_mm3']),product,rel_tol=1e-12,abs_tol=1e-9):
        raise ValueError('Analytic box volume mismatch')
    return dict(trial_count=len(trials),original_standard_valid=initial[0],original_exact_valid=initial[1],
        original_max_tolerances_mm=original_max,
        both_checks_invalid_at_mm=fail_both,both_checks_valid_at_mm=pass_both,
        check_disagreement_at_mm=disagreements,
        validity_changed_across_metadata_trials=bool(pass_both and fail_both),
        largest_sampled_both_invalid_tolerance_mm=max(fail_both) if fail_both else None,
        smallest_sampled_both_valid_tolerance_mm=min(pass_both) if pass_both else None,
        sampled_transition_is_certified_threshold=False,
        tolerance_metadata_change_is_geometry_repair=False,
        exact_check_is_surface_fidelity_certificate=False,
        source_file_and_tolerances_unchanged=True,
        geometry_repaired=False,geometry_exported=False,
        strict_STEP_surface_fidelity_accepted=False,kernel_error_certified=False,
        geometry_promoted=False,solver_authorized=False,production_ML_authorized=False,
        physical_validation=False,new_solver_runs=0,new_ML_labels=0)

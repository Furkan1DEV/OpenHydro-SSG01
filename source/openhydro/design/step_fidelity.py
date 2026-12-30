"""Fail-closed STEP diagnostic summaries; finite samples never certify fidelity.

Property integration accuracy is not a geometric export tolerance. Unsigned
vertex-to-vertex distance is topology/seam-sensitive, not surface Hausdorff.
No acceptance limit is inferred from these observations.
"""
import math


def finite(value, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int,float)) or not math.isfinite(value):
        raise ValueError('Finite numeric diagnostic metric required')
    if positive and value <= 0:
        raise ValueError('Positive metric required')
    return float(value)


def summarize_step_diagnostics(metrics, samples):
    rows = metrics['rows']
    if not isinstance(rows, list) or not rows:
        raise ValueError('Nonempty body measurements required')
    seen = set()
    totals = {level:{'native':0.0,'step':0.0} for level in ('default','high','very_high')}
    largest_default = 0.0
    largest_very_high = 0.0
    maximum_bounds = 0.0
    topology_changes = []
    for row in rows:
        key = (row['path'], row['ordinal'])
        if key in seen:
            raise ValueError('Duplicate body diagnostic identity')
        seen.add(key)
        maximum_bounds = max(maximum_bounds, finite(row['max_bounds_difference_mm']))
        if row['max_bounds_difference_mm'] < 0:
            raise ValueError('Negative bounds difference')
        for level in totals:
            for side in ('native','step'):
                totals[level][side] += finite(row[side][level+'_volume_mm3'], positive=True)
        for side in ('native','step'):
            d = row[side]
            for count in ('faces','edges','vertices','lumps'):
                if type(d[count]) is not int or d[count] < 0:
                    raise ValueError('Nonnegative integer topology counts required')
            if type(d['solid']) is not bool:
                raise ValueError('Boolean solid flag required')
        computed_topology = all(row['native'][k]==row['step'][k] for k in ('solid','lumps','faces','edges','vertices'))
        if row['topology_counts_match'] is not computed_topology:
            raise ValueError('Inconsistent topology summary')
        if not computed_topology:
            topology_changes.append(dict(path=key[0],ordinal=key[1],
                native={k:row['native'][k] for k in ('faces','edges','vertices')},
                step={k:row['step'][k] for k in ('faces','edges','vertices')}))
        for label in ('default','very_high'):
            relative = abs(row['step'][label+'_volume_mm3']-row['native'][label+'_volume_mm3'])/row['native'][label+'_volume_mm3']
            if label=='default':largest_default=max(largest_default,relative)
            else:largest_very_high=max(largest_very_high,relative)
    for level, value in totals.items():
        finite(value['native'], positive=True)
        finite(value['step'], positive=True)
        value['signed_delta_mm3'] = value['step']-value['native']
        value['relative_aggregate_difference'] = abs(value['signed_delta_mm3'])/value['native']
        # Historical screening rule is reproduced, not relaxed or promoted.
        value['historical_1e_minus7_aggregate_screen_passes'] = value['relative_aggregate_difference'] < 1e-7
    point_rows = samples['samples']
    selected = {(r['path'],r['ordinal']) for r in samples['selected_bodies']}
    if not point_rows or not selected or not selected <= seen:
        raise ValueError('Samples must identify measured body pairs')
    maxima = {}
    directions = {}
    for point in point_rows:
        key = (point['path'],point['ordinal'])
        if key not in selected or point['direction'] not in ('native_to_STEP','STEP_to_native'):
            raise ValueError('Unknown selected body/direction')
        xyz = point['source_point_mm']
        if not isinstance(xyz,list) or len(xyz)!=3:
            raise ValueError('Three source-point coordinates required')
        for v in xyz:finite(v)
        d=finite(point['opposite_BRep_distance_mm'])
        if d<0:raise ValueError('Negative point/BRep distance')
        maxima[key]=max(maxima.get(key,0),d)
        directions.setdefault(key,set()).add(point['direction'])
    if set(directions)!=selected or any(v!={'native_to_STEP','STEP_to_native'} for v in directions.values()):
        raise ValueError('Every selected body needs both sample directions')
    return dict(visible_body_count=len(rows),component_group_count=len({r['path'] for r in rows}),
        volume_integrations=totals,volume_sum_is_union_or_displacement=False,
        max_bounds_difference_mm=maximum_bounds,
        maximum_individual_relative_volume_difference=dict(default=largest_default,very_high=largest_very_high),
        topology_change_count=len(topology_changes),topology_changes=topology_changes,
        sampled_body_count=len(selected),sample_count=len(point_rows),
        max_sampled_point_to_BRep_distance_mm=max(maxima.values()),
        per_body_sample_maxima=[dict(path=k[0],ordinal=k[1],max_mm=v) for k,v in sorted(maxima.items())],
        finite_samples_are_Hausdorff_bound=False,
        integration_accuracy_is_export_tolerance=False,
        ordinal_mapping_semantically_certified=False,
        strict_STEP_surface_fidelity_accepted=False,geometry_promoted=False,
        solver_authorized=False,production_ML_authorized=False,new_ML_labels=0)

"""Body-level external-flow scope intake; never geometry/mesh/solver approval.

Architecture labels are hints, not exclusion decisions. A source hash proves
identity, not the correctness of a reviewer or of a proposed CFD abstraction.
This inventory does not replace face-level boundary extraction/verification.
"""
from __future__ import annotations

from collections import Counter
import re

from openhydro.design.physical_inventory import checked_source

SCHEMA = 'ssg01.external_flow_scope.v1'
PURPOSE = 'external_flow_candidate'
ROLES = ('include_boundary_candidate', 'exclude_internal_candidate', 'needs_review')


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + ': nonempty text required')
    return value


def flag(value, name):
    if type(value) is not bool:
        raise ValueError(name + ': explicit Boolean required')
    return value


def body_catalog(inventory):
    """Ordinals are within the visible bodies of a path, never semantic IDs."""
    counters = Counter()
    result = []
    for body in inventory['bodies']:
        visible = flag(body['visible'], 'visible')
        if not visible:
            continue
        path = text(body['path'], 'path')
        ordinal = counters[path]
        counters[path] += 1
        result.append(dict(path=path, visible_ordinal=ordinal, body_name=text(body['name'], 'body name')))
    if not result:
        raise ValueError('Nonempty visible geometry required')
    return result


def geometry_identity(value):
    if not isinstance(value, dict) or set(value) != {'candidate', 'artifact'}:
        raise ValueError('Candidate and exact artifact identity required')
    text(value['candidate'], 'candidate')
    source = value['artifact']
    if not isinstance(source, dict) or set(source) != {'path', 'sha256', 'locator'}:
        raise ValueError('Explicit artifact source required')
    for key in ('path', 'locator'):
        text(source[key], key)
    if not isinstance(source['sha256'], str) or re.fullmatch('[a-f0-9]{64}', source['sha256']) is None:
        raise ValueError('Artifact SHA-256 required')


def evaluate_scope(data, inventory, *, expected_geometry, source_root):
    """Validate declarations and collect omissions, without authorizing actions.

    Bad identities/types/coverage raise; unknown/review-needed inputs block.
    Even complete declarations need downstream surface, topology, deviation,
    wall, mesh, solver and independent engineering review.
    """
    if data.get('schema') != SCHEMA or data.get('purpose') != PURPOSE:
        raise ValueError('Explicit external-flow scope schema/purpose required')
    geometry_identity(expected_geometry)
    geometry_identity(data.get('geometry'))
    if data['geometry'] != expected_geometry:
        raise ValueError('Scope belongs to a different geometry candidate/artifact')
    checked_source(expected_geometry['artifact'], source_root)
    expected = {(r['path'],r['visible_ordinal']):r for r in body_catalog(inventory)}
    rows = data.get('bodies')
    if not isinstance(rows,list) or not rows:
        raise ValueError('Nonempty body decisions required')
    blocked = []
    bindings = 1
    policy = data.get('policy_source')
    if policy is None:
        blocked.append(dict(body=None, missing=['predeclared_purpose_and_surface_deviation_policy']))
    else:
        checked_source(policy, source_root)
        bindings += 1
    scope_reviewed = flag(data.get('scope_reviewed'), 'scope_reviewed')
    if not scope_reviewed:
        blocked.append(dict(body=None, missing=['reviewed_complete_external_flow_scope']))
    seen = set()
    roles = Counter()
    architectures = Counter()
    for row in rows:
        path = text(row.get('path'), 'path')
        ordinal = row.get('visible_ordinal')
        if type(ordinal) is not int or ordinal < 0:
            raise ValueError('Nonnegative visible-body ordinal required')
        key = path, ordinal
        if key not in expected or key in seen:
            raise ValueError('Unknown or duplicate body decision')
        seen.add(key)
        if row.get('body_name') != expected[key]['body_name']:
            raise ValueError('Body name/ordinal inventory mismatch')
        label = row.get('architecture_hint')
        if label is not None:
            text(label, 'architecture hint')
            architectures[label] += 1
        role = row.get('role')
        if role not in ROLES:
            raise ValueError('Unknown explicit scope role')
        roles[role] += 1
        reviewed = flag(row.get('decision_reviewed'), 'decision_reviewed')
        rationale = row.get('rationale')
        if rationale is not None:
            text(rationale, 'rationale')
        sources = row.get('sources')
        if not isinstance(sources,list):
            raise ValueError('Explicit source list required')
        for source in sources:
            checked_source(source, source_root)
            bindings += 1
        # Validate optional evidence even for unresolved rows; never silently
        # retain a corrupt source merely because another input is missing.
        isolation = row.get('isolation_boundary_source')
        if isolation is not None:
            checked_source(isolation, source_root)
            bindings += 1
        missing = []
        if role == 'needs_review': missing.append('explicit_include_or_exclude_decision')
        if not reviewed: missing.append('decision_reviewed')
        if rationale is None: missing.append('purpose_specific_rationale')
        if not sources: missing.append('decision_source')
        if role == 'exclude_internal_candidate' and isolation is None:
            missing.append('reviewed_fluid_domain_isolation_boundary_source')
        if missing:
            blocked.append(dict(body=dict(path=path,visible_ordinal=ordinal),missing=missing))
    if seen != set(expected):
        raise ValueError('Every visible body needs exactly one scope decision')
    return dict(status='BODY_SCOPE_DECLARATIONS_ONLY', candidate=expected_geometry['candidate'],
        artifact_sha256=expected_geometry['artifact']['sha256'],
        visible_body_count=len(expected), visible_group_count=len({p for p,_ in expected}),
        role_counts=dict(roles), architecture_hint_counts=dict(architectures),
        declarations_complete=not blocked, blockers=blocked, verified_source_bindings=bindings,
        architecture_hints_are_exclusion_authority=False,
        body_scope_is_face_boundary_certificate=False,
        policy_source_hash_is_predeclaration_time_certificate=False,
        review_flags_are_verified_human_signatures=False,
        geometry_promoted=False, geometry_fidelity_accepted=False,
        extracted_surface_accepted=False, mesh_authorized=False, solver_authorized=False,
        production_ML_authorized=False, physical_validation=False,
        new_solver_runs=0,new_ML_labels=0)

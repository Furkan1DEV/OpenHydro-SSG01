"""Offline numerical checks. Never launches a solver or authorizes CFD/ML.

The equal-ratio Richardson check is deliberately restricted to monotone,
asymptotic-looking triples. It does not manufacture p/GCI for oscillatory data.
"""
from __future__ import annotations

import math


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name}: finite positive SI value required')
    return float(value)


def wall_spacing(speed_mps, *, length_m=.87, rho=998.2, mu=.001003, target_yplus=1.):
    """ITTC-57 estimate, not computed wall stress or an achieved y+ result."""
    u, length, density, viscosity, yp = (
        _positive(v, n) for v, n in ((speed_mps, 'speed'), (length_m, 'length'),
                                    (rho, 'rho'), (mu, 'mu'), (target_yplus, 'yplus')))
    re = density * u * length / viscosity
    if re <= 1e4:
        raise ValueError('Outside this preliminary ITTC spacing estimate domain')
    cf = .075 / (math.log10(re) - 2.)**2
    utau = u * math.sqrt(cf / 2.)
    center = yp * (viscosity / density) / utau
    return dict(reynolds=re, cf_ittc57=cf, friction_velocity_mps=utau,
                first_cell_center_m=center, first_prism_full_height_estimate_m=2*center,
                achieved_yplus=False)


def equal_ratio_gci(*, fine, medium, coarse, refinement_ratio, safety_factor=1.25):
    """Three-grid equal-spacing-ratio Richardson estimate for a scalar QoI.

    Caller must establish same geometry/physics/domain, accepted individual
    solutions and systematic refinement. Cell counts alone cannot prove this.
    Results are relative fractions, not percentages. No acceptance inferred.
    """
    values = (fine, medium, coarse)
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('Three finite scalar quantities required')
    r = _positive(refinement_ratio, 'refinement_ratio')
    fs = _positive(safety_factor, 'safety_factor')
    if r <= 1 or fs < 1.25:
        raise ValueError('r > 1 and safety factor >= 1.25 required')
    e21, e32 = medium-fine, coarse-medium
    if e21*e32 <= 0 or abs(e32) <= abs(e21) or fine == 0 or medium == 0:
        raise ValueError('Need nonzero monotone contracting differences; no valid GCI inferred')
    p = math.log(abs(e32/e21))/math.log(r)
    rp = r**p
    extrapolated = fine - e21/(rp-1.)
    return dict(observed_order=p, extrapolated=extrapolated,
                gci_fine_relative=fs*abs(e21/fine)/(rp-1.),
                gci_medium_relative=fs*abs(e32/medium)/(rp-1.),
                refinement_ratio=r, safety_factor=fs,
                same_geometry_and_systematic_refinement_verified=False,
                accepted_CFD=False, experimental_validation=False)


def screen_fluent_run(record):
    """Conservative intake of explicit postprocessed metrics, not a log parser.

    Proposed strict review screen (0.5% force variation/drift); does not modify
    the frozen historical contract. No blanket aspect-ratio cap is imposed on
    well-aligned boundary-layer cells. Missing provenance means incomplete.
    """
    limits = {
        'residual_continuity': (0., 1e-4), 'residual_u': (0., 1e-4),
        'residual_v': (0., 1e-4), 'residual_w': (0., 1e-4),
        'residual_k': (0., 1e-4), 'residual_omega': (0., 1e-4),
        'mass_imbalance_fraction': (0., .001),
        'force_drift_fraction': (0., .005), 'force_peak_to_peak_fraction': (0., .005),
        'min_orthogonal_quality': (.15, 1.), 'max_skewness': (0., .85),
        'negative_volume_cells': (0., 0.), 'force_window_iterations': (200., float('inf')),
    }
    flags = ('geometry_identity_checked', 'force_wall_membership_checked',
             'wall_treatment_distribution_checked', 'layer_coverage_checked',
             'case_data_pair_checked', 'reference_values_checked')
    missing = [name for name in (*limits, *flags) if name not in record]
    checks = {}
    for name, (lo, hi) in limits.items():
        if name in record:
            value = record[name]
            checks[name] = (not isinstance(value, bool) and isinstance(value, (int, float))
                            and math.isfinite(value) and lo <= value <= hi)
            if name in ('negative_volume_cells', 'force_window_iterations'):
                checks[name] = checks[name] and int(value) == value
    for name in flags:
        if name in record:
            checks[name] = record[name] is True
    return dict(status='INCOMPLETE' if missing else 'NUMERICAL_SCREEN_PASS' if all(checks.values()) else 'REJECTED',
                checks=checks, missing=missing, accepted_CFD=False,
                production_ML_authorized=False, independent_mesh_domain_study_required=True)

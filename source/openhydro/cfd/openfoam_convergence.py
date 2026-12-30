"""Evidence-based convergence summary for steady OpenFOAM runs.

The SIMPLE iteration gate uses the initial residual of each equation solve,
not the final residual of the inner linear solve. Force and continuity checks
are reported separately. Passing this module is single-grid numerical
convergence only; it does not establish mesh quality, grid independence, or
physical validation.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

_RESIDUAL_RE = re.compile(
    r"Solving for ([A-Za-z0-9_]+), Initial residual = ([^,]+), "
    r"Final residual = ([^,\s]+)"
)
_CONTINUITY_RE = re.compile(
    r"time step continuity errors\s*:\s*sum local = ([^,]+), "
    r"global = ([^,]+), cumulative = ([^\s]+)"
)
_REQUIRED_SIMPLE_FIELDS = ("Ux", "Uy", "Uz", "p", "k", "omega")


def parse_residual_history(log_text: str) -> dict[str, list[dict[str, float]]]:
    """Return every equation's initial and final residual in log order."""
    history: dict[str, list[dict[str, float]]] = {}
    for match in _RESIDUAL_RE.finditer(log_text):
        field = match.group(1)
        history.setdefault(field, []).append({
            "initial": float(match.group(2)),
            "final": float(match.group(3)),
        })
    return history


def _window_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "max": None, "latest": None}
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "max": float(np.max(values)),
        "latest": float(values[-1]),
    }


def summarize_openfoam_run(
    coefficient_path: Path,
    log_path: Path,
    *,
    residual_threshold: float = 1e-4,
    residual_window: int = 3,
    coefficient_window: int = 100,
) -> dict:
    """Assess equation residuals, continuity and force-coefficient stability."""
    rows: list[list[float]] = []
    for line in coefficient_path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            values = [float(item) for item in line.split()]
        except ValueError:
            continue
        if len(values) >= 8 and all(math.isfinite(value) for value in values[:8]):
            rows.append(values)
    if not rows:
        raise ValueError(f"No force coefficient records found: {coefficient_path}")

    coeff = np.asarray(rows, dtype=float)
    window = coeff[-coefficient_window:]
    force: dict[str, dict[str, float | None]] = {}
    for index, name in ((1, "Cd"), (4, "Cl"), (7, "CmPitch")):
        values = window[:, index]
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else float("inf")
        force[name] = {
            "mean_last_window": mean,
            "std_last_window": std,
            "cv_percent": abs(std / mean * 100.0) if abs(mean) > 1e-10 else None,
            "range_percent": float(np.ptp(values) / abs(mean) * 100.0)
            if abs(mean) > 1e-10 else None,
        }

    log = log_path.read_text(errors="replace")
    history = parse_residual_history(log)
    residuals_initial: dict[str, dict] = {}
    residuals_final: dict[str, dict] = {}
    residual_field_checks: dict[str, bool] = {}
    for field, samples in history.items():
        initial = [sample["initial"] for sample in samples]
        final = [sample["final"] for sample in samples]
        tail = initial[-residual_window:]
        valid = all(math.isfinite(value) and value >= 0.0 for value in tail)
        passed = bool(
            len(tail) == residual_window and valid
            and all(value <= residual_threshold for value in tail)
        )
        residual_field_checks[field] = passed
        residuals_initial[field] = {
            "last_window": _window_stats(tail),
            "threshold": residual_threshold,
            "required_consecutive_iterations": residual_window,
            "pass": passed,
        }
        residuals_final[field] = {
            "latest": final[-1],
            "last_window_max": float(max(final[-residual_window:])),
        }
    missing_residual_fields = sorted(
        set(_REQUIRED_SIMPLE_FIELDS).difference(history)
    )
    residual_ok = bool(
        not missing_residual_fields
        and all(residual_field_checks.get(field, False)
                for field in _REQUIRED_SIMPLE_FIELDS)
    )

    continuity = [abs(float(match.group(2))) for match in _CONTINUITY_RE.finditer(log)]
    continuity_tail = continuity[-residual_window:]
    continuity_ok = bool(
        len(continuity_tail) == residual_window
        and all(math.isfinite(value) and value <= 1e-4 for value in continuity_tail)
    )

    force_ok = bool(
        force["Cd"]["cv_percent"] is not None
        and force["Cd"]["cv_percent"] <= 0.5
        and force["Cl"]["std_last_window"] <= 1e-4
        and force["CmPitch"]["std_last_window"] <= 1e-4
    )
    field_bounds: dict[str, dict] = {}
    for name in ("k", "omega"):
        matches = re.findall(
            rf"bounding {name}, min:\s*([^\s]+)\s+max:\s*([^\s]+)\s+average:\s*([^\s]+)",
            log,
        )
        values = [tuple(float(value) for value in match) for match in matches]
        field_bounds[name] = {
            "bounding_events": len(values),
            "minimum_seen": min((item[0] for item in values), default=None),
            "maximum_seen": max((item[1] for item in values), default=None),
            "negative_minimum_events": sum(item[0] < 0.0 for item in values),
        }
    turbulence_bounded = all(
        field_bounds[name]["bounding_events"] > 0
        and field_bounds[name]["negative_minimum_events"] == 0
        for name in ("k", "omega")
    )
    solver_completed = bool(re.search(r"^\s*End\s*$", log, re.MULTILINE))
    converged = bool(
        solver_completed and residual_ok and continuity_ok and force_ok
        and turbulence_bounded
    )
    return {
        "iterations_with_coefficients": len(rows),
        "window_size": len(window),
        "solver_completed": solver_completed,
        "residuals_initial": residuals_initial,
        "residuals_final_diagnostic_only": residuals_final,
        "required_residual_fields": list(_REQUIRED_SIMPLE_FIELDS),
        "missing_residual_fields": missing_residual_fields,
        "residual_gate": {
            "metric": "Initial residual of each equation solve",
            "threshold": residual_threshold,
            "required_consecutive_iterations": residual_window,
        },
        "continuity_global_last_window": _window_stats(continuity_tail),
        "continuity_threshold": 1e-4,
        "force_stability_thresholds": {
            "Cd_cv_percent": 0.5,
            "Cl_absolute_std": 1e-4,
            "CmPitch_absolute_std": 1e-4,
        },
        "force_statistics": force,
        "turbulence_field_bounding_diagnostics": field_bounds,
        "turbulence_fields_bounded": turbulence_bounded,
        "force_stable": force_ok,
        "residuals_pass": residual_ok,
        "continuity_pass": continuity_ok,
        "converged_on_this_grid": converged,
        "mesh_quality_accepted": False,
        "grid_independence": False,
        "experimental_validation": False,
        "eligible_for_training": False,
    }


def summarize_files(coefficient_path: Path, log_path: Path, output_path: Path) -> dict:
    result = summarize_openfoam_run(coefficient_path, log_path)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

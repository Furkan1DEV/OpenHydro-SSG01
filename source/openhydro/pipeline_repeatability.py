"""Re-audit independently executed native channel runs and compare their fields."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from openhydro.solver_adapter import ADAPTERS, CASE, ROOT, VAL, safe_id, sha


def compare_fields(first: dict, second: dict, solver: str, limits: dict) -> dict:
    for key in ("case_id", "config_source_sha256", "input_sha256", "git_commit"):
        if not first.get(key) or first[key] != second.get(key):
            raise ValueError("input identity mismatch: " + key)
    for receipt in (first, second):
        if receipt.get("status") != "accepted" or receipt.get("exit_code") != 0 or receipt.get("smoke") is not False:
            raise ValueError("native run not accepted")
    profile, pressure = {
        "openfoam": ("profile_Ux_m_s", "pressure_gradient_computed_pa_m"),
        "su2": ("velocity_profile_m_s", "pressure_gradient_pa_m"),
    }[solver]
    a, b = first["result"], second["result"]
    x, y = a[profile], b[profile]
    p, q = float(a[pressure]), float(b[pressure])
    ref = float(a["pressure_gradient_analytical_pa_m"])
    if not x or len(x) != len(y) or not all(math.isfinite(v) for v in [*x, *y, p, q, ref]):
        raise ValueError("invalid field values")
    norm = math.fsum(v*v for v in x)
    if norm <= 0 or ref <= 0 or ref != float(b["pressure_gradient_analytical_pa_m"]):
        raise ValueError("invalid reference")
    u = math.sqrt(math.fsum((v-w)**2 for v,w in zip(x,y)) / norm)
    d = abs(p-q)/ref
    return {"accepted": u <= limits["profile_relative_l2_max"] and d <= limits["pressure_gradient_relative_difference_max"],
            "profile_relative_l2_difference": u, "pressure_gradient_relative_difference": d}


def audit_pair(first_id: str, second_id: str) -> dict:
    if safe_id(first_id) == safe_id(second_id):
        raise ValueError("independent runs required")
    limits = json.loads(CASE.read_text(encoding="utf-8"))["repeatability"]
    report = {"scope": "same-platform analytical channel repeatability only", "accepted": False,
              "case_sha256": sha(CASE), "limits": limits, "solvers": {}}
    for solver in ("openfoam", "su2"):
        receipts, hashes = [], {}
        for run_id in (first_id, second_id):
            folder = VAL.resolve()/("mcp_"+solver+"_"+run_id)
            path = folder/"manifest.json"
            if folder.resolve() != folder or path.is_symlink():
                raise ValueError("linked checkpoint")
            digest = sha(path)
            record = json.loads(path.read_text(encoding="utf-8"))
            if ADAPTERS[solver].assess(folder, CASE, False, record.get("exit_code"))["accepted"] is not True:
                raise ValueError("independent native audit rejected")
            if digest != sha(path):
                raise ValueError("manifest changed")
            receipts.append(record)
            hashes[path.relative_to(ROOT).as_posix()] = digest
        result = compare_fields(*receipts, solver, limits)
        result["manifest_sha256"] = hashes
        report["solvers"][solver] = result
    report["accepted"] = all(x["accepted"] for x in report["solvers"].values())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--report-id", required=True)
    args = parser.parse_args()
    out = VAL.resolve()/("pipeline_repeatability_"+safe_id(args.report_id)+".json")
    report = audit_pair(args.first, args.second)
    with out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report, allow_nan=False))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

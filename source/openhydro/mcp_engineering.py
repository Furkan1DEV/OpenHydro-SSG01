"""Real, bounded MCP entry points for the independently checked Poiseuille case.

No generic shell, arbitrary paths, implicit simulation approval or synthetic
solver fallbacks. All run IDs are ASCII-only and rooted in data/validation.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
from typing import Any, Literal, NotRequired, TypedDict

from fastmcp import FastMCP

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "data" / "validation"
CFG = ROOT / "benchmarks" / "laminar_channel" / "config.json"
PYTHON = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
RUN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,46}\Z")
CONTRACT_VERSION = "1.1.0"


class CaseInspection(TypedDict):
    contract_version: str
    status: str
    case_id: str
    case_sha256: str
    geometry: dict[str, Any]
    fluid: dict[str, Any]
    flow: dict[str, Any]
    analytical_gradient_pa_m: float
    preflight: dict[str, bool]
    source_sha256: dict[str, str]
    scope: str


class SolverExecution(TypedDict):
    solver: Literal["openfoam", "su2"]
    accepted: bool
    status: str
    contract_version: str
    error_code: NotRequired[str]
    message: NotRequired[str]
    manifest_relative_path: NotRequired[str]
    runner_exit_code: NotRequired[int]
    result: NotRequired[dict[str, Any] | None]
    error: NotRequired[str | None]
    timeout_seconds: NotRequired[float]


class MatlabVerification(TypedDict):
    accepted: bool
    status: str
    contract_version: str
    error_code: NotRequired[str]
    message: NotRequired[str]
    comparison_relative_path: NotRequired[str]
    matlab_relative_path: NotRequired[str]
    velocity_relative_l2_difference: NotRequired[float]
    pressure_gradient_relative_difference: NotRequired[float]
    matlab_version: NotRequired[str]
    scope: NotRequired[str]
    comparison_sha256: NotRequired[str]
    matlab_sha256: NotRequired[str]

mcp = FastMCP("OpenHydro CAE verified channel", instructions=(
    "Use fixed, fully described channel benchmark tools only. These native-solver "
    "MCP calls establish numerical verification for the channel, not SSG-01 CFD, "
    "a NACA 0012 benchmark, a Fluent result or experimental validation."))


def _run_id(value: str) -> str:
    if not isinstance(value, str) or not RUN_ID_PATTERN.fullmatch(value):
        raise ValueError("Invalid run_id: ASCII letters/numbers/underscores/hyphens, length 1-47")
    return value


def _output(prefix: str, run_id: str, suffix: str = "") -> Path:
    result = (VALIDATION / f"{prefix}_{_run_id(run_id)}{suffix}").resolve()
    if not result.is_relative_to(VALIDATION.resolve()):
        raise ValueError("Output path escaped validation root")
    return result


@contextmanager
def _exclusive_job():
    VALIDATION.mkdir(parents=True, exist_ok=True)
    lock = VALIDATION / ".openhydro_mcp_active.lock"
    try:
        fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise RuntimeError("An engineering run already holds the validation lock") from exc
    try:
        with os.fdopen(fd, "w", encoding="ascii") as stream:
            stream.write(str(os.getpid()) + "\n")
        yield
    finally:
        lock.unlink(missing_ok=True)


def _environment() -> dict[str, str]:
    # Child simulation processes do not need tokens. Filter credentials rather
    # than transmitting them to solver processes or their log files.
    return {key: value for key, value in os.environ.items()
            if not re.search(r"(?i)(token|secret|password|api.?key)", key)}


def _run_native(args: list[str], timeout_seconds: float) -> dict:
    """Bound a native subprocess, including descendants on timeout.

    A timed-out solver is always a rejected result; it must never be confused
    with a solver process that exited successfully or produced a valid receipt.
    """
    if not (0.1 <= timeout_seconds <= 7200):
        raise ValueError("Timeout must be bounded to 0.1..7200 seconds")
    options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
               else {"start_new_session": True})
    proc = subprocess.Popen(args, cwd=ROOT, env=_environment(), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, **options)
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
        return {"exit_code": proc.returncode, "timed_out": False,
                "stdout_tail": stdout.decode("utf-8", errors="replace")[-900:],
                "stderr_tail": stderr.decode("utf-8", errors="replace")[-900:]}
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            # Process group alone does not reliably kill Fluent/SU2's process
            # descendants on Windows; taskkill is anchored to our own PID.
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=15, check=False)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
        if proc.poll() is None:
            proc.kill()
        stdout, stderr = proc.communicate(timeout=15)
        return {"exit_code": 124, "timed_out": True,
                "stdout_tail": stdout.decode("utf-8", errors="replace")[-900:],
                "stderr_tail": stderr.decode("utf-8", errors="replace")[-900:]}


def _config() -> dict:
    from benchmarks.laminar_channel.run import dimensions_check
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    dimensions_check(cfg)
    return cfg


def _verify_native_receipt_artifacts(folder: Path, receipt: dict,
                                     solver: Literal["openfoam", "su2"]) -> tuple[bool,str]:
    """Never promote a manifest to accepted if its inputs/outputs were altered."""
    must_exist = (("checkMesh.log","simpleFoam.log") if solver=="openfoam"
                  else ("mesh.su2","su2.log","history.csv","flow.vtu"))
    inputs=receipt.get("input_sha256")
    outputs=receipt.get("output_sha256")
    if not isinstance(inputs,dict) or not isinstance(outputs,dict) or not inputs or not outputs:
        return False,"Manifest missing real input/output checksums"
    checks={**inputs,**outputs}
    if any(name not in checks for name in must_exist):
        return False,"Required native solver artifact is missing from manifest"
    root=folder.resolve()
    for rel,expected in checks.items():
        if not isinstance(rel,str) or not isinstance(expected,str) or len(expected)!=64:
            return False,"Malformed native artifact hash or file path"
        target=(root/rel).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return False,"Missing/unsafe native artifact path: "+rel
        if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:
            return False,"Modified native solver artifact: "+rel
    return True,"verified"


@mcp.tool()
def inspect_channel_case() -> CaseInspection:
    """Read-only case/solver preflight; reports actual paths, model and analytical reference."""
    cfg = _config()
    foam = shutil.which("wsl") is not None
    su2 = (ROOT / "tools/su2/bin/SU2_CFD.exe").is_file()
    matlab = Path(os.environ.get("OPENHYDRO_MATLAB_EXE", "D:/Matlab/bin/matlab.exe")).is_file()
    sources = (ROOT / "benchmarks/laminar_channel/run.py",
               ROOT / "benchmarks/laminar_channel/run_su2.py",
               ROOT / "benchmarks/laminar_channel/compare_solvers.py",
               ROOT / "matlab/verify_laminar_channel_crosssolver.m")
    return {"contract_version": CONTRACT_VERSION,
            "status": "ready" if foam and su2 and matlab and PYTHON.is_file() else "degraded",
            "case_id": cfg["case_id"], "case_sha256": hashlib.sha256(CFG.read_bytes()).hexdigest(),
            "source_sha256": {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sources},
            "geometry": cfg["geometry"], "fluid": cfg["fluid"], "flow": cfg["flow"],
            "analytical_gradient_pa_m": (12 * cfg["fluid"]["density_kg_m3"] *
                                         cfg["fluid"]["kinematic_viscosity_m2_s"] *
                                         cfg["flow"]["mean_velocity_m_s"] /
                                         cfg["geometry"]["height_m"]**2),
            "preflight": {"openfoam_wsl_present": foam, "su2_executable_present": su2,
                          "matlab_executable_present": matlab},
            "scope": "Physical acceptance requires a real solver run and computed field checks"}


@mcp.tool()
def run_channel_benchmark(solver: Literal["openfoam", "su2"], run_id: str) -> SolverExecution:
    """Execute one real, full channel benchmark with strict run ID, lock, timeout and manifest.

    Uses OpenFOAM v2412 under WSL or SU2 v8.5 natively, as selected. Both
    map the same physical configuration and use their own recorded gates.
    The run is accepted only if the real solver and physics tests accept it.
    """
    cfg = _config()
    try:
        _run_id(run_id)
    except ValueError:
        return {"contract_version": CONTRACT_VERSION, "solver": solver, "accepted": False, "status": "invalid_request",
                "error_code": "invalid_run_id", "message": "Run ID must be bounded ASCII letters, digits, underscores or hyphens"}
    if solver not in ("openfoam", "su2"):
        return {"contract_version":CONTRACT_VERSION,"solver":solver,"accepted":False,
                "status":"invalid_request","error_code":"invalid_solver"}
    if not PYTHON.is_file():
        return {"contract_version":CONTRACT_VERSION,"solver":solver,"accepted":False,
                "status":"blocked","error_code":"python_unavailable",
                "message":"Project .venv Python environment missing"}
    if solver == "openfoam":
        if not shutil.which("wsl"):
            return {"contract_version":CONTRACT_VERSION,"solver":solver,"accepted":False,
                    "status":"blocked","error_code":"wsl_unavailable",
                    "message":"OpenFOAM requires WSL Ubuntu-24.04"}
        script = ROOT / "benchmarks/laminar_channel/run.py"
    else:
        if not (ROOT / "tools/su2/bin/SU2_CFD.exe").is_file():
            return {"contract_version":CONTRACT_VERSION,"solver":solver,"accepted":False,
                    "status":"blocked","error_code":"su2_unavailable",
                    "message":"Native SU2_CFD.exe missing"}
        script = ROOT / "benchmarks/laminar_channel/run_su2.py"
    dest = _output("mcp_" + solver, run_id)
    if dest.exists():
        return {"contract_version":CONTRACT_VERSION, "solver": solver, "accepted": False, "status": "invalid_request",
                "error_code": "duplicate_run_id", "message": "Existing evidence cannot be overwritten"}
    rel = dest.relative_to(ROOT).as_posix()
    from openhydro.solver_adapter import ADAPTERS
    adapter = ADAPTERS[solver]
    cmd = adapter.command(CFG, dest, False)
    cmd[0] = str(PYTHON)
    try:
        with _exclusive_job():
            if dest.exists():
                return {"contract_version":CONTRACT_VERSION,"solver": solver, "accepted": False,
                        "status": "invalid_request", "error_code": "duplicate_run_id",
                        "message": "Concurrent run ID collision"}
            process = _run_native(cmd, float(cfg["runtime"]["timeout_seconds"]) + 60)
            receipt = dest / "manifest.json"
            if not receipt.is_file():
                return {"contract_version":CONTRACT_VERSION, "solver":solver, "accepted":False,
                        "status":"timeout" if process["timed_out"] else "error",
                        "error_code":"solver_timeout" if process["timed_out"] else "missing_manifest",
                        "runner_exit_code":process["exit_code"],
                        "message":"Native runner did not produce a manifest"}
            output = json.loads(receipt.read_text(encoding="utf-8"))
    except RuntimeError as exc:
        if "validation lock" in str(exc):
            return {"contract_version": CONTRACT_VERSION, "solver": solver, "accepted":False,
                    "status":"blocked", "error_code":"run_busy", "message":str(exc)}
        raise
    if process["timed_out"]:
        return {"contract_version": CONTRACT_VERSION,"solver":solver,"accepted":False,
                "status":"timeout", "error_code":"solver_timeout", "runner_exit_code":124,
                "manifest_relative_path":receipt.relative_to(ROOT).as_posix(),
                "timeout_seconds": float(cfg["runtime"]["timeout_seconds"]) + 60}
    artifacts_ok, artifact_error = _verify_native_receipt_artifacts(dest,output,solver)
    if not artifacts_ok:
        return {"contract_version":CONTRACT_VERSION,"solver":solver,"accepted":False,
                "status":"rejected","error_code":"artifact_hash_mismatch",
                "manifest_relative_path":receipt.relative_to(ROOT).as_posix(),
                "runner_exit_code":process["exit_code"],"message":artifact_error}
    # Audit in the project solver environment (MCP may use a different Python).
    audit = _run_native([str(PYTHON), "-m", "openhydro.adapter_audit",
                         "--solver", solver, "--run-id", run_id], 60)
    passed = process["exit_code"] == 0 and audit["exit_code"] == 0 and not audit["timed_out"]
    return {"contract_version":CONTRACT_VERSION, "solver": solver, "accepted": passed,
            "status": "accepted" if passed else "rejected",
            "manifest_relative_path": receipt.relative_to(ROOT).as_posix(),
            "runner_exit_code": process["exit_code"], "result": output.get("result"),
            "error_code": "native_run_rejected" if not passed else "none",
            "error": None if passed else "Native execution or independent audit rejected"}


@mcp.tool()
def verify_channel_matlab(openfoam_run_id: str, su2_run_id: str,
                          comparison_id: str) -> MatlabVerification:
    """Compare two previously accepted native benchmark runs using real MATLAB R2025b.

    Verifies the Python comparison first, then executes MATLAB -batch on the
    exact evidence manifests. No arbitrary MATLAB expressions are accepted.
    """
    for run_id in (openfoam_run_id, su2_run_id, comparison_id):
        try:
            _run_id(run_id)
        except ValueError:
            return {"contract_version":CONTRACT_VERSION,"status":"invalid_request",
                    "accepted":False,"error_code":"invalid_run_id",
                    "message":"All run IDs must be bounded ASCII identifiers"}
    if not PYTHON.is_file():
        return {"contract_version":CONTRACT_VERSION,"status":"blocked",
                "accepted":False,"error_code":"python_unavailable",
                "message":"Project Python environment missing"}
    matlab = Path(os.environ.get("OPENHYDRO_MATLAB_EXE", "D:/Matlab/bin/matlab.exe"))
    if not matlab.is_file():
        return {"contract_version":CONTRACT_VERSION,"status":"blocked",
                "accepted":False,"error_code":"matlab_unavailable",
                "message":"MATLAB executable missing"}
    a = _output("mcp_openfoam", openfoam_run_id) / "manifest.json"
    b = _output("mcp_su2", su2_run_id) / "manifest.json"
    comparison = _output("mcp_crosssolver", comparison_id, ".json")
    output = _output("mcp_matlab", comparison_id, ".json")
    if comparison.exists() or output.exists():
        return {"contract_version":CONTRACT_VERSION,"status":"invalid_request",
                "accepted":False,"error_code":"duplicate_comparison_id",
                "message":"Existing comparison evidence cannot be overwritten"}
    if not a.is_file() or not b.is_file():
        return {"contract_version":CONTRACT_VERSION,"status":"blocked",
                "accepted":False,"error_code":"missing_solver_evidence",
                "message":"Both native solver manifests are required"}
    cmd = [str(PYTHON), str(ROOT / "benchmarks/laminar_channel/compare_solvers.py"),
           "--openfoam", str(a), "--su2", str(b), "--out", str(comparison)]
    def quote_matlab(path: Path) -> str:
        return "'" + str(path).replace("'", "''") + "'"
    code = ("addpath('matlab'); verify_laminar_channel_crosssolver("
            + ",".join(map(quote_matlab, (a, b, output))) + ");")
    try:
        with _exclusive_job():
            if comparison.exists() or output.exists():
                return {"contract_version":CONTRACT_VERSION,"status":"invalid_request",
                        "accepted":False,"error_code":"duplicate_comparison_id",
                        "message":"Concurrent comparison ID collision"}
            first = _run_native(cmd, 45)
            if first["exit_code"] != 0 or not comparison.is_file():
                return {"contract_version":CONTRACT_VERSION,"status":"rejected",
                        "accepted":False,
                        "error_code":"comparison_timeout" if first["timed_out"] else "comparison_rejected",
                        "message":"Independent cross-solver evidence check did not pass"}
            approved = json.loads(comparison.read_text(encoding="utf-8"))
            if not approved.get("accepted"):
                return {"contract_version":CONTRACT_VERSION,"status":"rejected",
                        "accepted":False,"error_code":"comparison_rejected",
                        "message":"Cross-solver physical acceptance gate failed"}
            second = _run_native([str(matlab), "-batch", code], 180)
            if second["exit_code"] != 0 or not output.is_file():
                return {"contract_version":CONTRACT_VERSION,"status":"rejected",
                        "accepted":False,
                        "error_code":"matlab_timeout" if second["timed_out"] else "matlab_failed",
                        "message":"Real MATLAB post-processing did not complete"}
            results = json.loads(output.read_text(encoding="utf-8"))
            if (results.get("accepted") is not True or
                    not all(math.isfinite(float(doc[key])) for doc in (results, approved)
                            for key in ("velocity_relative_l2_difference", "pressure_gradient_relative_difference")) or
                    abs(float(results["velocity_relative_l2_difference"]) -
                        float(approved["velocity_relative_l2_difference"])) > 1e-10 or
                    abs(float(results["pressure_gradient_relative_difference"]) -
                        float(approved["pressure_gradient_relative_difference"])) > 1e-10 or
                    any(hashlib.sha256(file.read_bytes()).hexdigest() !=
                        approved["input_manifest_sha256"][solver]
                        for file, solver in ((a,"openfoam"),(b,"su2")))):
                return {"contract_version":CONTRACT_VERSION,"status":"rejected",
                        "accepted":False,"error_code":"postprocess_mismatch",
                        "message":"MATLAB numerical results or solver manifest hashes differ from accepted Python comparator"}
    except RuntimeError as exc:
        if "validation lock" in str(exc):
            return {"contract_version":CONTRACT_VERSION,"status":"blocked",
                    "accepted":False,"error_code":"run_busy","message":str(exc)}
        raise
    return {"contract_version":CONTRACT_VERSION,"status":"accepted",
            "accepted":True,
            "comparison_relative_path":comparison.relative_to(ROOT).as_posix(),
            "matlab_relative_path":output.relative_to(ROOT).as_posix(),
            "comparison_sha256":hashlib.sha256(comparison.read_bytes()).hexdigest(),
            "matlab_sha256":hashlib.sha256(output.read_bytes()).hexdigest(),
            "velocity_relative_l2_difference":float(results["velocity_relative_l2_difference"]),
            "pressure_gradient_relative_difference":float(results["pressure_gradient_relative_difference"]),
            "matlab_version":results["matlab_version"],"scope":results["scope"]}


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

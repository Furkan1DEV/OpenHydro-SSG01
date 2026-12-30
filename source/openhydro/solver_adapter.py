"""Versioned, bounded native channel adapters. No synthetic solver fallback."""
from __future__ import annotations
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from benchmarks.laminar_channel.run import dimensions_check

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks/laminar_channel"
VAL = ROOT / "data/validation"
CASE = BENCH / "config.json"

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()

def safe_id(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,46}", value):
        raise ValueError("invalid run identifier")
    return value

def load_case(path: Path) -> dict:
    # Runtime settings are trusted only from the pinned benchmark directory.
    path = path.resolve(strict=True)
    if path not in [CASE.resolve(), *(p.resolve() for p in (BENCH/"grid_levels").glob("*.json"))]:
        raise ValueError("case outside registered benchmark configurations")
    cfg = json.loads(path.read_text(encoding="utf-8"))
    dimensions_check(cfg)
    base = json.loads(CASE.read_text(encoding="utf-8"))
    for key in ("case_id", "fluid", "sampling", "acceptance", "su2_acceptance", "runtime", "cross_solver_acceptance", "repeatability"):
        if cfg[key] != base[key]:
            raise ValueError("pinned physics/runtime contract mismatch: "+key)
    for key in ("length_m", "height_m", "width_m"):
        if cfg["geometry"][key] != base["geometry"][key]:
            raise ValueError("geometry mismatch")
    if cfg["flow"]["mean_velocity_m_s"] != base["flow"]["mean_velocity_m_s"]:
        raise ValueError("velocity mismatch")
    if not all(math.isfinite(float(x)) for x in cfg["fluid"].values()):
        raise ValueError("nonfinite fluid")
    return cfg

def verified_artifacts(folder: Path, record: dict, required: tuple[str,...]) -> bool:
    inputs, outputs = record.get("input_sha256"), record.get("output_sha256")
    if not isinstance(inputs, dict) or not isinstance(outputs, dict) or not inputs or not outputs or inputs.keys() & outputs.keys():
        return False
    entries = inputs | outputs
    if not set(required).issubset(entries):
        return False
    for name, digest in entries.items():
        if not isinstance(name, str) or not isinstance(digest,str) or not re.fullmatch(r"[0-9a-f]{64}",digest):
            return False
        target = (folder/name).resolve()
        if not target.is_relative_to(folder.resolve()) or not target.is_file() or sha(target)!=digest:
            return False
    return True

@dataclass(frozen=True)
class SolverAdapter:
    name: str
    script: str
    required: tuple[str,...]
    pressure_units: str

    def available(self) -> bool:
        if self.name == "openfoam":
            return shutil.which("wsl") is not None
        if self.name == "su2":
            return (ROOT/"tools/su2/bin/SU2_CFD.exe").is_file()
        from importlib.util import find_spec
        try:
            return find_spec("ansys.fluent.core") is not None
        except ModuleNotFoundError:
            return False

    def command(self, config: Path, output: Path, smoke: bool) -> list[str]:
        args = [sys.executable, str(BENCH/self.script), "--config",str(config),"--out",str(output)]
        if self.name=="openfoam":
            args.append("--run")
        if smoke:
            args.append("--smoke")
        return args

    def assess(self, folder: Path, config: Path, smoke: bool, exit_code: int) -> dict:
        receipt = folder/"manifest.json"
        if not receipt.is_file():
            return {"accepted":False,"status":"missing_manifest"}
        record = json.loads(receipt.read_text(encoding="utf-8"))
        if not verified_artifacts(folder,record,self.required):
            return {"accepted":False,"status":"artifact_integrity_failure"}
        snapshot = folder/"config_snapshot.json"
        if not snapshot.is_file() or json.loads(snapshot.read_text(encoding="utf-8")) != load_case(config):
            return {"accepted":False,"status":"config_mismatch"}
        if exit_code or smoke or record.get("smoke"):
            return {"accepted":False,"status":"smoke_only" if smoke and not exit_code else "native_rejected"}
        if self.name=="fluent":
            from benchmarks.laminar_channel.audit_fluent import evaluate
            result = evaluate(receipt)
        else:
            # Recompute native fields, rather than accepting a boolean in a receipt.
            if self.name=="openfoam":
                from benchmarks.laminar_channel.run import evaluate
                result = evaluate(folder,load_case(config))
            else:
                from benchmarks.laminar_channel.run_su2 import evaluate
                from openhydro.mcp_mesh_integrity import inspect_su2_mesh
                topology = inspect_su2_mesh(folder / "mesh.su2")
                cfg = load_case(config)
                if (topology.get("accepted_topology") is not True or
                    topology.get("cells") != cfg["geometry"]["nx"] * cfg["geometry"]["ny"]):
                    return {"accepted":False,"status":"mesh_rejected"}
                result = evaluate(folder, cfg, full=True)
            if record.get("status")!="accepted":
                return {"accepted":False,"status":"native_rejected","result":result}
        checks = result.get("checks",{})
        accepted = result.get("accepted") is True and bool(checks) and all(v is True for v in checks.values())
        return {"accepted":accepted,"status":"accepted" if accepted else "physics_rejected","result":result}

ADAPTERS = {
    "openfoam":SolverAdapter("openfoam","run.py",("config_snapshot.json","checkMesh.log","simpleFoam.log"),"kinematic m2/s2"),
    "su2":SolverAdapter("su2","run_su2.py",("config_snapshot.json","mesh.su2","su2.log","history.csv","flow.vtu"),"nondimensional rho*U^2"),
    "fluent":SolverAdapter("fluent","run_fluent.py",("config_snapshot.json","mesh.msh","channel.cas.h5","channel.dat.h5"),"Pa"),
}

"""Persistent orchestration of the actual channel MCP tools.

The analytical channel is not a Fusion CAD or vehicle CFD case.
Never replay an ambiguous mutating request after a transport failure.
An operator can create a new pipeline using independently audited native runs.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from openhydro.solver_adapter import ROOT, VAL, CASE, safe_id, sha

POLICY = ROOT / "benchmarks/laminar_channel/mcp_pipeline_config.json"
TOOLS = {"inspect_channel_case", "run_channel_benchmark", "verify_channel_matlab"}


def load_policy(path: Path) -> dict:
    if path.resolve(strict=True) != POLICY.resolve(strict=True):
        raise ValueError("unregistered orchestration config")
    data = json.loads(path.read_text(encoding="utf-8"))
    if set(data) != {"schema_version", "contract_version", "timeouts", "retry"}:
        raise ValueError("unknown policy fields")
    if data["schema_version"] != 1 or data["contract_version"] != "1.1.0":
        raise ValueError("unsupported contract")
    limits = data["timeouts"]
    if set(limits) != {"discovery", "solver", "matlab", "audit"} or any(
        type(v) not in (float, int) or not math.isfinite(v) or not 1 <= v <= 7200
        for v in limits.values()
    ):
        raise ValueError("invalid timeout policy")
    retry = data["retry"]
    if set(retry) != {"busy_attempts", "initial_delay_seconds"} or (
        type(retry["busy_attempts"]) is not int or not 1 <= retry["busy_attempts"] <= 5
        or type(retry["initial_delay_seconds"]) not in (int, float)
        or not 0.1 <= retry["initial_delay_seconds"] <= 30
    ):
        raise ValueError("invalid retry policy")
    return data


def evidence_file(relative: str, expected: Path) -> Path:
    candidate = ROOT / relative
    if candidate.resolve() != expected.resolve() or not expected.resolve().is_relative_to(VAL.resolve()):
        raise ValueError("unexpected evidence path")
    if expected.absolute() != expected.resolve():
        raise ValueError("linked evidence path")
    if not expected.is_file() or expected.is_symlink():
        raise ValueError("missing or linked evidence")
    return expected


def atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def native_audit(solver: str, run_id: str, timeout: float) -> dict:
    safe_id(run_id)
    if solver not in ("openfoam", "su2"):
        raise ValueError("invalid solver")
    folder = VAL.resolve() / ("mcp_" + solver + "_" + run_id)
    if folder.resolve() != folder:
        raise ValueError("unsafe native folder")
    manifest = folder / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("invalid native manifest")
    before = sha(manifest)
    python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    proc = subprocess.run([str(python), "-m", "openhydro.adapter_audit",
                           "--solver", solver, "--run-id", run_id],
                          cwd=ROOT, capture_output=True, timeout=timeout, check=False)
    if proc.returncode or before != sha(manifest):
        raise ValueError("native checkpoint rejected")
    answer = json.loads(proc.stdout)
    if answer.get("accepted") is not True:
        raise ValueError("native checkpoint not accepted")
    return {"manifest": manifest.relative_to(ROOT).as_posix(), "sha256": before,
            "audit_exit_code": proc.returncode}


async def execute(run_id: str, config: Path = POLICY, reuse_run_id: str | None = None) -> dict:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from scripts.accept_openhydro_mcp_channel import tool_output

    safe_id(run_id)
    if reuse_run_id is not None:
        safe_id(reuse_run_id)
    policy = load_policy(config)
    out = VAL.resolve() / ("mcp_pipeline_" + run_id)
    if out.resolve() != out:
        raise ValueError("unsafe pipeline folder")
    out.mkdir(exist_ok=False)
    record = {"schema_version": 1, "run_id": run_id, "accepted": False,
              "channel_accepted": False, "status": "started",
              "scope": "analytical channel only; no vehicle CFD or ML labels",
              "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "case_sha256": sha(CASE), "policy_sha256": sha(config),
              "policy": policy, "case": json.loads(CASE.read_text(encoding="utf-8")),
              "source_sha256": {name: sha(ROOT / name) for name in
                  ("openhydro/mcp_pipeline.py", "openhydro/mcp_engineering.py",
                   "openhydro/solver_adapter.py", "openhydro/adapter_audit.py")},
              "stages": {"fusion": {"status": "not_applicable_analytical_case"},
                         "fluent": {"status": "not_executed_by_channel_mcp"},
                         "optimization": {"status": "not_executed"}},
              "events": [], "native_run_id": reuse_run_id or run_id}

    def save():
        atomic_json(out / "pipeline.json", record)

    def event(stage, status):
        record["events"].append({"stage": stage, "status": status})
        save()
        print(json.dumps({"stage": stage, "status": status}), file=sys.stderr, flush=True)

    save()
    try:
        params = StdioServerParameters(command=sys.executable,
            args=["-m", "openhydro.mcp_engineering"], cwd=str(ROOT))
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                limits = policy["timeouts"]
                init = await asyncio.wait_for(session.initialize(), limits["discovery"])
                listed = await asyncio.wait_for(session.list_tools(), limits["discovery"])
                record["mcp"] = init.model_dump(mode="json", by_alias=True)
                record["tools"] = [t.model_dump(mode="json", by_alias=True) for t in listed.tools]
                if not TOOLS.issubset({t.name for t in listed.tools}):
                    raise ValueError("required MCP tools missing")

                async def call(stage, name, args, timeout):
                    # Only an explicit busy response is known not to have
                    # started native work; never retry ambiguous timeouts.
                    for attempt in range(policy["retry"]["busy_attempts"]):
                        event(stage, "calling")
                        reply = tool_output(await asyncio.wait_for(session.call_tool(name, args), timeout))
                        answer = reply["result"]
                        if reply["is_error"] or answer.get("contract_version") != policy["contract_version"]:
                            raise ValueError("MCP contract or tool error")
                        if answer.get("error_code") == "run_busy":
                            event(stage, "busy")
                            if attempt + 1 < policy["retry"]["busy_attempts"]:
                                await asyncio.sleep(policy["retry"]["initial_delay_seconds"] * 2**attempt)
                                continue
                        record["stages"][stage] = answer
                        event(stage, str(answer.get("status", "unknown")))
                        return answer
                    raise RuntimeError("unreachable retry state")

                pre = await call("preflight", "inspect_channel_case", {}, limits["discovery"])
                if pre.get("case_sha256") != record["case_sha256"]:
                    raise ValueError("case identity mismatch")
                native_id = record["native_run_id"]
                for solver in ("openfoam", "su2"):
                    if reuse_run_id is None:
                        result = await call(solver, "run_channel_benchmark",
                            {"solver": solver, "run_id": native_id}, limits["solver"])
                        if result.get("accepted") is not True:
                            raise ValueError("solver rejected")
                        evidence_file(result["manifest_relative_path"],
                            VAL / ("mcp_" + solver + "_" + native_id) / "manifest.json")
                    record["stages"][solver + "_checkpoint"] = await asyncio.to_thread(
                        native_audit, solver, native_id, limits["audit"])
                    event(solver, "checkpoint_verified")
                answer = await call("matlab", "verify_channel_matlab",
                    {"openfoam_run_id": native_id, "su2_run_id": native_id,
                     "comparison_id": run_id}, limits["matlab"])
                if answer.get("accepted") is not True:
                    raise ValueError("MATLAB rejected")
                for key, stem in (("comparison", "mcp_crosssolver"), ("matlab", "mcp_matlab")):
                    path = evidence_file(answer[key + "_relative_path"], VAL / (stem + "_" + run_id + ".json"))
                    if sha(path) != answer[key + "_sha256"]:
                        raise ValueError("postprocess artifact mismatch")
                for solver in ("openfoam", "su2"):
                    checkpoint = record["stages"][solver + "_checkpoint"]
                    final_checkpoint = await asyncio.to_thread(
                        native_audit, solver, native_id, limits["audit"])
                    if final_checkpoint != checkpoint:
                        raise ValueError("native evidence changed")
                    event(solver, "final_artifacts_verified")
                if sha(CASE) != record["case_sha256"] or sha(config) != record["policy_sha256"]:
                    raise ValueError("configuration changed during execution")
                for name, digest in record["source_sha256"].items():
                    if sha(ROOT / name) != digest:
                        raise ValueError("source changed during execution")
                record["channel_accepted"] = True
                record["status"] = "channel_accepted_platform_incomplete"
    except asyncio.CancelledError:
        record["status"] = "cancelled_completion_unknown"
        record["channel_accepted"] = False
        raise
    except Exception as exc:
        record["status"] = "rejected_or_interrupted"
        record["error_type"] = type(exc).__name__
        record["channel_accepted"] = False
    finally:
        # Overall platform acceptance is deliberately false: CAD, Fluent MCP,
        # NACA and optimization are not part of this channel command.
        save()
    return record

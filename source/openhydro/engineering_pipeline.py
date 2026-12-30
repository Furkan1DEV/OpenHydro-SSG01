"""One-command native analytical benchmark orchestration, not vehicle CFD."""
from __future__ import annotations
import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from openhydro.solver_adapter import ADAPTERS, ROOT, VAL, CASE, load_case, safe_id, sha

def run(solver: str, run_id: str, config: Path=CASE, smoke: bool=False) -> dict:
    safe_id(run_id)
    adapter = ADAPTERS[solver]
    config = config.resolve(strict=True)
    cfg = load_case(config)
    root = VAL.resolve()
    out = root/("pipeline_"+run_id)
    if out.resolve()!=out:
        raise ValueError("unsafe run destination")
    out.mkdir(exist_ok=False)
    receipt = out/"pipeline.json"
    record = {"schema_version":1,"run_id":run_id,"solver":solver,"accepted":False,
              "scope":"2D analytical benchmark only; no SSG-01 CFD-ML labels",
              "status":"started","config_sha256":sha(config),"config":cfg,
              "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
              "platform":platform.platform(),"pressure_units":adapter.pressure_units,
              "source_sha256":{adapter.script:sha(ROOT/"benchmarks/laminar_channel"/adapter.script)},
              "stages":{"fusion":"not_applicable_analytical_geometry","matlab":"not_executed","optimization":"not_executed"},
              "recovery_history":[]}
    def save():
        temp=out/"pipeline.tmp"
        temp.write_text(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        os.replace(temp,receipt)
    save()
    lock = root/".openhydro_mcp_active.lock"
    owned=False
    start=time.monotonic()
    try:
        try:
            fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
            owned=True
            with os.fdopen(fd,"w") as f:
                f.write(str(os.getpid()))
        except FileExistsError:
            record["status"]="blocked_busy"
            return record
        if not adapter.available():
            record["status"]="blocked_dependency"
            return record
        cmd=adapter.command(config,out/"native",smoke)
        record["command"]=cmd
        record["status"]="running"
        save()
        # Native runner owns its solver-specific timeout; no automatic retries
        # on ambiguous completion or changed physics.
        env={k:v for k,v in os.environ.items() if not any(x in k.lower() for x in ("token","secret","password","api_key","apikey"))}
        with (out/"runner.log").open("wb") as log:
            proc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        record["exit_code"]=proc.returncode
        record["runner_log_sha256"]=sha(out/"runner.log")
        record.update(adapter.assess(out/"native",config,smoke,proc.returncode))
        native=out/"native/manifest.json"
        if native.is_file():
            record["native_manifest_sha256"]=sha(native)
    except Exception as exc:
        record["status"]="error"
        record["error_type"]=type(exc).__name__
        record["accepted"]=False
    finally:
        if owned:
            lock.unlink(missing_ok=True)
        record["elapsed_seconds"]=time.monotonic()-start
        save()
    return record

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver",choices=ADAPTERS)
    parser.add_argument("--mcp-config",type=Path)
    parser.add_argument("--reuse-run-id")
    parser.add_argument("--run-id",required=True)
    parser.add_argument("--config",type=Path,default=CASE)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if args.mcp_config:
        if args.solver or args.smoke or args.config != CASE:
            parser.error("MCP pipeline uses its registered channel case")
        import asyncio
        from openhydro.mcp_pipeline import execute
        result = asyncio.run(execute(args.run_id, args.mcp_config, args.reuse_run_id))
        print(json.dumps({"status":result["status"],"accepted":result["accepted"],
                          "channel_accepted":result["channel_accepted"]}))
        return 0 if result["channel_accepted"] else 1
    if not args.solver or args.reuse_run_id:
        parser.error("choose --solver or --mcp-config")
    result=run(args.solver,args.run_id,args.config,args.smoke)
    print(json.dumps({"status":result["status"],"accepted":result["accepted"]}))
    return 0 if result["accepted"] or result["status"]=="smoke_only" else 1

if __name__=="__main__":
    raise SystemExit(main())

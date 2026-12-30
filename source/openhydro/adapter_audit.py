"""Re-evaluate native MCP channel artifacts in the solver Python environment."""
import argparse
import json
from openhydro.solver_adapter import ADAPTERS, CASE, VAL, safe_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=("openfoam", "su2"), required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    folder = VAL.resolve() / ("mcp_" + args.solver + "_" + safe_id(args.run_id))
    if folder.resolve() != folder:
        return 2
    try:
        record = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        result = ADAPTERS[args.solver].assess(folder, CASE, False, record.get("exit_code"))
    except (OSError, ValueError, KeyError, TypeError):
        return 2
    print(json.dumps({"accepted":result["accepted"],"status":result["status"]}))
    return 0 if result["accepted"] is True else 2


if __name__ == "__main__":
    raise SystemExit(main())

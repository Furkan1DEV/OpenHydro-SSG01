"""Transparent stdio guard for upstream Fluent MCP error-contract violations.

Only correction: an upstream tools/call structured error returned with
``isError: false`` becomes ``isError: true``. Successful calls and all request
arguments remain unmodified. This is NOT a Fluent license or solver simulator.

The upstream Fluent MCP executable runs as a local child in the same user's
session. No shell is used. The transport is newline-delimited JSON-RPC stdio.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading


def is_structured_tool_failure(structured: object) -> bool:
    if not isinstance(structured, dict):
        return False
    content = structured.get("result",structured)
    if not isinstance(content,dict):
        return False
    return content.get("status") == "error" and (
        isinstance(content.get("error_code"),str) or content.get("ok") is False)


def normalize_reply_line(line:bytes) -> bytes:
    """Convert only semantically failed MCP tool results into MCP errors."""
    try:
        parsed = json.loads(line)
        if not isinstance(parsed,dict) or not isinstance(parsed.get("result"),dict):
            return line
        result=parsed["result"]
        if result.get("isError") is not True and is_structured_tool_failure(
                result.get("structuredContent")):
            result["isError"] = True
            return (json.dumps(parsed,ensure_ascii=False,separators=(",",":")) + "\n").encode("utf-8")
    except (UnicodeDecodeError,ValueError,TypeError):
        pass
    return line


def upstream_executable() -> Path:
    appdata = Path(os.environ["APPDATA"])
    vendor = appdata / "Python" / "Python314" / "Scripts" / "ansys-fluent-mcp.exe"
    if not vendor.is_file():
        raise FileNotFoundError("Official installed ansys-fluent-mcp.exe is not available")
    return vendor


def _kill_own_child(proc:subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],
                       stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                       timeout=10,check=False)
    if proc.poll() is None:
        proc.kill()


def main() -> int:
    executable = upstream_executable()
    process = subprocess.Popen([str(executable)],stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE,stderr=None,bufsize=0)
    if process.stdin is None or process.stdout is None:
        raise RuntimeError("Could not open the upstream MCP stdio streams")

    def send_input() -> None:
        try:
            for line in sys.stdin.buffer:
                if process.poll() is not None:
                    break
                process.stdin.write(line)
                process.stdin.flush()
        except (BrokenPipeError,OSError,ValueError):
            pass
        finally:
            try:
                process.stdin.close()
            except (OSError,ValueError):
                pass

    thread=threading.Thread(target=send_input,daemon=True,name="fluent-mcp-stdin-forwarder")
    thread.start()
    try:
        for line in process.stdout:
            sys.stdout.buffer.write(normalize_reply_line(line))
            sys.stdout.buffer.flush()
        try:
            return process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            return 1
    finally:
        _kill_own_child(process)
        thread.join(timeout=1)


if __name__=="__main__":
    raise SystemExit(main())

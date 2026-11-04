#!/usr/bin/env python3
"""Save a local read-only environment snapshot; never dump secrets or upload data."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def run_command(command: list[str], timeout: int = 15) -> dict:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        # Avoid embedding arbitrary error diagnostics that may contain host paths.
        if result.returncode:
            return {"available": True, "exit_code": result.returncode}
        return {"available": True, "exit_code": 0, "stdout": result.stdout.strip()}
    except FileNotFoundError:
        return {"available": False}
    except subprocess.TimeoutExpired:
        return {"available": True, "timeout_seconds": timeout}


def capture() -> dict:
    repo_root = str(Path(__file__).resolve().parents[1])
    packages = {}
    for name in ("torch", "vllm", "sglang", "transformers", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "os": platform.system(), "architecture": platform.machine(),
        "packages": packages,
        "git_commit": run_command(["git", "-C", repo_root, "rev-parse", "HEAD"]),
        "git_dirty": run_command(["git", "-C", repo_root, "diff", "--quiet", "HEAD", "--"]),
        "nvcc": run_command(["nvcc", "--version"]),
        "gpu": run_command(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"]),
        "privacy_note": "No hostname, username, environment dump, GPU UUID or network address collected. Review before publishing.",
        "manual_fields_needed": ["toolkit/runtime compatibility", "allocated GPU topology", "framework CLI", "model revision", "compiler flags", "untracked files"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Refuse to overwrite a previous record silently.
        with target.open("x", encoding="utf-8") as out:
            json.dump(capture(), out, ensure_ascii=False, indent=2)
            out.write("\n")
    except FileExistsError:
        print(f"error: {target} exists; choose a new snapshot filename", file=sys.stderr)
        return 2
    print(f"Saved local snapshot: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

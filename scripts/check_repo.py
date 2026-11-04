#!/usr/bin/env python3
"""Check relative Markdown links and example records locally. No network access."""
from pathlib import Path
import re
import sys
from urllib.parse import unquote

from results import load_record

ROOT = Path(__file__).resolve().parents[1]
errors = []
for source in ROOT.rglob("*.md"):
    if any(part in (".git", "third_party", ".venv", "notes", "results") for part in source.relative_to(ROOT).parts):
        continue
    for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", source.read_text(encoding="utf-8")):
        if "://" in target or target.startswith(("#", "mailto:")):
            continue
        target = unquote(target.split("#", 1)[0])
        if target and not (source.parent / target).exists():
            errors.append(f"{source.relative_to(ROOT)}: missing link target {target}")
for source in (ROOT / "benchmarks" / "examples").glob("*.json"):
    try:
        record = load_record(source)
        if record["measurement_type"] != "synthetic_example":
            errors.append(f"{source.name}: examples must be labelled synthetic_example")
    except (ValueError, OSError) as exc:
        errors.append(f"{source.name}: {exc}")
if errors:
    print("\n".join(errors), file=sys.stderr)
    raise SystemExit(1)
print("PASS: relative document links and synthetic benchmark examples")

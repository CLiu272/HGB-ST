"""List manuscript items or inspect and plan a recorded workflow stage."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PAPER = Path(__file__).resolve().parent
SOFTWARE = PAPER.parent / "source_code"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--item")
    parser.add_argument("--stage")
    parser.add_argument("--project-root", type=Path, help="Separate fully provisioned research checkout for legacy execution")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--execute", action="store_true")
    args, extra = parser.parse_known_args()
    if extra[:1] == ["--"]:
        extra = extra[1:]
    entries = json.loads((PAPER / "catalog.json").read_text(encoding="utf-8"))["entries"]
    if args.list:
        for entry in entries:
            print(entry["id"], entry["title"])
        return
    matches = [entry for entry in entries if entry["id"] == args.item]
    if len(matches) != 1:
        parser.error("Choose --item from --list.")
    entry = matches[0]
    if not args.stage:
        print(json.dumps(entry, ensure_ascii=False, indent=2))
        return
    stages = [stage for stage in entry["stages"] if stage["name"] == args.stage]
    if len(stages) != 1:
        parser.error("Unknown stage; inspect the item to see its stage names.")
    stage = stages[0]
    research = (args.project_root or PAPER / "workflows").resolve()
    script = (research / stage["script"]).resolve()
    if research not in script.parents or not script.is_file():
        parser.error("Workflow script is missing: " + str(script))
    if hashlib.sha256(script.read_bytes()).hexdigest() != stage["script_sha256"]:
        parser.error("The workflow differs from the recorded script version.")
    if script.suffix.lower() == ".py":
        command = [args.python, "-m", stage["module"]] if stage.get("module") else [args.python, str(script)]
    else:
        command = [args.rscript, "--vanilla", str(script)]
    command += stage.get("args", []) + extra
    print(json.dumps({"item": entry["id"], "stage": stage["name"], "role": stage["role"],
                      "command": command, "working_directory": str(research), "scope": stage.get("scope"),
                      "environment": stage.get("env", {}), "execute": args.execute}, indent=2))
    if args.execute:
        if args.project_root is None or research == (PAPER / "workflows").resolve():
            parser.error("Use --project-root for a separate checkout with the original data, environments and numerical caches. Use run_hgb.py for portable HGB-ST inference.")
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(research), str(SOFTWARE), str(script.parent), env.get("PYTHONPATH", "")])
        env.update({k: str(v) for k, v in stage.get("env", {}).items()})
        raise SystemExit(subprocess.call(command, cwd=str(research), env=env))


if __name__ == "__main__":
    main()

"""Run a current-manuscript HGB-ST seed-zero configuration with portable paths."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "source_code"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--run", help="Canonical run ID, e.g. DLPFC/151673")
    parser.add_argument("--data", type=Path, help="Explicit matching input file/directory, overriding the portable default")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/external")
    parser.add_argument("--output", type=Path, default=ROOT / "output/hgb")
    parser.add_argument("--check", action="store_true", help="Require ARI/NMI within the declared tolerance of the saved seed-zero result")
    parser.add_argument("--atol", type=float, default=1e-6)
    args = parser.parse_args()
    if not math.isfinite(args.atol) or args.atol < 0:
        parser.error("--atol must be finite and nonnegative.")
    inventory = json.loads((ROOT / "configs/runs.json").read_text(encoding="utf-8"))
    if args.list:
        for row in inventory:
            print(row["run_id"], row["input"], "K=" + str(row["n_clusters"]))
        return
    selected = [r for r in inventory if r["run_id"] == args.run]
    if len(selected) != 1:
        parser.error("Select one --run from --list.")
    row = selected[0]
    source = args.data or (ROOT / row["input"] if row["input"].startswith("data/dlpfc_151673/") else args.data_root / row["input"])
    if not source.exists():
        parser.error("Missing input: " + str(source) + ". See data/README.md; specify --data for another matching location.")
    from threadpoolctl import threadpool_limits
    from HGB_ST.train import run_pipeline
    config = json.loads((ROOT / row["config"]).read_text(encoding="utf-8"))
    config["data"]["path"] = str(source.resolve())
    output = (args.output / row["run_id"]).resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output is not empty. Choose a new --output directory to retain previous results.")
    config["output_dir"] = str(output)
    with threadpool_limits(limits=1):
        metrics = run_pipeline(config)
    report = {"run_id": row["run_id"], "input": str(source.resolve()),
              "configuration": row["config"],
              "saved_seed0": {k: row[k] for k in ("ARI", "NMI")},
              "fresh": {k: metrics.get(k) for k in ("ARI", "NMI")},
              "scope": "HGB-ST seed-zero inference only; this is not a ten-seed table or baseline rerun."}
    (output / "comparison_to_archived_seed0.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.check:
        if any(metrics.get(k) is None or not math.isfinite(float(metrics[k])) or abs(metrics[k] - row[k]) > args.atol for k in ("ARI", "NMI")):
            raise SystemExit("Saved/fresh scores differ beyond tolerance; inspect the recorded numerical environment.")


if __name__ == "__main__":
    main()

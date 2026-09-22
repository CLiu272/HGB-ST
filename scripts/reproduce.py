"""Run an archived benchmark configuration with portable input paths."""
from pathlib import Path
import argparse
import json

from threadpoolctl import threadpool_limits
import yaml
from HGB_ST.train import run_pipeline

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list",action="store_true")
    parser.add_argument("--run",help="Run ID from --list, or 'all'.")
    parser.add_argument("--external-data",type=Path,default=ROOT/"data/external")
    parser.add_argument("--output",type=Path,default=ROOT/"results/reproduction")
    args=parser.parse_args()
    runs=json.loads((ROOT/"reproducibility/runs.json").read_text())
    if args.list:
        for run in runs: print(run["run_id"])
        return
    selected=[r for r in runs if args.run in (r["run_id"],"all")]
    if not selected: parser.error("Choose --run from --list.")
    for run in selected:
        cfg=yaml.safe_load((ROOT/run["config"]).read_text())
        path=run["input"]
        source=args.external_data/Path(path).relative_to("data/external") if path.startswith("data/external/") else ROOT/path
        if not source.exists(): parser.error(f"Missing input: {source}. See data/README.md.")
    for run in selected:
        cfg=yaml.safe_load((ROOT/run["config"]).read_text())
        path=run["input"]
        source=args.external_data/Path(path).relative_to("data/external") if path.startswith("data/external/") else ROOT/path
        cfg["data"]["path"]=str(source.resolve())
        cfg["output_dir"]=str((args.output/run["run_id"]).resolve())
        with threadpool_limits(limits=1): metrics=run_pipeline(cfg)
        print(json.dumps({"run_id":run["run_id"],"ARI":metrics.get("ARI"),"NMI":metrics.get("NMI"),
            "reference_ARI":run["ARI"],"reference_NMI":run["NMI"]}))

if __name__=="__main__": main()

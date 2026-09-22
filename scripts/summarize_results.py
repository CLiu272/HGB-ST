"""Regenerate cohort summaries from the included primary experiment records."""
from pathlib import Path
import argparse
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results/primary_summary.csv")
    args=parser.parse_args()
    runs=json.loads((ROOT/"reproducibility/runs.json").read_text())
    rows=[]
    for run in runs:
        if not (run["run_id"].startswith("DLPFC/") or run["run_id"].startswith("external/seed0/")): continue
        metrics=json.loads((ROOT/run["reference"]/"metrics.json").read_text())
        rows.append({"cohort":run["cohort"],"ARI":metrics["ARI"],"NMI":metrics["NMI"]})
    summary=pd.DataFrame(rows).groupby("cohort").agg(n=("ARI","size"),ARI_mean=("ARI","mean"),ARI_std=("ARI","std"),NMI_mean=("NMI","mean"),NMI_std=("NMI","std"))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    summary.to_csv(args.output)
    print(summary.to_string())

if __name__=="__main__": main()

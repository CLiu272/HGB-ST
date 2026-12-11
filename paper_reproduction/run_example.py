"""Run a bundled example and inspect its spatial assignments."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent / "source_code"))
import json
import platform
import time
import importlib.metadata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
import yaml

from HGB_ST.preprocessing import load_spatial_data
from HGB_ST.train import run_pipeline

ROOT = Path(__file__).resolve().parent

def plot_result(data, output):
    labels = pd.read_csv(output/"spot_clusters.csv")["hgb_st_cluster"].to_numpy()
    truth = np.asarray(data.labels)
    reference_ids, inferred_ids = np.unique(truth), np.unique(labels)
    contingency = np.array([[np.sum((truth==a)&(labels==b)) for b in inferred_ids] for a in reference_ids])
    rows, cols = linear_sum_assignment(-contingency)
    mapping = {int(inferred_ids[b]):int(reference_ids[a]) for a,b in zip(rows,cols)}
    display = np.array([mapping.get(int(x),int(x)) for x in labels])
    entropy = pd.read_csv(output/"spot_clusters.csv")["boundary_score"].to_numpy()
    fig, axes = plt.subplots(1,3,figsize=(11,3.6),layout="constrained")
    for ax, values, title in zip(axes[:2],[truth,display],["Reference annotation","HGB-ST domains"]):
        ax.scatter(data.spatial[:,0],data.spatial[:,1],c=values,cmap="tab10",s=5,rasterized=True,vmin=0,vmax=9)
        ax.set_title(title,fontsize=11)
    dots=axes[2].scatter(data.spatial[:,0],data.spatial[:,1],c=entropy,cmap="viridis",s=5,vmin=0,vmax=1,rasterized=True)
    axes[2].set_title("Normalized posterior entropy",fontsize=11)
    fig.colorbar(dots,ax=axes[2],shrink=.8)
    for ax in axes:
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_axis_off()
    fig.savefig(output/"spatial_domains.png",dpi=180)
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=["synthetic","dlpfc"],default="synthetic")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--check",action="store_true",help="Compare ARI/NMI to the bundled run (absolute tolerance 1e-6).")
    args=parser.parse_args()
    name="synthetic" if args.dataset=="synthetic" else "dlpfc_151673"
    cfg=yaml.safe_load((ROOT/f"configs/examples/{name}.yaml").read_text())
    cfg["data"]["path"]=str(ROOT/cfg["data"]["path"])
    output=(args.output or ROOT/f"output/examples/{args.dataset}").resolve()
    cfg["output_dir"]=str(output)
    started=time.perf_counter()
    with threadpool_limits(limits=1):
        metrics=run_pipeline(cfg)
    data=load_spatial_data(cfg["data"]["path"],label_key="ground")
    probabilities=np.load(output/"spot_probabilities.npy")
    if probabilities.shape != (len(data.spatial),cfg["clustering"]["n_clusters"]):
        raise AssertionError("Unexpected probability matrix shape")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities<0):
        raise AssertionError("Probabilities must be finite and non-negative")
    np.testing.assert_allclose(probabilities.sum(axis=1),1,atol=1e-5)
    plot_result(data,output)
    environment={"python":platform.python_version(),"platform":platform.system(),"processor":platform.processor(),
        "threads":1,"elapsed_seconds":time.perf_counter()-started,
        "packages":{x:importlib.metadata.version(x) for x in ["numpy","scipy","scikit-learn","torch","h5py","pandas","matplotlib"]}}
    (output/"environment.json").write_text(json.dumps(environment,indent=2)+"\n")
    if args.check:
        expected=json.loads((ROOT/f"reference/examples/{args.dataset}/metrics.json").read_text())
        for key in ["ARI","NMI"]:
            np.testing.assert_allclose(metrics[key],expected[key],atol=1e-6,rtol=0,err_msg=f"{key}: see docs/reproducibility.md for environment differences")
    print(json.dumps({"dataset":args.dataset,"spots":len(data.spatial),"ARI":metrics["ARI"],"NMI":metrics["NMI"],"output":str(output)},indent=2))

if __name__=="__main__":
    main()

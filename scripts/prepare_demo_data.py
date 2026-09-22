"""Create portable demo files without cached graphs or auxiliary embeddings.

Requires the data extra: python -m pip install '.[data]'.
"""
from pathlib import Path
import argparse
import hashlib
import json

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from HGB_ST.train import make_synthetic_data

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=["synthetic","dlpfc"],required=True)
    parser.add_argument("--input",type=Path,help="Processed Spatial-MGCN H5AD for DLPFC.")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists(): parser.error("Output already exists; choose a new filename.")
    if args.dataset=="synthetic":
        data=make_synthetic_data(seed=42,n_spots=600,n_genes=120)
        a=ad.AnnData(data.expression,obs=pd.DataFrame({"ground":data.labels},index=data.obs_names),
            var=pd.DataFrame(index=[f"gene_{i:03d}" for i in range(data.expression.shape[1])]))
        a.obsm["spatial"]=data.spatial
    else:
        if not args.input: parser.error("DLPFC requires --input.")
        with h5py.File(args.input) as f:
            a=ad.AnnData(f["X"][:],obs=pd.DataFrame({"ground":f["obs/ground"][:]},index=f["obs/_index"].asstr()[:]),
                var=pd.DataFrame(index=f["var/_index"].asstr()[:]))
            a.obsm["spatial"]=f["obsm/spatial"][:]
            if "gene_ids" in f["var"]: a.var["gene_ids"]=f["var/gene_ids"].asstr()[:]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    a.write_h5ad(args.output,compression="gzip")
    digest=hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(json.dumps({"shape":list(a.shape),"sha256":digest,"labels":np.unique(a.obs["ground"]).tolist()}))

if __name__=="__main__": main()

"""Export learned Python embeddings for clustering with native R/mclust."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from .common import DLPFC_SLICES, load_dlpfc


METHODS = ("BANKSY", "STAGATE", "GraphST")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path("results/dlpfc_official_benchmark_20260810"),
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--slices", nargs="+", default=list(DLPFC_SLICES))
    args = parser.parse_args()

    output_dir = args.benchmark_dir / "mclust_inputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[dict[str, object]] = []
    for method in args.methods:
        for slice_id in args.slices:
            source = args.benchmark_dir / "artifacts" / method / slice_id / "embedding.npy"
            embedding = np.asarray(np.load(source), dtype=np.float64)
            if method == "GraphST":
                n_components = min(20, embedding.shape[0] - 1, embedding.shape[1])
                embedding = PCA(n_components=n_components, random_state=0).fit_transform(embedding)
            target_k = load_dlpfc(slice_id).n_clusters
            method_dir = output_dir / method
            method_dir.mkdir(parents=True, exist_ok=True)
            output = method_dir / f"{slice_id}.csv.gz"
            pd.DataFrame(embedding).to_csv(output, index=False, header=False, compression="gzip")
            jobs.append(
                {
                    "method": method,
                    "dataset": slice_id,
                    "target_k": target_k,
                    "input": output.resolve().as_posix(),
                }
            )
    pd.DataFrame(jobs).to_csv(output_dir / "jobs.csv", index=False)


if __name__ == "__main__":
    main()


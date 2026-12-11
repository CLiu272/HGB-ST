"""Evaluate native mclust labels for external learned representations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from .common import DATASET_NAMES, DEFAULT_MANIFEST, load_external, metric_row, save_run, write_summary


def graphst_refine(data, labels):
    labels = np.asarray(labels).astype(str)
    k = min(51, len(labels))
    model = NearestNeighbors(n_neighbors=k).fit(data.spatial)
    neighbors = model.kneighbors(data.spatial, return_distance=False)[:, 1:]
    candidate = np.asarray(
        [max(labels[row].tolist(), key=labels[row].tolist().count) for row in neighbors]
    )
    # Refinement is a spatial post-processing step, not a second clustering
    # algorithm. Keep the target-K mclust labels if majority voting removes a
    # pre-specified cluster (important for fine-grained K=52 evaluation).
    if np.unique(candidate).size != data.n_clusters:
        return labels
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES))
    parser.add_argument("--methods", nargs="+", default=["BANKSY", "STAGATE", "GraphST"])
    parser.add_argument(
        "--benchmark-dir", type=Path,
        default=Path("results/external_official_benchmark_20260811")
    )
    args = parser.parse_args()
    rows = []
    for method in args.methods:
        for dataset in args.datasets:
            source = args.benchmark_dir / "mclust_native" / method / f"{dataset}.csv"
            if not source.exists():
                continue
            data = load_external(dataset, args.manifest)
            result = pd.read_csv(source)
            labels = result["prediction"].to_numpy(dtype=np.int64)
            if method == "GraphST":
                labels = graphst_refine(data, labels)
            prior_file = args.benchmark_dir / "predictions" / method / f"{dataset}.json"
            prior = json.loads(prior_file.read_text(encoding="utf-8"))
            total_runtime = float(prior["runtime_seconds"]) + float(result["runtime_seconds"].iloc[0])
            row = metric_row(
                method, data, labels, total_runtime, 0,
                backend="learned representation + native R mclust EEE" + (
                    " + 50-neighbor refinement" if method == "GraphST" else ""
                ),
                representation_runtime_seconds=float(prior["runtime_seconds"]),
                mclust_runtime_seconds=float(result["runtime_seconds"].iloc[0]),
                cluster_backend="mclust 6.1.3 EEE",
                input=prior.get("input", "expression"),
            )
            save_run(args.benchmark_dir / "native_mclust_results", method, data, labels, row)
            rows.append(row)
            print(method, dataset, f"ARI={row['ARI']:.4f}", f"NMI={row['NMI']:.4f}")
    write_summary(args.benchmark_dir, rows, "native_mclust")


if __name__ == "__main__":
    main()

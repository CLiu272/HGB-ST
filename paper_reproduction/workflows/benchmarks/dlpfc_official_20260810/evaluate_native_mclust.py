"""Evaluate native R/mclust labels, including GraphST's official refinement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DLPFC_SLICES, load_dlpfc, metric_row, save_run, write_summary


METHODS = ("BANKSY", "STAGATE", "GraphST")


def graphst_refine(data, labels: np.ndarray) -> np.ndarray:
    """Exact 50-neighbor majority rule used by GraphST, without dense NxN sorting."""
    from sklearn.neighbors import NearestNeighbors

    labels = np.asarray(labels).astype(str)
    neighbors = NearestNeighbors(n_neighbors=51).fit(data.spatial).kneighbors(
        return_distance=False
    )[:, 1:]
    refined = []
    for row in neighbors:
        neighbor_labels = labels[row].tolist()
        # Python max(..., key=list.count) matches GraphST's first-occurrence tie rule.
        refined.append(max(neighbor_labels, key=neighbor_labels.count))
    return np.asarray(refined)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path("results/dlpfc_official_benchmark_20260810"),
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--slices", nargs="+", default=list(DLPFC_SLICES))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    native_dir = args.benchmark_dir / "mclust_native"
    for method in args.methods:
        for slice_id in args.slices:
            saved_json = (
                args.benchmark_dir
                / "native_mclust_results"
                / "predictions"
                / method
                / f"{slice_id}.json"
            )
            if args.resume and saved_json.exists():
                rows.append(json.loads(saved_json.read_text(encoding="utf-8")))
                continue
            data = load_dlpfc(slice_id)
            result = pd.read_csv(native_dir / method / f"{slice_id}.csv")
            labels = result["prediction"].to_numpy(dtype=np.int64)
            pre_refine_k = int(np.unique(labels).size)
            if method == "GraphST":
                labels = graphst_refine(data, labels)
            row = metric_row(
                method,
                data,
                labels,
                float(result["runtime_seconds"].iloc[0]),
                seed=0,
                backend=(
                    "official embedding + native R mclust EEE"
                    + (" + official refinement" if method == "GraphST" else "")
                ),
                cluster_backend="mclust 6.1.3 EEE",
                pre_refine_k=pre_refine_k,
            )
            save_run(args.benchmark_dir / "native_mclust_results", method, data, labels, row)
            rows.append(row)
            print(method, slice_id, f"ARI={row['ARI']:.4f}", f"NMI={row['NMI']:.4f}")
    write_summary(args.benchmark_dir, rows, "native_mclust")


if __name__ == "__main__":
    main()

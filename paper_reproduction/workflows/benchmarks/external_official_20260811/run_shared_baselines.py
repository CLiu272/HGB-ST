"""Run KMeans and Leiden on the four external benchmark datasets."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from benchmarks.dlpfc_official_20260810.run_shared_baselines import (
    _expression_graph,
    _partition,
    run_kmeans,
)

from .common import (
    DATASET_NAMES,
    DEFAULT_MANIFEST,
    load_external,
    metric_row,
    save_run,
    write_summary,
)


def run_leiden(data, seed: int):
    graph = _expression_graph(data.pca, n_neighbors=15)
    evaluated = []
    for resolution in np.geomspace(0.02, 10.0, 80):
        labels = _partition(graph, float(resolution), seed)
        evaluated.append((float(resolution), labels))
    exact = [x for x in evaluated if np.unique(x[1]).size == data.n_clusters]
    if exact:
        resolution, prediction = exact[len(exact) // 2]
    else:
        resolution, prediction = min(
            evaluated,
            key=lambda x: (
                abs(np.unique(x[1]).size - data.n_clusters),
                abs(np.log(x[0])),
            ),
        )
    return prediction, {
        "input": "frozen_preprocessing_PCA50_expression_15NN",
        "resolution": resolution,
        "resolution_selection": "target_K_only",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES))
    parser.add_argument("--methods", nargs="+", default=["KMeans", "Leiden"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/external_official_benchmark_20260811"),
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    functions = {"KMeans": run_kmeans, "Leiden": run_leiden}
    rows = []
    for dataset in args.datasets:
        data = load_external(dataset, args.manifest)
        print(f"Loaded {dataset}: n={len(data.truth)} K={data.n_clusters}", flush=True)
        for method in args.methods:
            saved = args.output_dir / "predictions" / method / f"{dataset}.json"
            if args.resume and saved.exists():
                row = json.loads(saved.read_text(encoding="utf-8"))
            else:
                started = time.perf_counter()
                prediction, metadata = functions[method](data, args.seed)
                runtime = time.perf_counter() - started
                row = metric_row(method, data, prediction, runtime, args.seed, **metadata)
                save_run(args.output_dir, method, data, prediction, row)
            rows.append(row)
            print(method, dataset, f"ARI={row['ARI']:.4f}", f"NMI={row['NMI']:.4f}", flush=True)
        write_summary(args.output_dir, rows, "shared_baselines")


if __name__ == "__main__":
    main()


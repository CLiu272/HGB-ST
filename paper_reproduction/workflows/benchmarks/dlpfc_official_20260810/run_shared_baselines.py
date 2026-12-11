"""Run expression-only KMeans and Leiden baselines on all DLPFC slices."""

from __future__ import annotations

import argparse
from pathlib import Path

import igraph as ig
import leidenalg
import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from benchmarks.dlpfc_official_20260810.common import (
    DEFAULT_DATA_ROOT,
    DLPFC_SLICES,
    BenchmarkData,
    load_dlpfc,
    run_method,
    write_summary,
)


def run_kmeans(data: BenchmarkData, seed: int) -> tuple[np.ndarray, dict[str, object]]:
    prediction = KMeans(
        n_clusters=data.n_clusters,
        n_init=30,
        random_state=seed,
        algorithm="lloyd",
    ).fit_predict(data.pca)
    return prediction, {"input": "standardized_PCA50", "n_init": 30}


def _expression_graph(features: np.ndarray, n_neighbors: int = 15) -> ig.Graph:
    n_neighbors = min(max(2, n_neighbors), len(features) - 1)
    distances, indices = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(
        features
    ).kneighbors(features)
    distances = distances[:, 1:]
    indices = indices[:, 1:]
    sigma = max(float(np.median(distances)), 1e-8)
    weights = np.exp(-0.5 * np.square(distances / sigma))
    source = np.repeat(np.arange(len(features)), n_neighbors)
    target = indices.reshape(-1)
    values = weights.reshape(-1)
    adjacency = sparse.coo_matrix(
        (values, (source, target)), shape=(len(features), len(features))
    ).tocsr()
    adjacency = adjacency.maximum(adjacency.T).tocoo()
    keep = adjacency.row < adjacency.col
    edges = list(zip(adjacency.row[keep].tolist(), adjacency.col[keep].tolist()))
    graph = ig.Graph(n=len(features), edges=edges, directed=False)
    graph.es["weight"] = adjacency.data[keep].astype(float).tolist()
    return graph


def _partition(graph: ig.Graph, resolution: float, seed: int) -> np.ndarray:
    result = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=float(resolution),
        seed=int(seed),
    )
    return np.asarray(result.membership, dtype=np.int64)


def run_leiden(data: BenchmarkData, seed: int) -> tuple[np.ndarray, dict[str, object]]:
    graph = _expression_graph(data.pca, n_neighbors=15)
    coarse = np.geomspace(0.02, 4.0, 50)
    evaluated: list[tuple[float, np.ndarray]] = []
    for resolution in coarse:
        prediction = _partition(graph, float(resolution), seed)
        evaluated.append((float(resolution), prediction))

    exact = [(resolution, labels) for resolution, labels in evaluated if np.unique(labels).size == data.n_clusters]
    if exact:
        resolution, prediction = exact[len(exact) // 2]
    else:
        resolution, prediction = min(
            evaluated,
            key=lambda item: (
                abs(np.unique(item[1]).size - data.n_clusters),
                abs(np.log(item[0])),
            ),
        )
    return prediction, {
        "input": "standardized_PCA50_expression_15NN",
        "resolution": float(resolution),
        "resolution_selection": "target_K_only",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dlpfc_official_benchmark_20260810"),
    )
    parser.add_argument("--slices", default=",".join(DLPFC_SLICES))
    parser.add_argument("--methods", default="KMeans,Leiden")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    methods = {
        "KMeans": run_kmeans,
        "Leiden": run_leiden,
    }
    requested = [name.strip() for name in args.methods.split(",") if name.strip()]
    unknown = sorted(set(requested) - set(methods))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")

    rows: list[dict[str, object]] = []
    for slice_id in [item.strip() for item in args.slices.split(",") if item.strip()]:
        print(f"Loading DLPFC {slice_id}", flush=True)
        data = load_dlpfc(slice_id, args.data_root)
        for method in requested:
            row = run_method(method, data, args.seed, args.output, methods[method])
            rows.append(row)
            print(
                f"{method:8s} {slice_id}: K={row['predicted_k']} "
                f"ARI={row['ARI']:.4f} NMI={row['NMI']:.4f} "
                f"time={row['runtime_seconds']:.2f}s",
                flush=True,
            )
        write_summary(args.output, rows, "shared_baselines")


if __name__ == "__main__":
    main()


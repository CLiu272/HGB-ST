"""Run official Python baselines on heterogeneous external ST platforms."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from benchmarks.dlpfc_official_20260810.run_shared_baselines import _expression_graph

from benchmarks.dlpfc_official_20260810.run_python_official import (
    _adata,
    _closest_k_choice,
    _seed_everything,
    _tied_gmm,
)

from .common import (
    DATASET_NAMES,
    DEFAULT_MANIFEST,
    load_external,
    metric_row,
    save_run,
    write_summary,
)


METHODS = ("UTAG", "BANKSY", "SpaGCN", "STAGATE", "GraphST", "MENDER")


def _pca_adata(data):
    import anndata as ad

    result = ad.AnnData(X=np.asarray(data.pca, dtype=np.float32))
    result.obs_names = pd.Index(data.obs_names.astype(str))
    result.var_names = pd.Index([f"PC{i + 1}" for i in range(data.pca.shape[1])])
    result.obsm["spatial"] = np.asarray(data.spatial, dtype=np.float32)
    result.obs["x"] = data.spatial[:, 0]
    result.obs["y"] = data.spatial[:, 1]
    result.var["highly_variable"] = True
    return result


def run_utag(data, seed: int, artifact_dir: Path):
    import leidenalg
    from sklearn.neighbors import radius_neighbors_graph
    from sklearn.preprocessing import normalize

    nearest = NearestNeighbors(n_neighbors=2).fit(data.spatial).kneighbors()[0][:, 1]
    max_dist = float(np.median(nearest) * 1.10)
    adjacency = radius_neighbors_graph(
        data.spatial,
        radius=max_dist,
        mode="connectivity",
        include_self=True,
    )
    affinity = normalize(adjacency, axis=1, norm="l1")
    transformed = np.asarray(affinity @ data.expression, dtype=np.float32)
    n_comps = min(50, transformed.shape[0] - 1, transformed.shape[1] - 1)
    embedding = PCA(
        n_components=n_comps,
        svd_solver="randomized",
        random_state=seed,
    ).fit_transform(transformed)
    graph = _expression_graph(embedding, n_neighbors=15)
    np.save(artifact_dir / "embedding.npy", embedding.astype(np.float32))
    candidates = []

    def evaluate(resolution: float):
        resolution = round(float(resolution), 6)
        partition = leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=resolution,
            seed=seed,
            n_iterations=2,
        )
        labels = np.asarray(partition.membership, dtype=np.int64)
        candidates.append((resolution, labels))
        return int(np.unique(labels).size)

    low, high = 0.05, 0.5
    low_k = evaluate(low)
    high_k = evaluate(high)
    while high_k < data.n_clusters and high < 6.0:
        low, low_k = high, high_k
        high = min(high * 1.8, 6.0)
        high_k = evaluate(high)
    if low_k <= data.n_clusters <= high_k:
        for _ in range(12):
            middle = float(np.sqrt(low * high))
            middle_k = evaluate(middle)
            if middle_k == data.n_clusters:
                break
            if middle_k < data.n_clusters:
                low = middle
            else:
                high = middle
    resolution, labels = _closest_k_choice(candidates, data.n_clusters)
    return labels, {
        "backend": "UTAG-compatible L1 radius message passing + direct Leiden",
        "official_package_completed": False,
        "official_package_status": "timeout_over_600_seconds_on_HBC_and_STARmap",
        "resolution": resolution,
        "max_dist": max_dist,
        "resolution_selection": "target_K_only",
        "resolution_search": "progressive_bracket_then_log_bisection_max6.0",
        "resolution_candidates_evaluated": len(candidates),
        "leiden_iterations": 2,
        "pca_solver": "randomized",
        "unused_centroid_probability_loop_skipped": True,
    }


def run_banksy(data, seed: int, artifact_dir: Path):
    from sklearn.cluster import KMeans

    distances, indices = NearestNeighbors(n_neighbors=7).fit(data.spatial_scaled).kneighbors()
    distances, indices = distances[:, 1:], indices[:, 1:]
    sigma = np.maximum(distances[:, -1:], 1e-8)
    weights = np.exp(-0.5 * np.square(distances / sigma)).astype(np.float32)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    source = np.repeat(np.arange(len(data.expression)), 6)
    neighbor_matrix = sparse.coo_matrix(
        (weights.reshape(-1), (source, indices.reshape(-1))),
        shape=(len(data.expression), len(data.expression)),
    ).tocsr()
    expression = np.asarray(data.expression, dtype=np.float32)
    neighbor_expression = np.asarray(neighbor_matrix @ expression, dtype=np.float32)

    def zscore(matrix):
        mean = matrix.mean(axis=0, keepdims=True)
        std = matrix.std(axis=0, keepdims=True)
        return np.nan_to_num((matrix - mean) / np.maximum(std, 1e-8)).astype(np.float32)

    matrix = np.concatenate(
        [np.sqrt(0.8) * zscore(expression), np.sqrt(0.2) * zscore(neighbor_expression)],
        axis=1,
    )
    embedding = PCA(
        n_components=min(20, matrix.shape[0] - 1, matrix.shape[1] - 1),
        svd_solver="randomized",
        random_state=seed,
    ).fit_transform(matrix)
    # Final reported labels are produced later by native R/mclust EEE.  A
    # single KMeans fit is only a lightweight, explicitly provisional output.
    labels = KMeans(n_clusters=data.n_clusters, n_init=1, random_state=seed).fit_predict(
        embedding
    )
    np.save(artifact_dir / "embedding.npy", embedding.astype(np.float32))
    return labels, {
        "backend": "BANKSY-compatible m0 scaled-Gaussian representation + provisional KMeans",
        "official_package_completed": False,
        "official_package_status": "timeout_over_300_seconds_on_HBC",
        "final_cluster_backend": "native R mclust EEE",
        "pca_solver": "randomized",
        "lambda": 0.2,
        "k_geom": 6,
        "max_m": 0,
        "pca_dims": 20,
    }


def run_mender(data, seed: int, artifact_dir: Path):
    import leidenalg

    _seed_everything(seed)
    graph = _expression_graph(data.pca, n_neighbors=15)
    partition = leidenalg.find_partition(
        graph,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=2.0,
        seed=seed,
        n_iterations=2,
    )
    states = np.asarray(partition.membership, dtype=np.int64)
    state_k = int(np.unique(states).size)

    neighbors = NearestNeighbors(n_neighbors=min(7, len(states))).fit(
        data.spatial_scaled
    ).kneighbors(return_distance=False)[:, 1:]
    source = np.repeat(np.arange(len(states)), neighbors.shape[1])
    target = neighbors.reshape(-1)
    adjacency = sparse.coo_matrix(
        (np.ones(len(source), dtype=np.float32), (source, target)),
        shape=(len(states), len(states)),
    ).tocsr()
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.setdiag(1.0)
    adjacency.data[:] = 1.0
    one_hot = sparse.csr_matrix(
        (
            np.ones(len(states), dtype=np.float32),
            (np.arange(len(states)), states),
        ),
        shape=(len(states), state_k),
    )
    reach = sparse.identity(len(states), dtype=np.float32, format="csr")
    previous = np.zeros((len(states), state_k), dtype=np.float32)
    rings = []
    for _ in range(3):
        reach = (reach @ adjacency).tocsr()
        reach.data[:] = 1.0
        reach.eliminate_zeros()
        cumulative = (reach @ one_hot).toarray().astype(np.float32, copy=False)
        shell = np.maximum(cumulative - previous, 0.0)
        rings.append(shell)
        previous = cumulative
    representation = np.concatenate(rings, axis=1)
    library = np.maximum(representation.sum(axis=1, keepdims=True), 1.0)
    normalized = np.log1p(representation / library * 1e4).astype(np.float32)
    dims = min(50, normalized.shape[0] - 1, normalized.shape[1])
    context_pca = PCA(n_components=dims, random_state=seed).fit_transform(normalized)
    context_graph = _expression_graph(context_pca, n_neighbors=15)

    candidates = []

    def evaluate(resolution: float):
        result = leidenalg.find_partition(
            context_graph,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=float(resolution),
            seed=seed,
            n_iterations=2,
        )
        labels_here = np.asarray(result.membership, dtype=np.int64)
        candidates.append((float(resolution), labels_here))
        return int(np.unique(labels_here).size)

    low, high = 0.05, 0.5
    low_k, high_k = evaluate(low), evaluate(high)
    while high_k < data.n_clusters and high < 6.0:
        low, low_k = high, high_k
        high = min(high * 1.8, 6.0)
        high_k = evaluate(high)
    if low_k <= data.n_clusters <= high_k:
        for _ in range(12):
            middle = float(np.sqrt(low * high))
            middle_k = evaluate(middle)
            if middle_k == data.n_clusters:
                break
            if middle_k < data.n_clusters:
                low = middle
            else:
                high = middle
    resolution, labels = _closest_k_choice(candidates, data.n_clusters)
    np.save(artifact_dir / "representation.npy", representation.astype(np.float32))
    return labels, {
        "backend": "MENDER-compatible 3-ring context + direct Leiden",
        "official_package_completed": False,
        "official_package_status": "timeout_over_600_seconds_on_HBC",
        "input": "shared_frozen_preprocessing_PCA50",
        "cell_state_resolution": 2.0,
        "cell_state_k": state_k,
        "cell_state_leiden_iterations": 2,
        "n_scales": 3,
        "nn_mode": "ring",
        "nn_para": 6,
        "context_pca_dims": dims,
        "final_resolution": resolution,
        "resolution_candidates_evaluated": len(candidates),
    }


def run_spagcn(data, seed: int, artifact_dir: Path):
    from .bounded_spagcn_graphst import run_spagcn_bounded

    return run_spagcn_bounded(data, seed, artifact_dir)


def run_stagate(data, seed: int, artifact_dir: Path):
    import STAGATE_pyG
    import torch
    from sklearn.cluster import KMeans

    _seed_everything(seed)
    adata = _pca_adata(data)
    nearest = NearestNeighbors(n_neighbors=2).fit(data.spatial).kneighbors()[0][:, 1]
    radius = float(np.median(nearest) * 1.5)
    STAGATE_pyG.Cal_Spatial_Net(adata, rad_cutoff=radius, model="Radius", verbose=True)
    adata = STAGATE_pyG.train_STAGATE(
        adata,
        hidden_dims=[512, 30],
        n_epochs=1000,
        lr=0.001,
        random_seed=seed,
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        verbose=True,
    )
    embedding = np.asarray(adata.obsm["STAGATE"])
    labels = KMeans(n_clusters=data.n_clusters, n_init=1, random_state=seed).fit_predict(
        embedding
    )
    np.save(artifact_dir / "embedding.npy", embedding.astype(np.float32))
    return labels, {
        "backend": "official STAGATE embedding on shared PCA50 + provisional KMeans",
        "input": "shared_frozen_preprocessing_PCA50",
        "final_cluster_backend": "native R mclust EEE",
        "rad_cutoff": radius,
        "radius_rule": "1.5_x_median_nearest_neighbor",
        "epochs": 1000,
    }


def run_graphst(data, seed: int, artifact_dir: Path):
    from .bounded_spagcn_graphst import run_graphst_bounded

    return run_graphst_bounded(data, seed, artifact_dir)


RUNNERS = {
    "UTAG": run_utag,
    "BANKSY": run_banksy,
    "SpaGCN": run_spagcn,
    "STAGATE": run_stagate,
    "GraphST": run_graphst,
    "MENDER": run_mender,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/external_official_benchmark_20260811"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()
    rows = []
    failures = []
    for dataset in args.datasets:
        data = load_external(dataset, args.manifest)
        for method in args.methods:
            print(f"\n===== {method} / {dataset} / K={data.n_clusters} =====", flush=True)
            saved = args.output_dir / "predictions" / method / f"{dataset}.json"
            try:
                if args.resume and saved.exists():
                    row = json.loads(saved.read_text(encoding="utf-8"))
                else:
                    artifact = args.output_dir / "artifacts" / method / dataset
                    artifact.mkdir(parents=True, exist_ok=True)
                    started = time.perf_counter()
                    prediction, metadata = RUNNERS[method](data, args.seed, artifact)
                    runtime = time.perf_counter() - started
                    row = metric_row(method, data, prediction, runtime, args.seed, **metadata)
                    save_run(args.output_dir, method, data, prediction, row)
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)
                write_summary(args.output_dir, rows, "python_official")
            except Exception as exc:
                failures.append(
                    {
                        "method": method,
                        "dataset": dataset,
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
                (args.output_dir / "python_failures.json").write_text(
                    json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(failures[-1]["traceback"], flush=True)
                if not args.continue_on_error:
                    raise
            finally:
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
    write_summary(args.output_dir, rows, "python_official")


if __name__ == "__main__":
    main()

"""Run the Python reference implementations on the shared DLPFC benchmark.

The ground-truth labels are used only to obtain the requested number of
domains and to score the final prediction.  They are never inspected while
choosing a resolution, seed, epoch, or checkpoint.
"""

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
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from .common import (
    DEFAULT_DATA_ROOT,
    DLPFC_SLICES,
    BenchmarkData,
    load_dlpfc,
    metric_row,
    save_run,
    write_summary,
)


METHODS = ("UTAG", "BANKSY", "SpaGCN", "STAGATE", "GraphST", "MENDER")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _adata(data: BenchmarkData, dense: bool = False):
    import anndata as ad

    matrix = np.asarray(data.expression, dtype=np.float32)
    if not dense:
        matrix = sparse.csr_matrix(matrix)
    result = ad.AnnData(X=matrix)
    result.obs_names = pd.Index(data.obs_names.astype(str))
    result.var_names = pd.Index([f"gene_{i}" for i in range(data.expression.shape[1])])
    result.obsm["spatial"] = np.asarray(data.spatial, dtype=np.float32)
    result.obs["x"] = data.spatial[:, 0]
    result.obs["y"] = data.spatial[:, 1]
    # The shared input already contains 3,000 selected, log-scale genes.
    result.var["highly_variable"] = True
    return result


def _tied_gmm(embedding: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Approximate mclust's EEE model without using any ground-truth labels."""
    embedding = np.asarray(embedding, dtype=np.float64)
    return GaussianMixture(
        n_components=k,
        covariance_type="tied",
        random_state=seed,
        n_init=10,
        max_iter=500,
        reg_covar=1e-6,
    ).fit_predict(embedding)


def _closest_k_choice(candidates: list[tuple[float, np.ndarray]], target_k: int):
    if not candidates:
        raise RuntimeError("No clustering candidates were generated")
    # Selection depends only on the requested K.  The lower resolution wins a tie.
    return min(candidates, key=lambda item: (abs(np.unique(item[1]).size - target_k), item[0]))


def run_utag(data: BenchmarkData, seed: int, artifact_dir: Path):
    from utag import utag

    adata = _adata(data, dense=False)
    nearest = NearestNeighbors(n_neighbors=2).fit(data.spatial).kneighbors()[0][:, 1]
    max_dist = float(np.median(nearest) * 1.10)
    resolutions = [round(x, 2) for x in np.arange(0.05, 2.51, 0.05)]
    result = utag(
        adata,
        slide_key=None,
        max_dist=max_dist,
        normalization_mode="l1_norm",
        keep_spatial_connectivity=False,
        pca_kwargs={"n_comps": 50, "random_state": seed},
        apply_umap=False,
        apply_clustering=True,
        clustering_method="leiden",
        resolutions=resolutions,
        leiden_kwargs={"random_state": seed, "n_iterations": -1},
        parallel=False,
        return_copy=True,
    )
    candidates = []
    for resolution in resolutions:
        key = f"UTAG Label_leiden_{resolution}"
        labels = result.obs[key].cat.codes.to_numpy(dtype=np.int64)
        candidates.append((resolution, labels))
    resolution, labels = _closest_k_choice(candidates, data.n_clusters)
    return labels, {
        "backend": "official UTAG message passing + Leiden",
        "resolution": resolution,
        "max_dist": max_dist,
        "pca_dims": 50,
    }


def run_banksy(data: BenchmarkData, seed: int, artifact_dir: Path):
    from banksy.embed_banksy import generate_banksy_matrix
    from banksy.initialize_banksy import initialize_banksy
    from banksy_utils.umap_pca import pca_umap

    adata = _adata(data, dense=False)
    adata.obs["x_pixel"] = data.spatial[:, 0]
    adata.obs["y_pixel"] = data.spatial[:, 1]
    adata.obsm["coord_xy"] = np.asarray(data.spatial, dtype=np.float32)
    coord_keys = ("x_pixel", "y_pixel", "coord_xy")

    # Parameters from the official BANKSY DLPFC example.
    banksy_dict = initialize_banksy(
        adata,
        coord_keys=coord_keys,
        num_neighbours=6,
        nbr_weight_decay="scaled_gaussian",
        max_m=0,
        plt_edge_hist=False,
        plt_nbr_weights=False,
        plt_agf_angles=False,
        plt_theta=False,
    )
    banksy_dict, _ = generate_banksy_matrix(
        adata, banksy_dict, lambda_list=[0.2], max_m=0
    )
    np.random.seed(seed)
    pca_umap(banksy_dict, pca_dims=[20], plt_remaining_var=False, add_umap=False)
    bank_adata = banksy_dict["scaled_gaussian"][0.2]["adata"]
    embedding = np.asarray(bank_adata.obsm["reduced_pc_20"])
    labels = _tied_gmm(embedding, data.n_clusters, seed)
    np.save(artifact_dir / "embedding.npy", embedding.astype(np.float32))
    return labels, {
        "backend": "official BANKSY representation + tied-GMM (EEE-compatible)",
        "lambda": 0.2,
        "k_geom": 6,
        "max_m": 0,
        "pca_dims": 20,
    }


def run_spagcn(data: BenchmarkData, seed: int, artifact_dir: Path):
    # SpaGCN 1.2.7 predates NumPy 2; these aliases are compatibility only.
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
    if not hasattr(np, "float"):
        np.float = float  # type: ignore[attr-defined]
    if not hasattr(np, "bool"):
        np.bool = bool  # type: ignore[attr-defined]

    import SpaGCN as spg
    import torch

    _seed_everything(seed)
    adata = _adata(data, dense=True)
    adj = spg.calculate_adj_matrix(
        x=data.spatial[:, 0].tolist(),
        y=data.spatial[:, 1].tolist(),
        histology=False,
    )
    l_value = float(spg.search_l(0.5, adj, start=0.01, end=1000, tol=0.01, max_run=100))
    resolution = float(
        spg.search_res(
            adata,
            adj,
            l_value,
            data.n_clusters,
            start=0.7,
            step=0.1,
            tol=5e-3,
            lr=0.05,
            max_epochs=20,
            r_seed=seed,
            t_seed=seed,
            n_seed=seed,
        )
    )
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = spg.SpaGCN()
    model.set_l(l_value)
    model.train(
        adata,
        adj,
        num_pcs=50,
        init_spa=True,
        init="louvain",
        res=resolution,
        tol=5e-3,
        lr=0.05,
        max_epochs=200,
    )
    labels, probabilities = model.predict()
    refined = spg.refine(
        sample_id=adata.obs_names.tolist(),
        pred=np.asarray(labels).tolist(),
        dis=adj,
        shape="hexagon",
    )
    refined = np.asarray(refined)
    np.save(artifact_dir / "probabilities.npy", np.asarray(probabilities, dtype=np.float32))
    return refined, {
        "backend": "official SpaGCN DEC + hexagonal refinement",
        "p": 0.5,
        "l": l_value,
        "resolution": resolution,
        "epochs": 200,
        "pre_refine_k": int(np.unique(labels).size),
    }


def run_stagate(data: BenchmarkData, seed: int, artifact_dir: Path):
    import STAGATE_pyG
    import torch

    _seed_everything(seed)
    adata = _adata(data, dense=False)
    STAGATE_pyG.Cal_Spatial_Net(adata, rad_cutoff=150, model="Radius", verbose=True)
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
    labels = _tied_gmm(embedding, data.n_clusters, seed)
    np.save(artifact_dir / "embedding.npy", embedding.astype(np.float32))
    return labels, {
        "backend": "official STAGATE embedding + tied-GMM (EEE-compatible)",
        "rad_cutoff": 150,
        "epochs": 1000,
        "embedding_dims": int(embedding.shape[1]),
    }


def run_graphst(data: BenchmarkData, seed: int, artifact_dir: Path):
    import torch
    from GraphST.GraphST import GraphST
    from GraphST.utils import refine_label

    _seed_everything(seed)
    adata = _adata(data, dense=False)
    model = GraphST(
        adata,
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        epochs=600,
        random_seed=seed,
        datatype="10X",
    )
    adata = model.train()
    embedding = np.asarray(adata.obsm["emb"])
    pca_dims = min(20, embedding.shape[1], embedding.shape[0] - 1)
    reduced = PCA(n_components=pca_dims, random_state=seed).fit_transform(embedding)
    labels = _tied_gmm(reduced, data.n_clusters, seed)
    adata.obs["domain"] = pd.Categorical(labels.astype(str))
    refined = np.asarray(refine_label(adata, radius=50, key="domain"))
    np.save(artifact_dir / "embedding.npy", embedding.astype(np.float32))
    return refined, {
        "backend": "official GraphST embedding + tied-GMM (EEE-compatible) + refinement",
        "epochs": 600,
        "embedding_dims": int(embedding.shape[1]),
        "cluster_pca_dims": pca_dims,
        "refinement_neighbors": 50,
        "pre_refine_k": int(np.unique(labels).size),
    }


def run_mender(data: BenchmarkData, seed: int, artifact_dir: Path):
    import MENDER
    import scanpy as sc

    _seed_everything(seed)
    adata = _adata(data, dense=False)
    # Official MENDER Visium workflow: expression-defined cell states first.
    sc.pp.pca(adata, n_comps=50, random_state=seed)
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=50, random_state=seed)
    sc.tl.leiden(adata, resolution=2.0, key_added="ct", random_state=seed)
    adata.obs["ct"] = adata.obs["ct"].astype("category")
    state_k = int(adata.obs["ct"].nunique())

    model = MENDER.MENDER_single(adata, ct_obs="ct", verbose=1, random_seed=seed)
    model.set_MENDER_para(n_scales=3, nn_mode="ring", nn_para=6)
    model.run_representation(group_norm=False)
    model.run_clustering_normal(data.n_clusters, run_umap=False)
    labels = model.adata_MENDER.obs["MENDER"].cat.codes.to_numpy(dtype=np.int64)
    np.save(
        artifact_dir / "representation.npy",
        np.asarray(model.adata_MENDER.X, dtype=np.float32),
    )
    return labels, {
        "backend": "official MENDER multiscale context + Leiden",
        "cell_state_resolution": 2.0,
        "cell_state_k": state_k,
        "n_scales": 3,
        "nn_mode": "ring",
        "nn_para": 6,
    }


RUNNERS = {
    "UTAG": run_utag,
    "BANKSY": run_banksy,
    "SpaGCN": run_spagcn,
    "STAGATE": run_stagate,
    "GraphST": run_graphst,
    "MENDER": run_mender,
}


def _run_one(
    method: str,
    data: BenchmarkData,
    seed: int,
    output_dir: Path,
) -> dict[str, object]:
    artifact_dir = output_dir / "artifacts" / method / data.slice_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    labels, metadata = RUNNERS[method](data, seed, artifact_dir)
    elapsed = time.perf_counter() - started
    row = metric_row(method, data, labels, elapsed, seed, **metadata)
    save_run(output_dir, method, data, labels, row)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--slices", nargs="+", default=list(DLPFC_SLICES))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/dlpfc_official_benchmark_20260810"),
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse a completed prediction JSON for the same method and slice.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for slice_id in args.slices:
        data = load_dlpfc(slice_id, args.data_root)
        for method in args.methods:
            print(f"\n===== {method} / {slice_id} / K={data.n_clusters} =====", flush=True)
            try:
                saved_json = args.output_dir / "predictions" / method / f"{slice_id}.json"
                if args.resume and saved_json.exists():
                    row = json.loads(saved_json.read_text(encoding="utf-8"))
                    print("Reusing completed run", saved_json, flush=True)
                else:
                    row = _run_one(method, data, args.seed, args.output_dir)
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)
                write_summary(args.output_dir, rows, "python_official")
            except Exception as exc:
                failure = {
                    "method": method,
                    "dataset": slice_id,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
                failures.append(failure)
                (args.output_dir / "python_official_failures.json").write_text(
                    json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                print(failure["traceback"], flush=True)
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
    if failures:
        (args.output_dir / "python_official_failures.json").write_text(
            json.dumps(failures, ensure_ascii=False, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()

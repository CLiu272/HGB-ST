"""Compute-bounded SpaGCN and GraphST adapters for external ST datasets.

The upstream implementations allocate one or more dense ``N x N`` matrices.
That is unnecessarily expensive for the external benchmark, where all graph
operators are local.  This module keeps the published model losses while
replacing those dense matrices with sparse k-nearest-neighbour operators.

No ground-truth labels are used for fitting or hyper-parameter selection.  The
known number of domains, K, is used only by the clustering step, as it is for
the other benchmark methods.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)
        # More threads slowed the small sparse multiplications on the test host.
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    except ImportError:
        pass


def _directed_knn(spatial: np.ndarray, n_neighbors: int) -> sparse.csr_matrix:
    """Return a directed binary kNN graph without diagonal entries."""
    n_neighbors = min(max(1, int(n_neighbors)), len(spatial) - 1)
    neighbor_model = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(spatial)
    indices = neighbor_model.kneighbors(spatial, return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(len(spatial), dtype=np.int64), n_neighbors)
    cols = indices.reshape(-1).astype(np.int64, copy=False)
    graph = sparse.coo_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(spatial), len(spatial)),
    ).tocsr()
    graph.data[:] = 1.0
    graph.eliminate_zeros()
    return graph


def _symmetric_distance_knn(
    spatial: np.ndarray,
    n_neighbors: int,
) -> sparse.csr_matrix:
    """Return sparse Euclidean distances on the symmetrised kNN support."""
    n_neighbors = min(max(1, int(n_neighbors)), len(spatial) - 1)
    neighbor_model = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(spatial)
    distances, indices = neighbor_model.kneighbors(spatial)
    distances = distances[:, 1:].astype(np.float32, copy=False)
    indices = indices[:, 1:].astype(np.int64, copy=False)
    rows = np.repeat(np.arange(len(spatial), dtype=np.int64), n_neighbors)
    directed = sparse.coo_matrix(
        (distances.reshape(-1), (rows, indices.reshape(-1))),
        shape=(len(spatial), len(spatial)),
    ).tocsr()
    # Euclidean distance is symmetric; maximum retains a one-sided kNN edge.
    result = directed.maximum(directed.T).tocsr()
    result.setdiag(0.0)
    result.eliminate_zeros()
    return result


def _search_sparse_l(
    distances: sparse.csr_matrix,
    target_p: float = 0.5,
    tolerance: float = 1e-5,
) -> tuple[float, float]:
    """SpaGCN's search_l on local nonzero distances instead of a dense matrix."""
    positive = np.asarray(distances.data, dtype=np.float64)
    positive = positive[positive > 0]
    if not len(positive):
        raise ValueError("The spatial kNN distance graph has no positive edges")

    n = distances.shape[0]

    def contribution(length_scale: float) -> float:
        weights = np.exp(-np.square(positive) / (2.0 * length_scale**2))
        return float(weights.sum() / n)

    low = max(float(positive.min()) * 1e-4, 1e-8)
    high = max(float(positive.max()), low * 2.0)
    while contribution(high) < target_p:
        high *= 2.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        current = contribution(middle)
        if abs(current - target_p) <= tolerance:
            return float(middle), float(current)
        if current < target_p:
            low = middle
        else:
            high = middle
    length_scale = 0.5 * (low + high)
    return float(length_scale), contribution(length_scale)


def _torch_sparse(matrix: sparse.spmatrix, device, layout: str = "csr"):
    import torch

    if layout == "csr":
        csr = matrix.tocsr().astype(np.float32)
        crow = torch.from_numpy(csr.indptr.astype(np.int64, copy=False))
        columns = torch.from_numpy(csr.indices.astype(np.int64, copy=False))
        values = torch.from_numpy(csr.data)
        return torch.sparse_csr_tensor(
            crow, columns, values, csr.shape, device=device
        )
    if layout == "coo":
        coo = matrix.tocoo().astype(np.float32)
        indices = torch.from_numpy(
            np.vstack((coo.row, coo.col)).astype(np.int64, copy=False)
        )
        values = torch.from_numpy(coo.data)
        return torch.sparse_coo_tensor(
            indices, values, coo.shape, device=device
        ).coalesce()
    raise ValueError(f"Unsupported sparse layout: {layout}")


def _edge_tensors(matrix: sparse.spmatrix, device):
    """Return row, column, and value tensors for exact edge-list aggregation."""
    import torch

    coo = matrix.tocoo().astype(np.float32)
    rows = torch.as_tensor(coo.row, dtype=torch.long, device=device)
    columns = torch.as_tensor(coo.col, dtype=torch.long, device=device)
    values = torch.as_tensor(coo.data, dtype=torch.float32, device=device)
    return rows, columns, values


def _edge_aggregate(features, rows, columns, values, n_rows: int):
    """Compute sparse_matrix @ features using differentiable edge reduction."""
    import torch

    result = torch.zeros(
        (n_rows, features.shape[1]), dtype=features.dtype, device=features.device
    )
    result.index_add_(0, rows, features[columns] * values.unsqueeze(1))
    return result


def _local_majority_refine(
    labels: np.ndarray,
    spatial: np.ndarray,
    n_neighbors: int,
    mode: str,
) -> np.ndarray:
    """Memory-bounded equivalents of SpaGCN/GraphST spatial refinement."""
    labels = np.asarray(labels).copy()
    if len(labels) <= 1:
        return labels
    if mode == "spagcn_hexagon":
        # Upstream SpaGCN selects the six neighbours plus the spot itself.
        query_k = min(7, len(labels))
        neighbor_model = NearestNeighbors(n_neighbors=query_k).fit(spatial)
        indices = neighbor_model.kneighbors(spatial, return_distance=False)
        refined = labels.copy()
        for spot, neighbors in enumerate(indices):
            values, counts = np.unique(labels[neighbors], return_counts=True)
            own_count = int(counts[values == labels[spot]][0])
            best = int(np.argmax(counts))
            if own_count < 3 and int(counts[best]) > 3:
                refined[spot] = values[best]
        return refined
    if mode == "graphst":
        # GraphST's refine_label excludes self and always assigns the majority.
        query_k = min(max(1, int(n_neighbors)), len(labels) - 1)
        neighbor_model = NearestNeighbors(n_neighbors=query_k + 1).fit(spatial)
        indices = neighbor_model.kneighbors(spatial, return_distance=False)[:, 1:]
        refined = labels.copy()
        for spot, neighbors in enumerate(indices):
            values, counts = np.unique(labels[neighbors], return_counts=True)
            refined[spot] = values[int(np.argmax(counts))]
        return refined
    raise ValueError(f"Unknown refinement mode: {mode}")


def run_spagcn_bounded(data, seed: int, artifact_dir: Path):
    """Train SpaGCN's GCN+DEC loss using a truncated sparse Gaussian kernel."""
    if not hasattr(np, "int"):
        np.int = int  # type: ignore[attr-defined]
    if not hasattr(np, "float"):
        np.float = float  # type: ignore[attr-defined]
    if not hasattr(np, "bool"):
        np.bool = bool  # type: ignore[attr-defined]

    import math
    import torch

    _seed_everything(seed)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    # The official wrapper PCA-transforms its input before the GCN.  Apply the
    # same step to the benchmark's shared PCA50 representation.
    n_components = min(50, data.pca.shape[0] - 1, data.pca.shape[1] - 1)
    features_np = PCA(n_components=n_components).fit_transform(data.pca).astype(
        np.float32, copy=False
    )

    kernel_neighbors = min(15, len(features_np) - 1)
    distances = _symmetric_distance_knn(data.spatial, kernel_neighbors)
    length_scale, achieved_p = _search_sparse_l(distances, target_p=0.5)
    gaussian = distances.copy().astype(np.float32)
    gaussian.data = np.exp(
        -np.square(gaussian.data) / (2.0 * length_scale**2)
    ).astype(np.float32, copy=False)
    gaussian.setdiag(1.0)
    gaussian.eliminate_zeros()
    gaussian = gaussian.tocsr()
    edge_rows, edge_columns, edge_values = _edge_tensors(gaussian, device)
    features = torch.as_tensor(features_np, dtype=torch.float32, device=device)

    class EdgeGCDEC(torch.nn.Module):
        """Sparse-edge form of SpaGCN.models.simple_GC_DEC."""

        def __init__(self, dimensions: int, alpha: float = 0.2):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(dimensions, dimensions))
            self.bias = torch.nn.Parameter(torch.empty(dimensions))
            bound = 1.0 / math.sqrt(dimensions)
            torch.nn.init.uniform_(self.weight, -bound, bound)
            torch.nn.init.uniform_(self.bias, -bound, bound)
            self.nhid = dimensions
            self.alpha = alpha

        def graph_convolution(self, matrix):
            support = torch.mm(matrix, self.weight)
            output = _edge_aggregate(
                support,
                edge_rows,
                edge_columns,
                edge_values,
                len(features_np),
            )
            return output + self.bias

        def forward(self, matrix):
            embedding_here = self.graph_convolution(matrix)
            assignment_here = 1.0 / (
                1.0
                + torch.sum(
                    (embedding_here.unsqueeze(1) - self.mu) ** 2, dim=2
                )
                / self.alpha
                + 1e-8
            )
            assignment_here = assignment_here ** (self.alpha + 1.0) / 2.0
            assignment_here = assignment_here / torch.sum(
                assignment_here, dim=1, keepdim=True
            )
            return embedding_here, assignment_here

        @staticmethod
        def target_distribution(assignment_here):
            target_here = assignment_here**2 / torch.sum(assignment_here, dim=0)
            return target_here / torch.sum(target_here, dim=1, keepdim=True)

        @staticmethod
        def loss_function(target_here, assignment_here):
            return torch.mean(
                torch.sum(
                    target_here
                    * torch.log(target_here / (assignment_here + 1e-6)),
                    dim=1,
                )
            )

    model = EdgeGCDEC(features_np.shape[1]).to(device)
    with torch.no_grad():
        initial_embedding = model.graph_convolution(features).cpu().numpy()
    initial_labels = KMeans(
        n_clusters=data.n_clusters,
        n_init=20,
        random_state=seed,
    ).fit_predict(initial_embedding)

    model.n_clusters = int(data.n_clusters)
    model.mu = torch.nn.Parameter(
        torch.empty(model.n_clusters, model.nhid, dtype=torch.float32, device=device)
    )
    centers = np.vstack(
        [initial_embedding[initial_labels == group].mean(axis=0) for group in range(data.n_clusters)]
    )
    model.mu.data.copy_(torch.as_tensor(centers, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05, weight_decay=0.0)

    max_epochs = 80
    update_interval = 3
    tolerance = 5e-3
    previous = initial_labels
    loss_curve: list[float] = []
    delta_curve: list[float] = []
    model.train()
    target = None
    epochs_run = 0
    for epoch in range(max_epochs):
        if epoch % update_interval == 0:
            with torch.no_grad():
                _, assignment = model(features)
                target = model.target_distribution(assignment).detach()
        assert target is not None
        optimizer.zero_grad()
        embedding, assignment = model(features)
        loss = model.loss_function(target, assignment)
        loss.backward()
        optimizer.step()
        current = torch.argmax(assignment, dim=1).detach().cpu().numpy()
        delta = float(np.mean(current != previous))
        previous = current
        loss_curve.append(float(loss.detach().cpu()))
        delta_curve.append(delta)
        epochs_run = epoch + 1
        if epoch > 0 and (epoch - 1) % update_interval == 0 and delta < tolerance:
            break

    model.eval()
    with torch.no_grad():
        embedding, assignment = model(features)
    dec_labels = torch.argmax(assignment, dim=1).cpu().numpy()
    probabilities = assignment.cpu().numpy()
    raw_labels = dec_labels
    collapse_recovery = "not_needed"
    if np.unique(dec_labels).size < data.n_clusters:
        # DEC can leave an initialized component empty, especially when K is
        # large.  Recover the pre-specified K from the learned z without using
        # evaluation labels or comparing ARI/NMI.
        raw_labels = KMeans(
            n_clusters=data.n_clusters,
            n_init=20,
            random_state=seed,
        ).fit_predict(embedding.cpu().numpy())
        collapse_recovery = "target_K_KMeans_on_final_z"
    refined = raw_labels
    refinement = "none_for_non_lattice"
    refinement_candidate_k = int(np.unique(raw_labels).size)
    if data.platform == "Visium":
        refinement_candidate = _local_majority_refine(
            raw_labels, data.spatial, n_neighbors=6, mode="spagcn_hexagon"
        )
        refinement_candidate_k = int(np.unique(refinement_candidate).size)
        if refinement_candidate_k == data.n_clusters:
            refined = refinement_candidate
            refinement = "hexagon_6nn_sparse_equivalent"
        else:
            refinement = "skipped_because_refinement_removed_target_K_cluster"

    np.save(artifact_dir / "embedding.npy", embedding.cpu().numpy().astype(np.float32))
    np.save(artifact_dir / "probabilities.npy", probabilities.astype(np.float32))
    np.save(artifact_dir / "pre_refine_labels.npy", raw_labels.astype(np.int64))
    np.save(artifact_dir / "dec_labels.npy", dec_labels.astype(np.int64))
    sparse.save_npz(artifact_dir / "gaussian_adjacency.npz", gaussian)
    (artifact_dir / "training_curve.json").write_text(
        json.dumps(
            {"loss": loss_curve, "delta_label": delta_curve},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return refined, {
        "backend": "SpaGCN GCN+DEC compute-bounded sparse adaptation",
        "official_core": "equation-equivalent edge-list implementation of SpaGCN.models.simple_GC_DEC",
        "input": "shared_frozen_preprocessing_PCA50",
        "adaptation_scope": "sparse local Gaussian kernel; known-K KMeans initialization; no search_res retraining",
        "ground_truth_used_for_fitting": False,
        "p": 0.5,
        "achieved_sparse_p": achieved_p,
        "l": length_scale,
        "kernel_neighbors": kernel_neighbors,
        "kernel_nnz": int(gaussian.nnz),
        "kernel_density": float(gaussian.nnz / np.prod(gaussian.shape)),
        "pca_dims": n_components,
        "epochs_requested": max_epochs,
        "epochs_run": epochs_run,
        "learning_rate": 0.05,
        "tolerance": tolerance,
        "initialization": "KMeans_n_init20_target_K",
        "dec_k": int(np.unique(dec_labels).size),
        "collapse_recovery": collapse_recovery,
        "refinement": refinement,
        "refinement_candidate_k": refinement_candidate_k,
        "pre_refine_k": int(np.unique(raw_labels).size),
    }


def _normalised_adjacency(adjacency: sparse.spmatrix) -> sparse.csr_matrix:
    adjacency = adjacency.tocsr().astype(np.float32)
    with_self = adjacency + sparse.identity(adjacency.shape[0], dtype=np.float32)
    row_sum = np.asarray(with_self.sum(axis=1)).reshape(-1)
    inv_sqrt = np.power(np.maximum(row_sum, 1e-12), -0.5)
    scale = sparse.diags(inv_sqrt.astype(np.float32))
    return (scale @ with_self @ scale).tocsr()


def _graphst_epoch_budget(n_spots: int) -> int:
    if n_spots <= 1500:
        return 240
    if n_spots <= 3000:
        return 180
    if n_spots <= 4500:
        return 150
    return 120


def run_graphst_bounded(data, seed: int, artifact_dir: Path):
    """Train GraphST with the upstream sparse encoder and sparse local readout."""
    import torch
    import torch.nn.functional as functional

    _seed_everything(seed)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    features_np = np.asarray(data.pca, dtype=np.float32)
    features = torch.as_tensor(features_np, dtype=torch.float32, device=device)

    graph_neighbors = min(3, len(features_np) - 1)
    directed = _directed_knn(data.spatial, graph_neighbors)
    symmetric = directed.maximum(directed.T).tocsr()
    symmetric.data[:] = 1.0
    readout_graph = directed + sparse.identity(len(features_np), dtype=np.float32)
    normalised = _normalised_adjacency(symmetric)
    adj_rows, adj_columns, adj_values = _edge_tensors(normalised, device)
    read_rows, read_columns, read_values = _edge_tensors(readout_graph, device)
    read_row_sum = torch.zeros(len(features_np), dtype=torch.float32, device=device)
    read_row_sum.index_add_(0, read_rows, read_values)
    read_row_sum = torch.clamp(read_row_sum, min=1.0).unsqueeze(1)

    class EdgeEncoder(torch.nn.Module):
        """Edge-list form of GraphST.model.Encoder_sparse."""

        def __init__(self, input_dimensions: int, output_dimensions: int):
            super().__init__()
            self.weight1 = torch.nn.Parameter(
                torch.empty(input_dimensions, output_dimensions)
            )
            self.weight2 = torch.nn.Parameter(
                torch.empty(output_dimensions, input_dimensions)
            )
            torch.nn.init.xavier_uniform_(self.weight1)
            torch.nn.init.xavier_uniform_(self.weight2)
            self.discriminator = torch.nn.Bilinear(
                output_dimensions, output_dimensions, 1
            )
            torch.nn.init.xavier_uniform_(self.discriminator.weight)
            torch.nn.init.zeros_(self.discriminator.bias)

        def convolve(self, matrix, weight):
            support = torch.mm(matrix, weight)
            return _edge_aggregate(
                support,
                adj_rows,
                adj_columns,
                adj_values,
                len(features_np),
            )

        def local_readout(self, embedding_here):
            summed = _edge_aggregate(
                embedding_here,
                read_rows,
                read_columns,
                read_values,
                len(features_np),
            )
            return functional.normalize(summed / read_row_sum, p=2, dim=1)

        def discriminate(self, context, positive, negative):
            expanded = context.expand_as(positive)
            return torch.cat(
                (
                    self.discriminator(positive, expanded),
                    self.discriminator(negative, expanded),
                ),
                dim=1,
            )

        def forward(self, matrix, augmented):
            hidden = self.convolve(matrix, self.weight1)
            reconstructed = self.convolve(hidden, self.weight2)
            embedding_here = functional.relu(hidden)
            augmented_hidden = self.convolve(augmented, self.weight1)
            augmented_embedding = functional.relu(augmented_hidden)
            context = torch.sigmoid(self.local_readout(embedding_here))
            augmented_context = torch.sigmoid(
                self.local_readout(augmented_embedding)
            )
            positive_logits = self.discriminate(
                context, embedding_here, augmented_embedding
            )
            negative_logits = self.discriminate(
                augmented_context, augmented_embedding, embedding_here
            )
            return hidden, reconstructed, positive_logits, negative_logits

    model = EdgeEncoder(features_np.shape[1], 64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0)
    contrastive_loss = torch.nn.BCEWithLogitsLoss()
    contrastive_labels = torch.cat(
        (
            torch.ones((len(features_np), 1), dtype=torch.float32),
            torch.zeros((len(features_np), 1), dtype=torch.float32),
        ),
        dim=1,
    ).to(device)

    max_epochs = _graphst_epoch_budget(len(features_np))
    losses: list[dict[str, float]] = []
    model.train()
    for epoch in range(max_epochs):
        permutation = torch.as_tensor(
            np.random.permutation(len(features_np)), dtype=torch.long, device=device
        )
        augmented = features[permutation]
        _, reconstructed, positive_logits, negative_logits = model(
            features, augmented
        )
        loss_sl_1 = contrastive_loss(positive_logits, contrastive_labels)
        loss_sl_2 = contrastive_loss(negative_logits, contrastive_labels)
        loss_feature = functional.mse_loss(features, reconstructed)
        loss = 10.0 * loss_feature + loss_sl_1 + loss_sl_2
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == max_epochs:
            losses.append(
                {
                    "epoch": epoch + 1,
                    "total": float(loss.detach().cpu()),
                    "reconstruction": float(loss_feature.detach().cpu()),
                    "contrastive_1": float(loss_sl_1.detach().cpu()),
                    "contrastive_2": float(loss_sl_2.detach().cpu()),
                }
            )

    model.eval()
    with torch.no_grad():
        final_permutation = torch.as_tensor(
            np.random.permutation(len(features_np)), dtype=torch.long, device=device
        )
        _, reconstructed, _, _ = model(features, features[final_permutation])
        embedding = reconstructed.detach().cpu().numpy()
    if data.graphst_datatype in {"Stereo", "Slide"}:
        norms = np.linalg.norm(embedding, axis=1, keepdims=True)
        embedding = embedding / np.maximum(norms, 1e-12)

    pca_dims = min(20, embedding.shape[1], embedding.shape[0] - 1)
    reduced = PCA(n_components=pca_dims, random_state=seed).fit_transform(embedding)
    # A tied-covariance GMM is the direct Python equivalent of mclust EEE and
    # makes the external runner self-contained.  The embedding remains saved
    # so native R/mclust can still be run for the final paper table.
    raw_labels = GaussianMixture(
        n_components=data.n_clusters,
        covariance_type="tied",
        random_state=seed,
        n_init=10,
        max_iter=500,
        reg_covar=1e-6,
    ).fit_predict(reduced)
    refinement_neighbors = min(50, len(raw_labels) - 1)
    refinement_candidate = _local_majority_refine(
        raw_labels,
        data.spatial,
        n_neighbors=refinement_neighbors,
        mode="graphst",
    )
    refinement_candidate_k = int(np.unique(refinement_candidate).size)
    if refinement_candidate_k == data.n_clusters:
        refined = refinement_candidate
        refinement = "50nn_majority"
    else:
        refined = raw_labels
        refinement = "skipped_because_refinement_removed_target_K_cluster"

    np.save(artifact_dir / "embedding.npy", embedding.astype(np.float32))
    np.save(artifact_dir / "cluster_pca.npy", reduced.astype(np.float32))
    np.save(artifact_dir / "pre_refine_labels.npy", raw_labels.astype(np.int64))
    sparse.save_npz(artifact_dir / "spatial_adjacency.npz", symmetric)
    (artifact_dir / "training_curve.json").write_text(
        json.dumps(losses, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return refined, {
        "backend": "GraphST compute-bounded sparse adaptation + tied GMM + refinement",
        "official_core": "equation-equivalent edge-list implementation of GraphST.model.Encoder_sparse",
        "input": "shared_frozen_preprocessing_PCA50",
        "adaptation_scope": "sparse kNN adjacency and mathematically equivalent sparse local readout",
        "ground_truth_used_for_fitting": False,
        "source_datatype": data.graphst_datatype,
        "encoder_path": "sparse_for_all_external_platforms",
        "graph_neighbors": graph_neighbors,
        "graph_nnz": int(symmetric.nnz),
        "graph_density": float(symmetric.nnz / np.prod(symmetric.shape)),
        "epochs_upstream_default": 600,
        "epochs_run": max_epochs,
        "epoch_budget_rule": "N<=1500:240; N<=3000:180; N<=4500:150; otherwise:120",
        "learning_rate": 0.001,
        "alpha_reconstruction": 10.0,
        "beta_contrastive": 1.0,
        "embedding_dims": int(embedding.shape[1]),
        "cluster_pca_dims": pca_dims,
        "cluster_backend": "GaussianMixture_tied_n_init10_target_K",
        "native_R_mclust_embedding_saved": True,
        "refinement_neighbors": refinement_neighbors,
        "refinement": refinement,
        "refinement_candidate_k": refinement_candidate_k,
        "pre_refine_k": int(np.unique(raw_labels).size),
    }

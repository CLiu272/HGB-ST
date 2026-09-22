"""Granular-ball clustering with KMeans initialization and DEC refinement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


@dataclass
class ClusterResult:
    labels: np.ndarray
    probabilities: np.ndarray
    centers: np.ndarray
    representation_name: str
    selection_scores: dict[str, float]
    candidate_labels: dict[str, np.ndarray] | None = None


def cluster_embeddings(
    representation_features: np.ndarray,
    edge_index: np.ndarray,
    n_clusters: int,
    edge_weight: np.ndarray | None = None,
    ball_sizes: np.ndarray | None = None,
    use_ball_size_weights: bool = False,
    dec_iterations: int = 20,
    dec_learning_rate: float = 0.01,
    dec_spatial_weight: float = 0.05,
    potts_iterations: int = 0,
    potts_strength: float = 0.50,
    potts_temperature: float = 1.0,
    seed: int = 0,
    device: str = "cpu",
    representation_name: str = "expression",
) -> ClusterResult:
    """Cluster one fixed expression-derived granular-ball representation."""
    embedding = np.asarray(representation_features, dtype=np.float32)
    if embedding.ndim != 2 or len(embedding) < int(n_clusters):
        raise ValueError(
            "representation_features must be 2-D with at least n_clusters rows"
        )
    estimator = KMeans(n_clusters=int(n_clusters), n_init=30, random_state=int(seed))
    sample_weight = ball_sizes if use_ball_size_weights else None
    estimator.fit(embedding, sample_weight=sample_weight)
    initial_labels = estimator.labels_.astype(np.int64, copy=False)
    labels, probabilities, centers = _dec_refine(
        embedding,
        estimator.cluster_centers_,
        edge_index,
        dec_iterations,
        dec_learning_rate,
        dec_spatial_weight,
        device,
    )
    if int(potts_iterations) > 0:
        probabilities = potts_refine_probabilities(
            probabilities,
            edge_index,
            edge_weight=edge_weight,
            iterations=int(potts_iterations),
            strength=float(potts_strength),
            temperature=float(potts_temperature),
        )
        labels = probabilities.argmax(axis=1)
    if len(np.unique(labels)) != int(n_clusters):
        labels = initial_labels
        distance = np.sum(
            (embedding[:, None, :] - estimator.cluster_centers_[None, :, :]) ** 2,
            axis=2,
        )
        probabilities = np.exp(-distance - (-distance).max(axis=1, keepdims=True))
        probabilities /= np.maximum(probabilities.sum(axis=1, keepdims=True), 1e-8)
        centers = estimator.cluster_centers_
    if len(np.unique(labels)) > 1 and len(embedding) > int(n_clusters):
        silhouette = float(silhouette_score(embedding, labels))
    else:
        silhouette = -1.0
    coherence = _spatial_coherence(labels, edge_index)
    score = silhouette + 0.15 * coherence
    return ClusterResult(
        labels=np.asarray(labels, dtype=np.int64),
        probabilities=np.asarray(probabilities, dtype=np.float32),
        centers=np.asarray(centers, dtype=np.float32),
        representation_name=str(representation_name),
        selection_scores={str(representation_name): score},
        candidate_labels={
            str(representation_name): np.asarray(labels, dtype=np.int64).copy()
        },
    )


def potts_refine_probabilities(
    probabilities: np.ndarray,
    edge_index: np.ndarray,
    edge_weight: np.ndarray | None = None,
    iterations: int = 5,
    strength: float = 0.50,
    temperature: float = 1.0,
) -> np.ndarray:
    """Mean-field Potts refinement with the initial posterior as unary evidence.

    The update is deterministic and parameter-free in the learning sense. It
    promotes neighboring balls with strong graph edges to share posterior mass
    while restarting from the original expression-derived evidence each step.
    """
    initial = np.asarray(probabilities, dtype=np.float32)
    if initial.ndim != 2:
        raise ValueError("probabilities must be a nodes-by-clusters matrix")
    initial = initial / np.maximum(initial.sum(axis=1, keepdims=True), 1e-8)
    if float(strength) < 0:
        raise ValueError("potts_strength must be non-negative")
    if float(temperature) <= 0:
        raise ValueError("potts_temperature must be positive")
    steps = max(0, int(iterations))
    if steps == 0 or float(strength) == 0:
        return initial.copy()

    edges = np.asarray(edge_index, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("edge_index must have shape (2, n_edges)")
    if edge_weight is None:
        weights = np.ones(edges.shape[1], dtype=np.float32)
    else:
        weights = np.asarray(edge_weight, dtype=np.float32)
        if len(weights) != edges.shape[1]:
            raise ValueError("edge_index/edge_weight shapes are inconsistent")
    source, target = edges
    keep = source != target
    adjacency = sparse.coo_matrix(
        (weights[keep], (source[keep], target[keep])),
        shape=(len(initial), len(initial)),
    ).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    transition = sparse.diags(1.0 / np.maximum(degree, 1e-8)) @ adjacency
    unary = np.log(np.maximum(initial, 1e-8))
    current = initial.copy()
    for _ in range(steps):
        neighbour_support = np.asarray(transition @ current, dtype=np.float32)
        logits = (unary + float(strength) * neighbour_support) / float(temperature)
        logits -= logits.max(axis=1, keepdims=True)
        current = np.exp(logits)
        current /= np.maximum(current.sum(axis=1, keepdims=True), 1e-8)
    return current.astype(np.float32)


def _spatial_coherence(labels: np.ndarray, edge_index: np.ndarray) -> float:
    source, target = edge_index
    keep = source != target
    if not np.any(keep):
        return 1.0
    return float(np.mean(labels[source[keep]] == labels[target[keep]]))


def _dec_refine(
    embedding: np.ndarray,
    initial_centers: np.ndarray,
    edge_index: np.ndarray,
    iterations: int,
    learning_rate: float,
    spatial_weight: float,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = torch.as_tensor(embedding, dtype=torch.float32, device=device)
    centers = torch.nn.Parameter(torch.as_tensor(initial_centers, dtype=torch.float32, device=device))
    edges = torch.as_tensor(edge_index, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam([centers], lr=float(learning_rate))
    for _ in range(max(0, int(iterations))):
        distance = torch.sum((x[:, None, :] - centers[None, :, :]) ** 2, dim=2)
        q = (1.0 + distance).pow(-1)
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
        with torch.no_grad():
            target = (q**2) / q.sum(dim=0, keepdim=True).clamp_min(1e-8)
            target = target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)
        kl = torch.sum(target * torch.log((target + 1e-8) / (q + 1e-8))) / x.shape[0]
        source, destination = edges
        keep = source != destination
        smooth = torch.mean((q[source[keep]] - q[destination[keep]]) ** 2) if keep.any() else q.new_tensor(0.0)
        loss = kl + float(spatial_weight) * smooth
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        distance = torch.sum((x[:, None, :] - centers[None, :, :]) ** 2, dim=2)
        q = (1.0 + distance).pow(-1)
        q = q / q.sum(dim=1, keepdim=True).clamp_min(1e-8)
    probabilities = q.cpu().numpy()
    return probabilities.argmax(axis=1), probabilities, centers.detach().cpu().numpy()

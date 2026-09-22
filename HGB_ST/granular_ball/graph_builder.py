"""Build expression-spatial graphs used by multilevel GWEP and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from .ball import GranularBall
from .hierarchy import GranularBallHierarchy


@dataclass
class GraphData:
    level: int
    x: np.ndarray
    edge_index: np.ndarray
    edge_weight: np.ndarray
    centers: np.ndarray
    sizes: np.ndarray


def build_level_graph(
    balls: list[GranularBall],
    n_neighbors: int = 8,
    alpha: float = 0.7,
) -> GraphData:
    if not balls:
        raise ValueError("Cannot build a graph without granular balls")
    level = balls[0].level
    # The ordinary mean initializes graph topology and is the exact ablation
    # anchor. The runner may replace GraphData.x with the corresponding GWEP
    # feature after all level graphs have been built. There is no graph neural
    # network in the current framework.
    x = np.stack([ball.center_expression for ball in balls]).astype(np.float32)
    centers = np.stack([ball.center_position for ball in balls]).astype(np.float32)
    center_expression = normalize(np.stack([ball.center_expression for ball in balls]))
    sizes = np.asarray([ball.size for ball in balls], dtype=np.float32)

    if len(balls) == 1:
        return GraphData(
            level,
            x,
            np.asarray([[0], [0]], dtype=np.int64),
            np.asarray([1.0], dtype=np.float32),
            centers,
            sizes,
        )

    k = max(1, min(int(n_neighbors), len(balls) - 1))
    distances, indices = NearestNeighbors(n_neighbors=k + 1).fit(centers).kneighbors(centers)
    neighbor_distances = distances[:, 1:].reshape(-1)
    sigma = max(float(np.median(neighbor_distances)), 1e-6)
    pairs: dict[tuple[int, int], float] = {}
    for source in range(len(balls)):
        for distance, target in zip(distances[source, 1:], indices[source, 1:]):
            expression_similarity = float(np.clip(center_expression[source] @ center_expression[target], -1, 1))
            expression_similarity = 0.5 * (expression_similarity + 1.0)
            spatial_similarity = float(np.exp(-0.5 * (distance / sigma) ** 2))
            weight = float(alpha * expression_similarity + (1.0 - alpha) * spatial_similarity)
            pairs[(source, int(target))] = max(pairs.get((source, int(target)), 0.0), weight)
            pairs[(int(target), source)] = max(pairs.get((int(target), source), 0.0), weight)
    for node in range(len(balls)):
        pairs[(node, node)] = 1.0
    edge_index = np.asarray(list(pairs.keys()), dtype=np.int64).T
    edge_weight = np.asarray(list(pairs.values()), dtype=np.float32)
    return GraphData(level, x, edge_index, edge_weight, centers, sizes)


def build_hierarchical_graphs(
    hierarchy: GranularBallHierarchy,
    n_neighbors: int = 8,
    alpha: float = 0.7,
    include_spot_level: bool = False,
) -> dict[int, GraphData]:
    first_level = 0 if include_spot_level else 1
    return {
        level: build_level_graph(balls, n_neighbors=n_neighbors, alpha=alpha)
        for level, balls in hierarchy.levels.items()
        if level >= first_level
    }

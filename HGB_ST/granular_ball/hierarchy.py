"""Bottom-up spatially constrained granular-ball hierarchy construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import normalize

from .ball import GranularBall


@dataclass
class GranularBallHierarchy:
    levels: dict[int, list[GranularBall]]
    assignments: dict[int, np.ndarray]
    parent_maps: dict[int, np.ndarray]

    @property
    def depth(self) -> int:
        return max(self.levels)

    def level_sizes(self) -> dict[int, int]:
        return {level: len(balls) for level, balls in self.levels.items()}


def _make_balls(
    level: int,
    assignment: np.ndarray,
    features: np.ndarray,
    positions: np.ndarray,
    global_spatial_scale: float,
) -> list[GranularBall]:
    balls: list[GranularBall] = []
    normalized_features = normalize(features)
    for ball_id in range(int(assignment.max()) + 1):
        members = np.flatnonzero(assignment == ball_id)
        local_features = features[members]
        local_positions = positions[members]
        center_expression = local_features.mean(axis=0).astype(np.float32)
        variance = local_features.var(axis=0).astype(np.float32)
        center_position = local_positions.mean(axis=0).astype(np.float32)
        distance = np.linalg.norm(local_positions - center_position, axis=1)
        radius = float(np.max(distance)) if len(distance) else 0.0

        center_norm = normalize(center_expression.reshape(1, -1))[0]
        cosine = normalized_features[members] @ center_norm
        expression_uncertainty = float(np.clip(np.mean(1.0 - cosine), 0.0, 2.0) / 2.0)
        compactness = float(np.clip(np.mean(distance) / max(global_spatial_scale, 1e-6), 0.0, 1.0))
        boundary_score = float(np.clip(0.8 * expression_uncertainty + 0.2 * compactness, 0.0, 1.0))
        feature_vector = np.concatenate(
            [
                center_expression,
                variance,
                np.asarray([radius / max(global_spatial_scale, 1e-6), boundary_score], dtype=np.float32),
            ]
        ).astype(np.float32)
        balls.append(
            GranularBall(
                id=ball_id,
                level=level,
                member_indices=members.astype(np.int64),
                center_expression=center_expression,
                center_position=center_position,
                radius=radius,
                boundary_score=boundary_score,
                feature_vector=feature_vector,
            )
        )
    return balls


def _merge_entities(
    centers: np.ndarray,
    expressions: np.ndarray,
    target_count: int,
    spatial_neighbors: int,
    expression_weight: float,
) -> np.ndarray:
    """Merge neighboring entities using constrained Ward variance minimization.

    Ward clustering is an explicitly bottom-up merge.  Spatial connectivity
    prevents non-local chains, while the small expression term makes ties near
    biological boundaries prefer expression-homogeneous merges.
    """
    n_entities = len(centers)
    if target_count >= n_entities:
        return np.arange(n_entities, dtype=np.int64)
    n_neighbors = max(1, min(int(spatial_neighbors), n_entities - 1))
    connectivity = kneighbors_graph(centers, n_neighbors=n_neighbors, mode="connectivity")
    connectivity = connectivity.maximum(connectivity.T)
    expression_scale = float(expression_weight) / np.sqrt(max(expressions.shape[1], 1))
    merge_features = np.concatenate([centers, expressions * expression_scale], axis=1)
    labels = AgglomerativeClustering(
        n_clusters=int(target_count),
        connectivity=connectivity,
        linkage="ward",
    ).fit_predict(merge_features)
    # sklearn label numbering is stable but not spatially ordered.  Reindexing
    # makes saved hierarchy artifacts deterministic and easier to inspect.
    unique = np.unique(labels)
    order = sorted(unique, key=lambda label: tuple(np.mean(centers[labels == label], axis=0)))
    remap = np.empty(len(unique), dtype=np.int64)
    for new, old in enumerate(order):
        remap[int(old)] = new
    return remap[labels]


def build_hierarchy(
    features: np.ndarray,
    spatial: np.ndarray,
    target_counts: Iterable[int] = (400, 100, 25),
    spatial_neighbors: int = 8,
    expression_weight: float = 0.05,
) -> GranularBallHierarchy:
    """Construct level 0 spots and nested fine-to-coarse granular balls."""
    features = np.asarray(features, dtype=np.float32)
    spatial = np.asarray(spatial, dtype=np.float32)
    n_spots = len(features)
    if n_spots < 3:
        raise ValueError("At least three spots are required to construct a hierarchy")

    global_scale = float(np.linalg.norm(np.ptp(spatial, axis=0)))
    assignments: dict[int, np.ndarray] = {0: np.arange(n_spots, dtype=np.int64)}
    levels: dict[int, list[GranularBall]] = {
        0: _make_balls(0, assignments[0], features, spatial, global_scale)
    }
    parent_maps: dict[int, np.ndarray] = {}
    previous_assignment = assignments[0]

    for level, requested_count in enumerate(target_counts, start=1):
        current_balls = levels[level - 1]
        if len(current_balls) <= 2:
            break
        target_count = max(2, min(int(requested_count), len(current_balls) - 1))
        centers = np.stack([ball.center_position for ball in current_balls])
        expressions = np.stack([ball.center_expression for ball in current_balls])
        parent_labels = _merge_entities(
            centers,
            expressions,
            target_count,
            spatial_neighbors,
            expression_weight,
        )
        parent_maps[level - 1] = parent_labels.astype(np.int64)
        new_assignment = parent_labels[previous_assignment]
        assignments[level] = new_assignment
        new_balls = _make_balls(level, new_assignment, features, spatial, global_scale)
        levels[level] = new_balls

        for child_id, parent_id in enumerate(parent_labels):
            current_balls[child_id].parent = int(parent_id)
            new_balls[int(parent_id)].children.append(child_id)
        previous_assignment = new_assignment

    return GranularBallHierarchy(levels=levels, assignments=assignments, parent_maps=parent_maps)


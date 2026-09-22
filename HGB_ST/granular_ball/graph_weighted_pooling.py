"""Parameter-free graph-weighted expression pooling for granular balls.

GWEP uses an induced graph inside every parent ball.  It first mixes each
child with its same-ball graph neighbours, then pools children according to
graph support, expression consistency and (above L1) child size.  A residual
anchor keeps the representation close to the ordinary expression mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import sparse

from .hierarchy import GranularBallHierarchy


@dataclass
class BallRepresentationResult:
    """Multilevel granular-ball representations and interpretable GWEP state."""

    mode: str
    features: dict[int, np.ndarray]
    attention_weights: dict[int, np.ndarray]
    internal_support: dict[int, np.ndarray]
    diagnostics: dict[str, float]


def _weighted_group_mean(
    features: np.ndarray,
    assignment: np.ndarray,
    weights: np.ndarray,
    n_groups: int,
) -> np.ndarray:
    result = np.zeros((n_groups, features.shape[1]), dtype=np.float64)
    denominator = np.zeros(n_groups, dtype=np.float64)
    np.add.at(result, assignment, features * weights[:, None])
    np.add.at(denominator, assignment, weights)
    result /= np.maximum(denominator[:, None], 1e-12)
    return result.astype(np.float32)


def _cosine_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    numerator = np.sum(left * right, axis=1)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return numerator / np.maximum(denominator, 1e-8)


def _induced_graph_pool(
    child_features: np.ndarray,
    assignment: np.ndarray,
    anchors: np.ndarray,
    edge_index: np.ndarray,
    edge_weight: np.ndarray,
    child_sizes: np.ndarray,
    message_weight: float,
    neighbor_weight: float,
    temperature: float,
    centrality_power: float,
    size_power: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Pool child nodes into parents using only within-parent graph edges."""
    children = np.asarray(child_features, dtype=np.float32)
    groups = np.asarray(assignment, dtype=np.int64)
    anchors = np.asarray(anchors, dtype=np.float32)
    edges = np.asarray(edge_index, dtype=np.int64)
    weights = np.asarray(edge_weight, dtype=np.float32)
    sizes = np.asarray(child_sizes, dtype=np.float32)
    n_children = len(children)
    n_groups = len(anchors)

    if children.ndim != 2 or anchors.ndim != 2:
        raise ValueError("child_features and anchors must be 2-D")
    if children.shape[1] != anchors.shape[1]:
        raise ValueError("child_features and anchors must have the same width")
    if len(groups) != n_children or len(sizes) != n_children:
        raise ValueError("assignment and child_sizes must match child_features")
    if np.any(groups < 0) or np.any(groups >= n_groups):
        raise ValueError("assignment contains an invalid parent index")
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] != len(weights):
        raise ValueError("edge_index/edge_weight shapes are inconsistent")

    source, target = edges
    same_parent = groups[source] == groups[target]
    induced = sparse.coo_matrix(
        (weights[same_parent], (source[same_parent], target[same_parent])),
        shape=(n_children, n_children),
    ).tocsr()
    # Guarantee a self-message even for a child whose graph neighbours all lie
    # across its granular-ball boundary.
    missing_diagonal = (induced.diagonal() <= 0).astype(np.float32)
    if np.any(missing_diagonal):
        induced = induced + sparse.diags(missing_diagonal)
    degree = np.asarray(induced.sum(axis=1)).reshape(-1)
    transition = sparse.diags(1.0 / np.maximum(degree, 1e-8)) @ induced
    neighbour_message = np.asarray(transition @ children, dtype=np.float32)
    mixed_children = (
        (1.0 - float(neighbor_weight)) * children
        + float(neighbor_weight) * neighbour_message
    )

    # Boundary-safe graph support excludes self-loops. A node without any
    # non-self edge receives neutral support instead of being discarded.
    non_self = source != target
    total_degree = np.bincount(
        source[non_self], weights=weights[non_self], minlength=n_children
    )
    internal_degree = np.bincount(
        source[same_parent & non_self],
        weights=weights[same_parent & non_self],
        minlength=n_children,
    )
    support = np.ones(n_children, dtype=np.float32)
    connected = total_degree > 1e-12
    support[connected] = (
        internal_degree[connected] / np.maximum(total_degree[connected], 1e-12)
    ).astype(np.float32)
    support = np.clip(support, 1e-6, 1.0)

    consistency = _cosine_rows(children, anchors[groups])
    logits = consistency / float(temperature)
    logits += float(centrality_power) * np.log(support)
    logits += float(size_power) * np.log(np.maximum(sizes, 1e-6))

    attention = np.zeros(n_children, dtype=np.float32)
    pooled = np.zeros_like(anchors, dtype=np.float32)
    normalized_entropy: list[float] = []
    for group_id in range(n_groups):
        members = np.flatnonzero(groups == group_id)
        if len(members) == 0:
            raise ValueError(f"granular ball {group_id} has no child nodes")
        local_logits = logits[members]
        local_logits = local_logits - np.max(local_logits)
        local_attention = np.exp(local_logits)
        local_attention /= np.maximum(local_attention.sum(), 1e-12)
        attention[members] = local_attention.astype(np.float32)
        pooled[group_id] = np.sum(
            local_attention[:, None] * mixed_children[members], axis=0
        )
        if len(members) > 1:
            entropy = -np.sum(local_attention * np.log(np.maximum(local_attention, 1e-12)))
            normalized_entropy.append(float(entropy / np.log(len(members))))
        else:
            normalized_entropy.append(0.0)

    representation = (
        (1.0 - float(message_weight)) * anchors
        + float(message_weight) * pooled
    ).astype(np.float32)
    relative_shift = np.linalg.norm(representation - anchors, axis=1) / np.maximum(
        np.linalg.norm(anchors, axis=1), 1e-8
    )
    cosine_shift = 1.0 - _cosine_rows(representation, anchors)
    diagnostics = {
        "mean_internal_support": float(np.mean(support)),
        "mean_attention_entropy": float(np.mean(normalized_entropy)),
        "mean_relative_shift": float(np.mean(relative_shift)),
        "mean_cosine_shift": float(np.mean(cosine_shift)),
    }
    return representation, attention, support, diagnostics


def build_ball_representations(
    hierarchy: GranularBallHierarchy,
    level_graphs: dict[int, Any],
    spot_features: np.ndarray,
    spot_edge_index: np.ndarray,
    spot_edge_weight: np.ndarray,
    mode: str = "gwep",
    message_weight: float = 0.50,
    neighbor_weight: float = 0.50,
    temperature: float = 0.20,
    centrality_power: float = 1.0,
    child_size_power: float = 1.0,
) -> BallRepresentationResult:
    """Create mean or graph-weighted expression features at every ball level.

    L1 pools spots on the induced spot graph. L2/L3 recursively pool child-ball
    GWEP features on induced child-ball graphs. No labels or trainable weights
    are used.
    """
    selected_mode = str(mode).lower()
    if selected_mode not in {"mean", "gwep"}:
        raise ValueError("ball_representation.mode must be 'mean' or 'gwep'")
    for name, value in {
        "message_weight": message_weight,
        "neighbor_weight": neighbor_weight,
    }.items():
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} must lie in [0, 1]")
    if float(temperature) <= 0:
        raise ValueError("temperature must be positive")
    if float(centrality_power) < 0 or float(child_size_power) < 0:
        raise ValueError("centrality_power and child_size_power must be non-negative")

    spots = np.asarray(spot_features, dtype=np.float32)
    if spots.ndim != 2 or len(spots) != len(hierarchy.assignments[0]):
        raise ValueError("spot_features must contain one 2-D row per spot")

    if selected_mode == "mean":
        features = {
            level: np.stack([ball.center_expression for ball in hierarchy.levels[level]])
            .astype(np.float32)
            for level in sorted(level_graphs)
        }
        return BallRepresentationResult("mean", features, {}, {}, {})

    features: dict[int, np.ndarray] = {}
    attention_weights: dict[int, np.ndarray] = {}
    internal_support: dict[int, np.ndarray] = {}
    diagnostics: dict[str, float] = {}

    child_features = spots
    child_edges = np.asarray(spot_edge_index, dtype=np.int64)
    child_edge_weight = np.asarray(spot_edge_weight, dtype=np.float32)
    child_sizes = np.ones(len(spots), dtype=np.float32)
    for level in sorted(level_graphs):
        if level == 1:
            assignment = np.asarray(hierarchy.assignments[1], dtype=np.int64)
            size_power = 0.0
        else:
            assignment = np.asarray(hierarchy.parent_maps[level - 1], dtype=np.int64)
            size_power = float(child_size_power)

        n_balls = len(hierarchy.levels[level])
        # The anchor is always the ordinary mean in the same undiffused input
        # space. This makes the graph contribution an explicit residual.
        anchors = _weighted_group_mean(
            spots,
            np.asarray(hierarchy.assignments[level], dtype=np.int64),
            np.ones(len(spots), dtype=np.float32),
            n_balls,
        )
        representation, attention, support, level_diagnostics = _induced_graph_pool(
            child_features,
            assignment,
            anchors,
            child_edges,
            child_edge_weight,
            child_sizes,
            message_weight=float(message_weight),
            neighbor_weight=float(neighbor_weight),
            temperature=float(temperature),
            centrality_power=float(centrality_power),
            size_power=size_power,
        )
        features[level] = representation
        attention_weights[level] = attention
        internal_support[level] = support
        diagnostics.update(
            {f"L{level}_{key}": value for key, value in level_diagnostics.items()}
        )

        child_features = representation
        child_edges = np.asarray(level_graphs[level].edge_index, dtype=np.int64)
        child_edge_weight = np.asarray(level_graphs[level].edge_weight, dtype=np.float32)
        child_sizes = np.asarray(level_graphs[level].sizes, dtype=np.float32)

    return BallRepresentationResult(
        "gwep", features, attention_weights, internal_support, diagnostics
    )

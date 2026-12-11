"""Propagate granular-ball cluster labels back to spots."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


@dataclass
class ExpressionAssignmentResult:
    """Spot-to-ball relations computed in one shared expression feature space."""

    assignment_matrix: np.ndarray
    candidate_indices: np.ndarray


@dataclass
class BoundaryScoreResult:
    """Graph-gradient boundary score and component arrays."""

    scores: np.ndarray
    probability_gradient: np.ndarray
    label_cut: np.ndarray
    expression_contrast: np.ndarray


@dataclass
class ProbabilityDiffusionResult:
    """Refined spot posteriors and posterior-guided edge gates."""

    labels: np.ndarray
    probabilities: np.ndarray
    edge_gate: np.ndarray
    edge_jsd: np.ndarray
    edge_reliability: np.ndarray
    node_confidence: np.ndarray
    jsd_scale: float
    confidence_scale: float


def expression_spot_ball_assignments(
    spot_features: np.ndarray,
    ball_expression: np.ndarray,
    spot_spatial: np.ndarray,
    ball_spatial: np.ndarray,
    hard_assignment: np.ndarray | None = None,
    n_candidates: int = 5,
    temperature: float = 0.20,
) -> ExpressionAssignmentResult:
    """Build a parameter-free relation using only expression cosine similarity.

    Spatial KNN limits the candidate granular balls. The score itself contains
    no GAT embedding, learned projection, MLP, boundary statistic, truth label
    or fixed membership prior. ``ball_expression`` may be an ordinary mean or
    a GWEP representation. The hierarchy's hard L1 membership is retained as
    one candidate so every spot can vote for its own granular ball.
    """
    spots = np.asarray(spot_features, dtype=np.float32)
    balls = np.asarray(ball_expression, dtype=np.float32)
    spot_xy = np.asarray(spot_spatial, dtype=np.float32)
    ball_xy = np.asarray(ball_spatial, dtype=np.float32)
    if spots.ndim != 2 or balls.ndim != 2:
        raise ValueError("spot_features and ball_expression must be 2-D")
    if spots.shape[1] != balls.shape[1]:
        raise ValueError("spot_features and ball_expression must have the same width")
    if len(spots) != len(spot_xy) or len(balls) != len(ball_xy):
        raise ValueError("expression and coordinate arrays have inconsistent lengths")
    if len(balls) == 0:
        raise ValueError("at least one granular ball is required")
    if float(temperature) <= 0:
        raise ValueError("temperature must be positive")

    k = max(1, min(int(n_candidates), len(balls)))
    candidate = NearestNeighbors(n_neighbors=k).fit(ball_xy).kneighbors(
        spot_xy, return_distance=False
    )
    if hard_assignment is not None:
        hard = np.asarray(hard_assignment, dtype=np.int64)
        if len(hard) != len(spots):
            raise ValueError("hard_assignment must contain one ball index per spot")
        if np.any(hard < 0) or np.any(hard >= len(balls)):
            raise ValueError("hard_assignment contains an invalid ball index")
        for index, target_ball in enumerate(hard):
            if target_ball not in candidate[index]:
                candidate[index, -1] = target_ball

    normalized_spots = spots / np.maximum(
        np.linalg.norm(spots, axis=1, keepdims=True), 1e-8
    )
    normalized_balls = balls / np.maximum(
        np.linalg.norm(balls, axis=1, keepdims=True), 1e-8
    )
    scores = np.sum(
        normalized_spots[:, None, :] * normalized_balls[candidate], axis=2
    )
    scores = scores / float(temperature)
    scores -= scores.max(axis=1, keepdims=True)
    local = np.exp(scores)
    local /= np.maximum(local.sum(axis=1, keepdims=True), 1e-8)
    assignment = np.zeros((len(spots), len(balls)), dtype=np.float32)
    rows = np.repeat(np.arange(len(spots)), k)
    np.add.at(assignment, (rows, candidate.reshape(-1)), local.reshape(-1))
    assignment /= np.maximum(assignment.sum(axis=1, keepdims=True), 1e-8)
    return ExpressionAssignmentResult(
        assignment_matrix=assignment,
        candidate_indices=candidate.astype(np.int64, copy=False),
    )


def propagate_labels(
    ball_labels: np.ndarray,
    assignment_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    ball_labels = np.asarray(ball_labels, dtype=np.int64)
    n_clusters = int(ball_labels.max()) + 1
    one_hot = np.eye(n_clusters, dtype=np.float32)[ball_labels]
    return propagate_probabilities(one_hot, assignment_matrix)


def propagate_probabilities(
    ball_probabilities: np.ndarray,
    assignment_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Propagate soft granular-ball class probabilities to spots."""
    ball_probabilities = np.asarray(ball_probabilities, dtype=np.float32)
    if ball_probabilities.ndim != 2:
        raise ValueError("ball_probabilities must be a balls-by-clusters matrix")
    ball_probabilities /= np.maximum(
        ball_probabilities.sum(axis=1, keepdims=True), 1e-8
    )
    assignment = np.asarray(assignment_matrix, dtype=np.float32)
    if assignment.ndim != 2 or assignment.shape[1] != len(ball_probabilities):
        raise ValueError("assignment_matrix must be spots-by-balls")
    spot_probabilities = assignment @ ball_probabilities
    spot_probabilities /= np.maximum(spot_probabilities.sum(axis=1, keepdims=True), 1e-8)
    return spot_probabilities.argmax(axis=1), spot_probabilities


def spatial_label_diffusion(
    spot_labels: np.ndarray,
    edge_index: np.ndarray,
    edge_weight: np.ndarray,
    iterations: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine hard spot labels by label-free random-walk diffusion.

    The initial partition remains the only signal: no ground-truth labels are
    used.  Row-normalized spatial edge weights propagate class probabilities
    locally, reducing isolated granular-ball boundary artifacts.
    """
    labels = np.asarray(spot_labels, dtype=np.int64)
    n_clusters = int(labels.max()) + 1
    probabilities = np.eye(n_clusters, dtype=np.float32)[labels]
    steps = max(0, int(iterations))
    if steps == 0:
        return labels.copy(), probabilities

    edges = np.asarray(edge_index, dtype=np.int64)
    weights = np.asarray(edge_weight, dtype=np.float32)
    if edges.shape[0] != 2 or edges.shape[1] != len(weights):
        raise ValueError("edge_index/edge_weight shapes are inconsistent")
    adjacency = sparse.coo_matrix(
        (weights, (edges[0], edges[1])),
        shape=(len(labels), len(labels)),
    ).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    transition = sparse.diags(1.0 / np.maximum(degree, 1e-8)) @ adjacency
    for _ in range(steps):
        probabilities = np.asarray(transition @ probabilities, dtype=np.float32)
    probabilities /= np.maximum(probabilities.sum(axis=1, keepdims=True), 1e-8)
    return probabilities.argmax(axis=1), probabilities


def spatial_probability_diffusion(
    probabilities: np.ndarray,
    edge_index: np.ndarray,
    edge_weight: np.ndarray,
    iterations: int = 0,
    restart_probability: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Diffuse soft spot labels while retaining expression-derived evidence."""
    initial = np.asarray(probabilities, dtype=np.float32)
    if initial.ndim != 2:
        raise ValueError("probabilities must be a spots-by-clusters matrix")
    initial = initial / np.maximum(initial.sum(axis=1, keepdims=True), 1e-8)
    steps = max(0, int(iterations))
    restart = float(restart_probability)
    if not 0.0 <= restart <= 1.0:
        raise ValueError("restart_probability must lie in [0, 1]")
    if steps == 0:
        return initial.argmax(axis=1), initial.copy()
    edges = np.asarray(edge_index, dtype=np.int64)
    weights = np.asarray(edge_weight, dtype=np.float32)
    if edges.shape[0] != 2 or edges.shape[1] != len(weights):
        raise ValueError("edge_index/edge_weight shapes are inconsistent")
    adjacency = sparse.coo_matrix(
        (weights, (edges[0], edges[1])), shape=(len(initial), len(initial))
    ).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    transition = sparse.diags(1.0 / np.maximum(degree, 1e-8)) @ adjacency
    current = initial.copy()
    for _ in range(steps):
        current = restart * initial + (1.0 - restart) * np.asarray(
            transition @ current, dtype=np.float32
        )
    current /= np.maximum(current.sum(axis=1, keepdims=True), 1e-8)
    return current.argmax(axis=1), current


def posterior_guided_probability_diffusion(
    probabilities: np.ndarray,
    edge_index: np.ndarray,
    edge_weight: np.ndarray,
    iterations: int = 6,
    restart_probability: float = 0.25,
    warmup_iterations: int = 2,
    edge_strength: float = 1.0,
    scale_quantile: float = 0.90,
    min_edge_gate: float = 0.05,
    confidence_power: float = 0.0,
    confidence_quantile: float = 0.90,
    confidence_floor: float = 0.25,
) -> ProbabilityDiffusionResult:
    """Diffuse probabilities on a posterior-anisotropic spatial graph.

    A short isotropic warm-up supplies a stable guide posterior. Spatial edges
    crossing a large Jensen-Shannon posterior gradient are then down-weighted:

    ``gate_ij = floor + (1-floor) * exp(-strength * R_ij * JSD_ij / scale)``.

    ``R_ij`` is an optional confidence reliability: a cross-posterior edge is
    strongly suppressed only when both endpoints have reliable posteriors.
    The scales use robust unlabeled quantiles. Ground-truth labels and
    expression annotations are never used. Setting ``edge_strength=0`` exactly
    recovers ordinary restart diffusion; setting ``confidence_power=0`` exactly
    recovers the round-2 posterior gate.
    """
    initial = np.asarray(probabilities, dtype=np.float32)
    if initial.ndim != 2:
        raise ValueError("probabilities must be a spots-by-clusters matrix")
    initial = initial / np.maximum(initial.sum(axis=1, keepdims=True), 1e-8)
    steps = max(0, int(iterations))
    warmup = max(0, min(int(warmup_iterations), steps))
    restart = float(restart_probability)
    strength = float(edge_strength)
    quantile = float(scale_quantile)
    floor = float(min_edge_gate)
    confidence_exponent = float(confidence_power)
    confidence_q = float(confidence_quantile)
    reliability_floor = float(confidence_floor)
    if not 0.0 <= restart <= 1.0:
        raise ValueError("restart_probability must lie in [0, 1]")
    if strength < 0:
        raise ValueError("edge_strength must be non-negative")
    if not 0.0 < quantile <= 1.0:
        raise ValueError("scale_quantile must lie in (0, 1]")
    if not 0.0 <= floor <= 1.0:
        raise ValueError("min_edge_gate must lie in [0, 1]")
    if confidence_exponent < 0:
        raise ValueError("confidence_power must be non-negative")
    if not 0.0 < confidence_q <= 1.0:
        raise ValueError("confidence_quantile must lie in (0, 1]")
    if not 0.0 <= reliability_floor <= 1.0:
        raise ValueError("confidence_floor must lie in [0, 1]")
    edges = np.asarray(edge_index, dtype=np.int64)
    weights = np.asarray(edge_weight, dtype=np.float32)
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] != len(weights):
        raise ValueError("edge_index/edge_weight shapes are inconsistent")

    shape = (len(initial), len(initial))

    def transition_from(local_weights: np.ndarray) -> sparse.csr_matrix:
        adjacency = sparse.coo_matrix(
            (local_weights, (edges[0], edges[1])), shape=shape
        ).tocsr()
        degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
        return sparse.diags(1.0 / np.maximum(degree, 1e-8)) @ adjacency

    base_transition = transition_from(weights)
    current = initial.copy()
    for _ in range(warmup):
        current = restart * initial + (1.0 - restart) * np.asarray(
            base_transition @ current, dtype=np.float32
        )

    source, target = edges
    left = current[source]
    right = current[target]
    middle = 0.5 * (left + right)
    edge_jsd = 0.5 * np.sum(
        left * (np.log(np.maximum(left, 1e-8)) - np.log(np.maximum(middle, 1e-8))),
        axis=1,
    )
    edge_jsd += 0.5 * np.sum(
        right
        * (np.log(np.maximum(right, 1e-8)) - np.log(np.maximum(middle, 1e-8))),
        axis=1,
    )
    edge_jsd = np.clip(edge_jsd / np.log(2.0), 0.0, 1.0).astype(np.float32)
    posterior_entropy = -np.sum(
        current * np.log(np.maximum(current, 1e-8)), axis=1
    ) / np.log(max(current.shape[1], 2))
    raw_confidence = np.clip(1.0 - posterior_entropy, 0.0, 1.0)
    confidence_scale = float(np.quantile(raw_confidence, confidence_q))
    node_confidence = np.clip(
        raw_confidence / max(confidence_scale, 1e-8), 0.0, 1.0
    ).astype(np.float32)
    nonself = source != target
    scale_values = edge_jsd[nonself]
    jsd_scale = (
        float(np.quantile(scale_values, quantile)) if len(scale_values) else 0.0
    )
    effective_scale = max(jsd_scale, 1e-8)
    edge_confidence = np.sqrt(
        np.maximum(node_confidence[source] * node_confidence[target], 0.0)
    )
    if confidence_exponent == 0.0:
        edge_reliability = np.ones_like(edge_jsd, dtype=np.float32)
    else:
        edge_reliability = reliability_floor + (1.0 - reliability_floor) * np.power(
            edge_confidence, confidence_exponent
        )
        edge_reliability = np.asarray(edge_reliability, dtype=np.float32)
    edge_reliability[~nonself] = 1.0
    edge_gate = floor + (1.0 - floor) * np.exp(
        -strength * edge_reliability * edge_jsd / effective_scale
    )
    edge_gate = np.asarray(edge_gate, dtype=np.float32)
    edge_gate[~nonself] = 1.0
    guided_transition = transition_from(weights * edge_gate)
    for _ in range(steps - warmup):
        current = restart * initial + (1.0 - restart) * np.asarray(
            guided_transition @ current, dtype=np.float32
        )
    current /= np.maximum(current.sum(axis=1, keepdims=True), 1e-8)
    return ProbabilityDiffusionResult(
        labels=current.argmax(axis=1),
        probabilities=current,
        edge_gate=edge_gate,
        edge_jsd=edge_jsd,
        edge_reliability=edge_reliability,
        node_confidence=node_confidence,
        jsd_scale=jsd_scale,
        confidence_scale=confidence_scale,
    )


def boundary_probability(
    assignment_matrix: np.ndarray,
    ball_labels: np.ndarray | None = None,
) -> np.ndarray:
    probabilities = np.asarray(assignment_matrix, dtype=np.float32)
    if ball_labels is not None:
        labels = np.asarray(ball_labels, dtype=np.int64)
        one_hot = np.eye(int(labels.max()) + 1, dtype=np.float32)[labels]
        probabilities = probabilities @ one_hot
    nonzero = np.count_nonzero(probabilities > 0, axis=1)
    entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-12)), axis=1)
    normalizer = np.log(np.maximum(nonzero, 2))
    return np.clip(entropy / normalizer, 0.0, 1.0).astype(np.float32)


def graph_boundary_score(
    probabilities: np.ndarray,
    spot_features: np.ndarray,
    edge_index: np.ndarray,
    edge_weight: np.ndarray,
    probability_weight: float = 1.00,
    cut_weight: float = 0.00,
    expression_weight: float = 0.00,
) -> BoundaryScoreResult:
    """Detect boundaries from local posterior and expression discontinuities.

    The primary score is the Jensen-Shannon posterior gradient. Predicted-label
    graph cut and cosine expression contrast remain optional diagnostic terms.
    Ground-truth annotations never enter this score.
    """
    posterior = np.asarray(probabilities, dtype=np.float32)
    features = np.asarray(spot_features, dtype=np.float32)
    edges = np.asarray(edge_index, dtype=np.int64)
    weights = np.asarray(edge_weight, dtype=np.float32)
    if posterior.ndim != 2 or features.ndim != 2:
        raise ValueError("probabilities and spot_features must be 2-D")
    if len(posterior) != len(features):
        raise ValueError("probabilities and spot_features have different lengths")
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] != len(weights):
        raise ValueError("edge_index/edge_weight shapes are inconsistent")
    component_weights = np.asarray(
        [probability_weight, cut_weight, expression_weight], dtype=np.float32
    )
    if np.any(component_weights < 0) or float(component_weights.sum()) <= 0:
        raise ValueError("boundary component weights must be non-negative with positive sum")
    component_weights /= component_weights.sum()

    posterior = posterior / np.maximum(posterior.sum(axis=1, keepdims=True), 1e-8)
    source, target = edges
    keep = source != target
    source = source[keep]
    target = target[keep]
    local_weight = weights[keep]
    degree = np.bincount(source, weights=local_weight, minlength=len(posterior))

    left = posterior[source]
    right = posterior[target]
    middle = 0.5 * (left + right)
    js = 0.5 * np.sum(
        left * (np.log(np.maximum(left, 1e-8)) - np.log(np.maximum(middle, 1e-8))),
        axis=1,
    )
    js += 0.5 * np.sum(
        right
        * (np.log(np.maximum(right, 1e-8)) - np.log(np.maximum(middle, 1e-8))),
        axis=1,
    )
    js = np.clip(js / np.log(2.0), 0.0, 1.0)

    labels = posterior.argmax(axis=1)
    cut = (labels[source] != labels[target]).astype(np.float32)
    normalized = features / np.maximum(
        np.linalg.norm(features, axis=1, keepdims=True), 1e-8
    )
    expression = np.clip(
        0.5 * (1.0 - np.sum(normalized[source] * normalized[target], axis=1)),
        0.0,
        1.0,
    )

    def aggregate(values: np.ndarray) -> np.ndarray:
        total = np.bincount(
            source,
            weights=local_weight * np.asarray(values, dtype=np.float32),
            minlength=len(posterior),
        )
        return (total / np.maximum(degree, 1e-8)).astype(np.float32)

    probability_gradient = aggregate(js)
    label_cut = aggregate(cut)
    expression_contrast = aggregate(expression)
    score = (
        component_weights[0] * probability_gradient
        + component_weights[1] * label_cut
        + component_weights[2] * expression_contrast
    )
    return BoundaryScoreResult(
        scores=np.clip(score, 0.0, 1.0).astype(np.float32),
        probability_gradient=probability_gradient,
        label_cut=label_cut,
        expression_contrast=expression_contrast,
    )

"""Closed-form posterior fusion over granular-ball hierarchy levels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .clustering import ClusterResult


@dataclass
class HierarchicalConsensusResult:
    """Final L1 partition and diagnostics for hierarchical posterior fusion."""

    labels: np.ndarray
    probabilities: np.ndarray
    aligned_level_labels: dict[int, np.ndarray]
    fine_to_level: dict[int, np.ndarray]
    level_agreement: dict[int, float]
    final_level_agreement: dict[int, float]
    coarse_level_weights: dict[int, float]
    hierarchy_weight: float
    changed_fraction: float
    mean_probability_shift: float
    consistency_before: float
    consistency_after: float


def _normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(probabilities, dtype=np.float32)
    return probabilities / np.maximum(probabilities.sum(axis=1, keepdims=True), 1e-8)


def _fine_to_ancestor(
    n_fine: int,
    target_level: int,
    parent_maps: dict[int, np.ndarray],
) -> np.ndarray:
    ancestor = np.arange(n_fine, dtype=np.int64)
    for child_level in range(1, int(target_level)):
        if child_level not in parent_maps:
            raise ValueError(f"missing parent map for level {child_level}")
        ancestor = np.asarray(parent_maps[child_level], dtype=np.int64)[ancestor]
    return ancestor


def _align_to_fine_labels(
    fine_labels: np.ndarray,
    coarse_result: ClusterResult,
    fine_to_coarse: np.ndarray,
    fine_sizes: np.ndarray,
    n_clusters: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Align an arbitrary coarse cluster permutation to the L1 label space."""
    contingency = np.zeros((n_clusters, n_clusters), dtype=np.float64)
    coarse_at_fine = np.asarray(coarse_result.labels, dtype=np.int64)[fine_to_coarse]
    for coarse_label, fine_label, weight in zip(coarse_at_fine, fine_labels, fine_sizes):
        contingency[int(coarse_label), int(fine_label)] += float(weight)
    row_ind, col_ind = linear_sum_assignment(-contingency)
    mapping = np.full(n_clusters, -1, dtype=np.int64)
    mapping[row_ind] = col_ind
    for coarse_label in np.flatnonzero(mapping < 0):
        mapping[coarse_label] = int(np.argmax(contingency[coarse_label]))

    aligned_labels = mapping[np.asarray(coarse_result.labels, dtype=np.int64)]
    coarse_probabilities = _normalize_probabilities(coarse_result.probabilities)
    aligned_probabilities = np.zeros_like(coarse_probabilities)
    for coarse_label, fine_label in enumerate(mapping):
        aligned_probabilities[:, int(fine_label)] += coarse_probabilities[:, coarse_label]
    aligned_probabilities = _normalize_probabilities(aligned_probabilities)
    agreement = float(
        np.average(
            aligned_labels[fine_to_coarse] == fine_labels,
            weights=np.asarray(fine_sizes, dtype=np.float64),
        )
    )
    return aligned_labels, aligned_probabilities, agreement


def _weighted_label_agreement(
    fine_labels: np.ndarray,
    level_labels: dict[int, np.ndarray],
    fine_to_level: dict[int, np.ndarray],
    fine_sizes: np.ndarray,
) -> dict[int, float]:
    agreement = {1: 1.0}
    for level, labels in level_labels.items():
        if level == 1:
            continue
        agreement[level] = float(
            np.average(labels[fine_to_level[level]] == fine_labels, weights=fine_sizes)
        )
    return agreement


def _consistency_error(
    agreement: dict[int, float], level_weights: dict[int, float]
) -> float:
    present = [level for level in agreement if level != 1 and level in level_weights]
    if not present:
        return 0.0
    weights = np.asarray([level_weights[level] for level in present], dtype=np.float64)
    errors = np.asarray([1.0 - agreement[level] for level in present], dtype=np.float64)
    return float(np.average(errors, weights=weights))


def build_hierarchical_consensus(
    level_results: dict[int, ClusterResult],
    parent_maps: dict[int, np.ndarray],
    fine_sizes: np.ndarray,
    hierarchy_weight: float = 0.025,
) -> HierarchicalConsensusResult:
    """Fuse aligned multiscale posteriors into the fine-level posterior.

    Coarse cluster identities are aligned to L1 by size-weighted Hungarian
    matching. Their posteriors are lifted to fine balls through the known
    ancestor maps and averaged uniformly. The returned posterior is the single
    closed-form update

    ``(1 - hierarchy_weight) * E1 + hierarchy_weight * mean(lifted E2:EL)``.

    No uncertainty gate, reliability transform, conflict rule, or iterative
    message-passing step is used.
    """
    if 1 not in level_results:
        raise ValueError("level_results must contain fine level 1")
    if not 0.0 <= float(hierarchy_weight) <= 1.0:
        raise ValueError("hierarchy_weight must lie in [0, 1]")

    fine_result = level_results[1]
    fine_labels = np.asarray(fine_result.labels, dtype=np.int64)
    fine_evidence = _normalize_probabilities(fine_result.probabilities)
    sizes = np.asarray(fine_sizes, dtype=np.float32)
    n_fine = len(fine_labels)
    n_clusters = fine_evidence.shape[1]
    if len(sizes) != n_fine:
        raise ValueError("fine_sizes must contain one value per fine ball")

    aligned_level_labels: dict[int, np.ndarray] = {1: fine_labels.copy()}
    aligned_evidence: dict[int, np.ndarray] = {1: fine_evidence.copy()}
    fine_to_level: dict[int, np.ndarray] = {1: np.arange(n_fine, dtype=np.int64)}
    initial_agreement: dict[int, float] = {1: 1.0}

    for level in sorted(level_results):
        if level == 1:
            continue
        ancestor = _fine_to_ancestor(n_fine, level, parent_maps)
        aligned_labels, aligned_probabilities, agreement = _align_to_fine_labels(
            fine_labels,
            level_results[level],
            ancestor,
            sizes,
            n_clusters,
        )
        aligned_level_labels[level] = aligned_labels
        aligned_evidence[level] = aligned_probabilities
        fine_to_level[level] = ancestor
        initial_agreement[level] = agreement

    active_levels = [level for level in sorted(aligned_evidence) if level != 1]
    if not active_levels:
        return HierarchicalConsensusResult(
            labels=fine_labels.copy(),
            probabilities=fine_evidence.copy(),
            aligned_level_labels=aligned_level_labels,
            fine_to_level=fine_to_level,
            level_agreement=initial_agreement,
            final_level_agreement=initial_agreement.copy(),
            coarse_level_weights={},
            hierarchy_weight=0.0,
            changed_fraction=0.0,
            mean_probability_shift=0.0,
            consistency_before=0.0,
            consistency_after=0.0,
        )

    level_weight = 1.0 / len(active_levels)
    coarse_level_weights = {level: level_weight for level in active_levels}
    lifted_coarse_evidence = np.zeros_like(fine_evidence)
    for level in active_levels:
        lifted_coarse_evidence += (
            level_weight * aligned_evidence[level][fine_to_level[level]]
        )

    weight = float(hierarchy_weight)
    probabilities = _normalize_probabilities(
        (1.0 - weight) * fine_evidence + weight * lifted_coarse_evidence
    )
    labels = probabilities.argmax(axis=1).astype(np.int64)
    final_agreement = _weighted_label_agreement(
        labels,
        aligned_level_labels,
        fine_to_level,
        sizes,
    )
    return HierarchicalConsensusResult(
        labels=labels,
        probabilities=np.asarray(probabilities, dtype=np.float32),
        aligned_level_labels=aligned_level_labels,
        fine_to_level=fine_to_level,
        level_agreement=initial_agreement,
        final_level_agreement=final_agreement,
        coarse_level_weights=coarse_level_weights,
        hierarchy_weight=weight,
        changed_fraction=float(np.average(labels != fine_labels, weights=sizes)),
        mean_probability_shift=float(
            np.average(np.abs(probabilities - fine_evidence).sum(axis=1), weights=sizes)
        ),
        consistency_before=_consistency_error(initial_agreement, coarse_level_weights),
        consistency_after=_consistency_error(final_agreement, coarse_level_weights),
    )

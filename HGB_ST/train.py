"""End-to-end GAT-free hierarchical granular-ball clustering runner.

Example
-------
python -m HGB_ST.train --config HGB_ST/config.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)

from HGB_ST.granular_ball import (
    BallRepresentationResult,
    build_ball_representations,
    build_hierarchical_graphs,
    build_hierarchy,
)
from HGB_ST.datasets import load_crc_codex_sample
from HGB_ST.models.clustering import ClusterResult, cluster_embeddings
from HGB_ST.models.hierarchical_consensus import (
    HierarchicalConsensusResult,
    build_hierarchical_consensus,
)
from HGB_ST.preprocessing import SpatialData, load_spatial_data, preprocess_data
from HGB_ST.propagation import (
    BoundaryScoreResult,
    ProbabilityDiffusionResult,
    boundary_probability,
    expression_spot_ball_assignments,
    graph_boundary_score,
    posterior_guided_probability_diffusion,
    propagate_probabilities,
    spatial_probability_diffusion,
)
from HGB_ST.visualization import create_result_figures


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_synthetic_data(seed: int = 0, n_spots: int = 600, n_genes: int = 120) -> SpatialData:
    """Generate curved spatial bands for a quick installation smoke test."""
    rng = np.random.default_rng(seed)
    side = int(np.ceil(np.sqrt(n_spots)))
    gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, side), np.linspace(-2.5, 2.5, side))
    spatial = np.column_stack([gx.reshape(-1), gy.reshape(-1)])[:n_spots]
    spatial += rng.normal(0, 0.025, size=spatial.shape)
    warped_y = spatial[:, 1] + 0.35 * np.sin(1.2 * spatial[:, 0])
    labels = np.digitize(warped_y, [-1.5, -0.7, 0.0, 0.75, 1.5]).astype(np.int64)
    n_clusters = int(labels.max()) + 1
    signatures = rng.gamma(1.5, 1.0, size=(n_clusters, n_genes))
    for cluster in range(n_clusters):
        start = cluster * (n_genes // n_clusters)
        stop = min(n_genes, start + n_genes // n_clusters)
        signatures[cluster, start:stop] += 5.0
    rate = np.maximum(
        signatures[labels] * rng.lognormal(0, 0.15, (n_spots, 1)), 0.05
    )
    expression = rng.poisson(rate).astype(np.float32)
    return SpatialData(
        expression=expression,
        spatial=spatial.astype(np.float32),
        labels=labels,
        obs_names=np.asarray([f"synthetic_{i}" for i in range(n_spots)]),
        label_names=[f"domain_{i}" for i in range(n_clusters)],
    )


def _spatial_coherence(labels: np.ndarray, edge_index: np.ndarray) -> float:
    source, target = edge_index
    keep = source != target
    return float(np.mean(labels[source[keep]] == labels[target[keep]])) if np.any(keep) else 1.0


def _macro_f1_with_optimal_matching(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
) -> float:
    """Macro-F1 after the label permutation used in spatial-domain benchmarks."""
    true_values = np.unique(true_labels)
    predicted_values = np.unique(predicted_labels)
    overlap = np.zeros((len(predicted_values), len(true_values)), dtype=np.int64)
    for row, predicted in enumerate(predicted_values):
        for column, truth in enumerate(true_values):
            overlap[row, column] = np.sum(
                (predicted_labels == predicted) & (true_labels == truth)
            )
    rows, columns = linear_sum_assignment(-overlap)
    mapping = {
        predicted_values[row]: true_values[column]
        for row, column in zip(rows, columns)
    }
    unmatched_label = int(np.max(true_values)) + 1
    aligned = np.asarray(
        [mapping.get(value, unmatched_label) for value in predicted_labels]
    )
    return float(
        f1_score(
            true_labels,
            aligned,
            labels=true_values,
            average="macro",
            zero_division=0,
        )
    )


def evaluate_result(
    true_labels: np.ndarray | None,
    spot_labels: np.ndarray,
    ball_representation: np.ndarray,
    ball_labels: np.ndarray,
    spot_edges: np.ndarray,
    boundary: np.ndarray,
    n_spots: int,
    n_fine_balls: int,
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "n_spots": float(n_spots),
        "n_fine_balls": float(n_fine_balls),
        "compression_ratio": float(n_spots / n_fine_balls),
        "spatial_coherence": _spatial_coherence(spot_labels, spot_edges),
    }
    if len(np.unique(ball_labels)) > 1 and len(ball_representation) > len(
        np.unique(ball_labels)
    ):
        metrics["ball_silhouette"] = float(
            silhouette_score(ball_representation, ball_labels)
        )
    if true_labels is not None:
        true_labels = np.asarray(true_labels)
        metrics["ARI"] = float(adjusted_rand_score(true_labels, spot_labels))
        metrics["NMI"] = float(normalized_mutual_info_score(true_labels, spot_labels))
        metrics["AMI"] = float(adjusted_mutual_info_score(true_labels, spot_labels))
        metrics["macro_F1"] = _macro_f1_with_optimal_matching(true_labels, spot_labels)
        source, target = spot_edges
        keep = source != target
        truth_boundary = np.zeros(len(true_labels), dtype=bool)
        mismatch = true_labels[source[keep]] != true_labels[target[keep]]
        truth_boundary[source[keep][mismatch]] = True
        truth_boundary[target[keep][mismatch]] = True
        if truth_boundary.any() and (~truth_boundary).any():
            metrics["boundary_AUROC"] = float(
                roc_auc_score(truth_boundary.astype(int), boundary)
            )
    return metrics


def _level_representation(graph: Any, spatial_feature_weight: float) -> np.ndarray:
    """Expression anchor with an optional low-weight coordinate prior."""
    expression = np.asarray(graph.x, dtype=np.float32)
    spatial_weight = float(spatial_feature_weight)
    if spatial_weight < 0:
        raise ValueError("clustering.spatial_feature_weight must be non-negative")
    if spatial_weight == 0:
        return expression
    return np.concatenate(
        [expression, spatial_weight * np.asarray(graph.centers, dtype=np.float32)],
        axis=1,
    )


def _cluster_all_levels(
    hierarchy: Any,
    graphs: dict[int, Any],
    n_clusters: int,
    config: dict[str, Any],
    seed: int,
    device: str,
    representation_family: str,
) -> tuple[dict[int, ClusterResult], dict[int, np.ndarray]]:
    clustering = config["clustering"]
    spatial_weight = float(clustering.get("spatial_feature_weight", 0.0))
    results: dict[int, ClusterResult] = {}
    representations: dict[int, np.ndarray] = {}
    for level in sorted(graphs):
        if len(hierarchy.levels[level]) < int(n_clusters):
            print(
                f"skip L{level}: {len(hierarchy.levels[level])} balls < "
                f"{n_clusters} clusters",
                flush=True,
            )
            continue
        representation = _level_representation(graphs[level], spatial_weight)
        representations[level] = representation
        results[level] = cluster_embeddings(
            representation,
            graphs[level].edge_index,
            n_clusters=n_clusters,
            edge_weight=graphs[level].edge_weight,
            ball_sizes=graphs[level].sizes,
            use_ball_size_weights=bool(clustering.get("use_ball_size_weights", False)),
            dec_iterations=int(clustering.get("dec_iterations", 0)),
            dec_learning_rate=float(clustering.get("dec_learning_rate", 0.01)),
            dec_spatial_weight=float(clustering.get("dec_spatial_weight", 0.05)),
            potts_iterations=int(clustering.get("potts_iterations", 0)),
            potts_strength=float(clustering.get("potts_strength", 0.50)),
            potts_temperature=float(clustering.get("potts_temperature", 1.0)),
            seed=int(clustering.get("seed", seed)),
            device=device,
            representation_name=f"{representation_family}_spatial_L{level}",
        )
    if 1 not in results:
        raise ValueError("L1 must contain at least clustering.n_clusters granular balls")
    return results, representations


def _save_outputs(
    output: Path,
    obs_names: np.ndarray,
    spot_labels: np.ndarray,
    boundary: np.ndarray,
    ball_labels: np.ndarray,
    ball_representation: np.ndarray,
    metrics: dict[str, Any],
    hierarchy: Any,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with (output / "spot_clusters.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["spot", "hgb_st_cluster", "boundary_score", "boundary_probability"]
        )
        writer.writerows(zip(obs_names, spot_labels, boundary, boundary))
    with (output / "ball_clusters.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ball_id", "cluster", "size"])
        writer.writerows(
            (ball.id, int(ball_labels[ball.id]), ball.size) for ball in hierarchy.levels[1]
        )
    # Keep the old filename as a compatibility alias, but record explicitly
    # that the array is expression(+spatial), not a learned GAT embedding.
    np.save(output / "fine_ball_representation.npy", ball_representation)
    np.save(output / "fine_ball_embedding.npy", ball_representation)
    hierarchy_summary = {
        str(level): [ball.summary() for ball in balls]
        for level, balls in hierarchy.levels.items()
    }
    with (output / "hierarchy.json").open("w", encoding="utf-8") as handle:
        json.dump(hierarchy_summary, handle, indent=2)
    with (output / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    with (output / "metrics.txt").open("w", encoding="utf-8") as handle:
        for key, value in metrics.items():
            if isinstance(value, float):
                handle.write(f"{key}: {value:.6f}\n")
            else:
                handle.write(f"{key}: {value}\n")
    with (output / "model_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "architecture": metrics["pipeline_mode"],
                "gat_used": False,
                "trainable_encoder": False,
                "encoder_parameters": 0,
                "final_representation": metrics["representation"],
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )


def run_pipeline(
    config: dict[str, Any],
    synthetic: bool = False,
    data_override: SpatialData | None = None,
    save_outputs: bool = True,
) -> dict[str, Any]:
    started = time.time()
    seed = int(config.get("seed", 0))
    set_seed(seed)
    torch.set_num_threads(max(1, int(config.get("torch_num_threads", 1))))
    device = str(config.get("device", "auto"))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU", flush=True)
        device = "cpu"

    pipeline_mode = str(
        config.get("pipeline", {}).get("mode", "hierarchical_expression")
    ).lower()
    if pipeline_mode not in {"hierarchical_expression", "hierarchical_gwep", "no_gat"}:
        raise ValueError(
            "This working version is GAT-free; pipeline.mode must be "
            "'hierarchical_expression' or 'hierarchical_gwep'"
        )

    if data_override is not None:
        data = data_override
    elif synthetic:
        data = make_synthetic_data(seed=seed)
    else:
        data_config = config["data"]
        path = data_config.get("path")
        if not path:
            raise ValueError("Set data.path in config.yaml or use --data/--synthetic")
        data_format = str(data_config.get("format", "anndata")).lower()
        if data_format in {"crc_codex", "crc"}:
            sample_id = data_config.get("sample_id")
            if not sample_id:
                raise ValueError("CRC CODEX input requires data.sample_id")
            data = load_crc_codex_sample(
                path,
                str(sample_id),
                drop_unannotated=bool(data_config.get("drop_unannotated", True)),
                max_cells=data_config.get("max_spots"),
                seed=seed,
                feature_mode=str(data_config.get("feature_mode", "protein")),
                exclude_nuclear_dyes=bool(
                    data_config.get("exclude_nuclear_dyes", False)
                ),
                nuclear_dye_policy=str(
                    data_config.get("nuclear_dye_policy", "include")
                ),
            )
        else:
            data = load_spatial_data(
                path,
                label_key=data_config.get("label_key"),
                max_spots=data_config.get("max_spots"),
                seed=seed,
            )
    print(
        f"loaded {data.expression.shape[0]} spots x {data.expression.shape[1]} genes",
        flush=True,
    )

    processed = preprocess_data(data, seed=seed, **config["preprocessing"])
    target_counts = list(config["hierarchy"]["target_counts"])
    if synthetic:
        target_counts = [min(90, len(processed.features) // 4), 24, 8]
    hierarchy = build_hierarchy(
        processed.features,
        processed.spatial_scaled,
        target_counts=target_counts,
        spatial_neighbors=int(config["hierarchy"]["spatial_neighbors"]),
        expression_weight=float(config["hierarchy"]["expression_weight"]),
    )
    print(f"hierarchy sizes: {hierarchy.level_sizes()}", flush=True)
    graphs = build_hierarchical_graphs(
        hierarchy,
        n_neighbors=int(config["graph"]["n_neighbors"]),
        alpha=float(config["graph"]["alpha"]),
    )

    representation_config = config.get("ball_representation", {})
    representation_mode = str(representation_config.get("mode", "mean")).lower()
    if representation_mode == "mean":
        # Exact legacy ablation: ordinary ball means and spot queries must use
        # the same post-preprocessing feature space.
        representation_input_name = "features"
        representation_spot_features = processed.features
    else:
        representation_input_name = str(
            representation_config.get("input", "pca")
        ).lower()
        if representation_input_name == "pca":
            representation_spot_features = processed.pca_features
        elif representation_input_name == "features":
            representation_spot_features = processed.features
        else:
            raise ValueError("ball_representation.input must be 'pca' or 'features'")
    ball_representations: BallRepresentationResult = build_ball_representations(
        hierarchy,
        graphs,
        representation_spot_features,
        processed.spot_edge_index,
        processed.spot_edge_weight,
        mode=representation_mode,
        message_weight=float(representation_config.get("message_weight", 0.50)),
        neighbor_weight=float(representation_config.get("neighbor_weight", 0.50)),
        temperature=float(representation_config.get("temperature", 0.20)),
        centrality_power=float(representation_config.get("centrality_power", 1.0)),
        child_size_power=float(representation_config.get("child_size_power", 1.0)),
    )
    for level, representation in ball_representations.features.items():
        graphs[level].x = representation
    print(
        f"ball representation: {ball_representations.mode} "
        f"input={representation_input_name}",
        flush=True,
    )

    requested_clusters = config["clustering"]["n_clusters"]
    if isinstance(requested_clusters, str) and requested_clusters.lower() == "auto":
        if processed.labels is None:
            raise ValueError("clustering.n_clusters='auto' requires an evaluation label column")
        n_clusters = int(len(np.unique(processed.labels)))
    else:
        n_clusters = int(requested_clusters)
    if synthetic:
        n_clusters = len(np.unique(data.labels))

    hierarchy_level_results, level_representations = _cluster_all_levels(
        hierarchy,
        graphs,
        n_clusters,
        config,
        seed,
        device,
        representation_family=(
            "gwep_expression" if ball_representations.mode == "gwep" else "expression"
        ),
    )
    fine_result = hierarchy_level_results[1]
    hierarchy_config = config.get("hierarchical_consensus", {})
    consensus: HierarchicalConsensusResult | None = None
    if bool(hierarchy_config.get("enabled", True)):
        consensus = build_hierarchical_consensus(
            hierarchy_level_results,
            hierarchy.parent_maps,
            graphs[1].sizes,
            hierarchy_weight=float(hierarchy_config.get("hierarchy_weight", 0.025)),
        )
        cluster_result = ClusterResult(
            labels=consensus.labels,
            probabilities=consensus.probabilities,
            centers=fine_result.centers,
            representation_name=(
                "hierarchical_gwep_consensus"
                if ball_representations.mode == "gwep"
                else "hierarchical_expression_consensus"
            ),
            selection_scores=fine_result.selection_scores,
            candidate_labels=fine_result.candidate_labels,
        )
    else:
        cluster_result = fine_result
    print(
        f"clustering representation: {cluster_result.representation_name} ",
        f"levels={sorted(hierarchy_level_results)}",
        flush=True,
    )

    fine_balls = hierarchy.levels[1]
    fine_expression = ball_representations.features[1]
    propagation_config = config.get("propagation", {})
    assignment_result = expression_spot_ball_assignments(
        representation_spot_features,
        fine_expression,
        processed.spatial_scaled,
        graphs[1].centers,
        hard_assignment=hierarchy.assignments[1],
        n_candidates=int(propagation_config.get("n_candidates", 5)),
        temperature=float(propagation_config.get("temperature", 0.20)),
    )
    spot_labels, spot_probabilities = propagate_probabilities(
        cluster_result.probabilities,
        assignment_result.assignment_matrix,
    )
    label_diffusion_iterations = int(propagation_config.get("diffusion_iterations", 0))
    diffusion_mode = str(propagation_config.get("diffusion_mode", "isotropic")).lower()
    diffusion_result: ProbabilityDiffusionResult | None = None
    if diffusion_mode == "posterior_guided":
        diffusion_result = posterior_guided_probability_diffusion(
            spot_probabilities,
            processed.spot_edge_index,
            processed.spot_edge_weight,
            iterations=label_diffusion_iterations,
            restart_probability=float(
                propagation_config.get("restart_probability", 0.25)
            ),
            warmup_iterations=int(
                propagation_config.get("diffusion_warmup_iterations", 2)
            ),
            edge_strength=float(
                propagation_config.get("posterior_edge_strength", 1.0)
            ),
            scale_quantile=float(
                propagation_config.get("posterior_scale_quantile", 0.90)
            ),
            min_edge_gate=float(
                propagation_config.get("posterior_min_edge_gate", 0.05)
            ),
            confidence_power=float(
                propagation_config.get("posterior_confidence_power", 0.0)
            ),
            confidence_quantile=float(
                propagation_config.get("posterior_confidence_quantile", 0.90)
            ),
            confidence_floor=float(
                propagation_config.get("posterior_confidence_floor", 0.25)
            ),
        )
        spot_labels = diffusion_result.labels
        spot_probabilities = diffusion_result.probabilities
    elif diffusion_mode == "isotropic":
        spot_labels, spot_probabilities = spatial_probability_diffusion(
            spot_probabilities,
            processed.spot_edge_index,
            processed.spot_edge_weight,
            iterations=label_diffusion_iterations,
            restart_probability=float(
                propagation_config.get("restart_probability", 0.25)
            ),
        )
    else:
        raise ValueError(
            "propagation.diffusion_mode must be 'isotropic' or 'posterior_guided'"
        )
    boundary_config = config.get("boundary", {})
    boundary_mode = str(boundary_config.get("mode", "entropy")).lower()
    boundary_result: BoundaryScoreResult | None = None
    if boundary_mode == "graph_gradient":
        boundary_result = graph_boundary_score(
            spot_probabilities,
            representation_spot_features,
            processed.spot_edge_index,
            processed.spot_edge_weight,
            probability_weight=float(
                boundary_config.get("probability_weight", 1.00)
            ),
            cut_weight=float(boundary_config.get("cut_weight", 0.00)),
            expression_weight=float(
                boundary_config.get("expression_weight", 0.00)
            ),
        )
        boundary = boundary_result.scores
    elif boundary_mode == "entropy":
        boundary = boundary_probability(spot_probabilities)
    else:
        raise ValueError("boundary.mode must be 'entropy' or 'graph_gradient'")
    fine_representation = level_representations[1]
    metrics = evaluate_result(
        processed.labels,
        spot_labels,
        fine_representation,
        cluster_result.labels,
        processed.spot_edge_index,
        boundary,
        len(processed.features),
        len(fine_balls),
    )
    metrics.update(
        {
            "pipeline_mode": (
                "hierarchical_gwep"
                if ball_representations.mode == "gwep"
                else "hierarchical_expression"
            ),
            "representation": cluster_result.representation_name,
            "ball_representation_mode": ball_representations.mode,
            "ball_representation_input": representation_input_name,
            "propagation_representation": (
                "gwep" if ball_representations.mode == "gwep" else "expression_mean"
            ),
            "gat_used": False,
            "trainable_encoder": False,
            "encoder_parameters": 0,
            "predicted_spot_k": int(np.unique(spot_labels).size),
            "predicted_ball_k": int(np.unique(cluster_result.labels).size),
            "spatial_feature_weight": float(
                config["clustering"].get("spatial_feature_weight", 0.0)
            ),
            "label_diffusion_iterations": label_diffusion_iterations,
            "diffusion_mode": diffusion_mode,
            "diffusion_warmup_iterations": int(
                propagation_config.get("diffusion_warmup_iterations", 2)
            ),
            "posterior_edge_strength": float(
                propagation_config.get("posterior_edge_strength", 1.0)
            ),
            "posterior_scale_quantile": float(
                propagation_config.get("posterior_scale_quantile", 0.90)
            ),
            "posterior_min_edge_gate": float(
                propagation_config.get("posterior_min_edge_gate", 0.05)
            ),
            "posterior_confidence_power": float(
                propagation_config.get("posterior_confidence_power", 0.0)
            ),
            "posterior_confidence_quantile": float(
                propagation_config.get("posterior_confidence_quantile", 0.90)
            ),
            "posterior_confidence_floor": float(
                propagation_config.get("posterior_confidence_floor", 0.25)
            ),
            "pca_whiten_power": float(processed.pca_whiten_power),
            "selected_gene_count": int(len(processed.selected_gene_indices)),
            "spatial_gene_count": int(processed.spatial_gene_count),
            "spatial_gene_fraction": float(
                config["preprocessing"].get("spatial_gene_fraction", 0.0)
            ),
            "spot_spatial_neighbors": int(
                config["preprocessing"].get("spatial_neighbors", 6)
            ),
            "spot_ball_candidates": int(propagation_config.get("n_candidates", 5)),
            "spot_ball_temperature": float(
                propagation_config.get("temperature", 0.20)
            ),
            "restart_probability": float(
                propagation_config.get("restart_probability", 0.25)
            ),
            "potts_iterations": int(
                config["clustering"].get("potts_iterations", 0)
            ),
            "potts_strength": float(
                config["clustering"].get("potts_strength", 0.50)
            ),
            "potts_temperature": float(
                config["clustering"].get("potts_temperature", 1.0)
            ),
            "boundary_mode": boundary_mode,
            "hierarchical_consensus": consensus is not None,
            "hierarchy_levels_used": sorted(hierarchy_level_results),
            "hierarchy_changed_fraction": (
                consensus.changed_fraction if consensus is not None else 0.0
            ),
            "hierarchy_weight": (
                consensus.hierarchy_weight if consensus is not None else 0.0
            ),
            "mean_hierarchy_probability_shift": (
                consensus.mean_probability_shift if consensus is not None else 0.0
            ),
            "hierarchy_consistency_before": (
                consensus.consistency_before if consensus is not None else 0.0
            ),
            "hierarchy_consistency_after": (
                consensus.consistency_after if consensus is not None else 0.0
            ),
            "training_seconds": 0.0,
            "runtime_seconds": float(time.time() - started),
            "device": device,
        }
    )
    boundary_quantiles = np.quantile(boundary, [0.05, 0.50, 0.95])
    metrics.update(
        {
            "boundary_score_mean": float(np.mean(boundary)),
            "boundary_score_q05": float(boundary_quantiles[0]),
            "boundary_score_median": float(boundary_quantiles[1]),
            "boundary_score_q95": float(boundary_quantiles[2]),
        }
    )
    if boundary_result is not None:
        metrics.update(
            {
                "boundary_probability_gradient_mean": float(
                    np.mean(boundary_result.probability_gradient)
                ),
                "boundary_label_cut_mean": float(
                    np.mean(boundary_result.label_cut)
                ),
                "boundary_expression_contrast_mean": float(
                    np.mean(boundary_result.expression_contrast)
                ),
            }
        )
    if diffusion_result is not None:
        nonself = processed.spot_edge_index[0] != processed.spot_edge_index[1]
        gate = diffusion_result.edge_gate[nonself]
        metrics.update(
            {
                "posterior_edge_jsd_scale": float(diffusion_result.jsd_scale),
                "posterior_confidence_scale": float(
                    diffusion_result.confidence_scale
                ),
                "posterior_node_confidence_mean": float(
                    np.mean(diffusion_result.node_confidence)
                ),
                "posterior_edge_reliability_mean": float(
                    np.mean(diffusion_result.edge_reliability[nonself])
                ),
                "posterior_edge_gate_mean": float(np.mean(gate)),
                "posterior_edge_gate_q05": float(np.quantile(gate, 0.05)),
                "posterior_edge_gate_median": float(np.median(gate)),
            }
        )
    metrics.update(ball_representations.diagnostics)
    if ball_representations.mode == "gwep":
        metrics.update(
            {
                "gwep_message_weight": float(
                    representation_config.get("message_weight", 0.50)
                ),
                "gwep_neighbor_weight": float(
                    representation_config.get("neighbor_weight", 0.50)
                ),
                "gwep_temperature": float(
                    representation_config.get("temperature", 0.20)
                ),
                "gwep_centrality_power": float(
                    representation_config.get("centrality_power", 1.0)
                ),
                "gwep_child_size_power": float(
                    representation_config.get("child_size_power", 1.0)
                ),
            }
        )
    if consensus is not None:
        metrics.update(
            {
                f"level_{level}_agreement_before": float(agreement)
                for level, agreement in consensus.level_agreement.items()
                if level != 1
            }
        )
        metrics.update(
            {
                f"level_{level}_agreement_after": float(agreement)
                for level, agreement in consensus.final_level_agreement.items()
                if level != 1
            }
        )
    metrics.update(
        {
            f"selection_score_L{level}": float(
                next(iter(result.selection_scores.values()))
            )
            for level, result in hierarchy_level_results.items()
        }
    )

    if not save_outputs:
        print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
        return metrics

    output = Path(config["output_dir"])
    _save_outputs(
        output,
        processed.obs_names,
        spot_labels,
        boundary,
        cluster_result.labels,
        fine_representation,
        metrics,
        hierarchy,
    )
    np.save(output / "spot_ball_candidates.npy", assignment_result.candidate_indices)
    np.save(output / "spot_ball_assignment.npy", assignment_result.assignment_matrix)
    np.save(output / "spot_probabilities.npy", spot_probabilities)
    if diffusion_result is not None:
        np.save(output / "spot_diffusion_edge_gate.npy", diffusion_result.edge_gate)
        np.save(output / "spot_diffusion_edge_jsd.npy", diffusion_result.edge_jsd)
        np.save(
            output / "spot_diffusion_edge_reliability.npy",
            diffusion_result.edge_reliability,
        )
        np.save(
            output / "spot_posterior_confidence.npy",
            diffusion_result.node_confidence,
        )
    np.save(output / "selected_gene_indices.npy", processed.selected_gene_indices)
    np.save(output / "selected_gene_moran.npy", processed.selected_gene_moran)
    if boundary_result is not None:
        np.save(
            output / "boundary_probability_gradient.npy",
            boundary_result.probability_gradient,
        )
        np.save(output / "boundary_label_cut.npy", boundary_result.label_cut)
        np.save(
            output / "boundary_expression_contrast.npy",
            boundary_result.expression_contrast,
        )
    for level, representation in ball_representations.features.items():
        np.save(output / f"level_{level}_ball_representation.npy", representation)
    for level, attention in ball_representations.attention_weights.items():
        np.save(output / f"level_{level}_gwep_attention.npy", attention)
    for level, support in ball_representations.internal_support.items():
        np.save(output / f"level_{level}_gwep_internal_support.npy", support)
    with (output / "ball_representation.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "mode": ball_representations.mode,
                "input": representation_input_name,
                "parameters": {
                    "message_weight": float(
                        representation_config.get("message_weight", 0.50)
                    ),
                    "neighbor_weight": float(
                        representation_config.get("neighbor_weight", 0.50)
                    ),
                    "temperature": float(
                        representation_config.get("temperature", 0.20)
                    ),
                    "centrality_power": float(
                        representation_config.get("centrality_power", 1.0)
                    ),
                    "child_size_power": float(
                        representation_config.get("child_size_power", 1.0)
                    ),
                },
                "diagnostics": ball_representations.diagnostics,
            },
            handle,
            indent=2,
            ensure_ascii=False,
        )
    if consensus is not None:
        np.save(output / "fine_ball_consensus_probabilities.npy", consensus.probabilities)
        hierarchy_diagnostics = {
            "changed_fraction": consensus.changed_fraction,
            "hierarchy_weight": consensus.hierarchy_weight,
            "mean_probability_shift": consensus.mean_probability_shift,
            "consistency_before": consensus.consistency_before,
            "consistency_after": consensus.consistency_after,
            "coarse_level_weights": {
                str(level): value
                for level, value in consensus.coarse_level_weights.items()
            },
            "level_agreement_before": {
                str(level): value for level, value in consensus.level_agreement.items()
            },
            "level_agreement_after": {
                str(level): value
                for level, value in consensus.final_level_agreement.items()
            },
            "aligned_level_labels": {
                str(level): labels.tolist()
                for level, labels in consensus.aligned_level_labels.items()
            },
            "fine_to_level": {
                str(level): mapping.tolist()
                for level, mapping in consensus.fine_to_level.items()
            },
        }
        with (output / "hierarchical_consensus.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(hierarchy_diagnostics, handle, indent=2, ensure_ascii=False)
    for level, result in hierarchy_level_results.items():
        np.save(output / f"level_{level}_clusters.npy", result.labels)
        np.save(output / f"level_{level}_probabilities.npy", result.probabilities)
    if bool(config.get("visualization", {}).get("enabled", True)):
        create_result_figures(
            output,
            processed.spatial,
            hierarchy,
            fine_representation,
            cluster_result.labels,
            spot_labels,
            boundary,
            processed.labels,
            spot_edge_index=processed.spot_edge_index,
            diffusion_edge_gate=(
                diffusion_result.edge_gate if diffusion_result is not None else None
            ),
            posterior_confidence=(
                diffusion_result.node_confidence
                if diffusion_result is not None
                else None
            ),
            boundary_auroc=metrics.get("boundary_AUROC"),
            use_umap=bool(config.get("visualization", {}).get("use_umap", True)),
            dpi=int(config.get("visualization", {}).get("dpi", 160)),
        )
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="HGB-ST spatial domain inference")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--data", help="Override data.path")
    parser.add_argument("--output", help="Override output_dir")
    parser.add_argument("--synthetic", action="store_true", help="Use generated data")
    parser.add_argument("--n-clusters", type=int, help="Override cluster count")
    parser.add_argument(
        "--ball-representation",
        choices=("mean", "gwep"),
        help="Override granular-ball expression pooling mode",
    )
    parser.add_argument(
        "--representation-input",
        choices=("pca", "features"),
        help="GWEP spot-expression input: pre-diffusion PCA or processed features",
    )
    parser.add_argument("--gwep-message-weight", type=float)
    parser.add_argument("--gwep-neighbor-weight", type=float)
    parser.add_argument("--gwep-temperature", type=float)
    parser.add_argument("--gwep-centrality-power", type=float)
    parser.add_argument("--gwep-child-size-power", type=float)
    parser.add_argument(
        "--diffusion-mode", choices=("isotropic", "posterior_guided")
    )
    parser.add_argument("--diffusion-iterations", type=int)
    parser.add_argument("--restart-probability", type=float)
    parser.add_argument("--diffusion-warmup-iterations", type=int)
    parser.add_argument("--posterior-edge-strength", type=float)
    parser.add_argument("--posterior-scale-quantile", type=float)
    parser.add_argument("--posterior-min-edge-gate", type=float)
    parser.add_argument("--posterior-confidence-power", type=float)
    parser.add_argument("--posterior-confidence-quantile", type=float)
    parser.add_argument("--posterior-confidence-floor", type=float)
    parser.add_argument("--max-input-genes", type=int)
    parser.add_argument("--spatial-gene-fraction", type=float)
    parser.add_argument("--pca-whiten-power", type=float)
    parser.add_argument("--potts-iterations", type=int)
    parser.add_argument("--potts-strength", type=float)
    parser.add_argument("--potts-temperature", type=float)
    parser.add_argument(
        "--boundary-mode", choices=("entropy", "graph_gradient")
    )
    parser.add_argument("--boundary-probability-weight", type=float)
    parser.add_argument("--boundary-cut-weight", type=float)
    parser.add_argument("--boundary-expression-weight", type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.data:
        config["data"]["path"] = args.data
    if args.output:
        config["output_dir"] = args.output
    if args.n_clusters is not None:
        config["clustering"]["n_clusters"] = args.n_clusters
    if args.ball_representation is not None:
        config.setdefault("ball_representation", {})["mode"] = args.ball_representation
    if args.representation_input is not None:
        config.setdefault("ball_representation", {})["input"] = args.representation_input
    if args.gwep_message_weight is not None:
        config.setdefault("ball_representation", {})["message_weight"] = float(
            args.gwep_message_weight
        )
    if args.gwep_neighbor_weight is not None:
        config.setdefault("ball_representation", {})["neighbor_weight"] = float(
            args.gwep_neighbor_weight
        )
    if args.gwep_temperature is not None:
        config.setdefault("ball_representation", {})["temperature"] = float(
            args.gwep_temperature
        )
    if args.gwep_centrality_power is not None:
        config.setdefault("ball_representation", {})["centrality_power"] = float(
            args.gwep_centrality_power
        )
    if args.gwep_child_size_power is not None:
        config.setdefault("ball_representation", {})["child_size_power"] = float(
            args.gwep_child_size_power
        )
    propagation_overrides = {
        "diffusion_mode": args.diffusion_mode,
        "diffusion_iterations": args.diffusion_iterations,
        "restart_probability": args.restart_probability,
        "diffusion_warmup_iterations": args.diffusion_warmup_iterations,
        "posterior_edge_strength": args.posterior_edge_strength,
        "posterior_scale_quantile": args.posterior_scale_quantile,
        "posterior_min_edge_gate": args.posterior_min_edge_gate,
        "posterior_confidence_power": args.posterior_confidence_power,
        "posterior_confidence_quantile": args.posterior_confidence_quantile,
        "posterior_confidence_floor": args.posterior_confidence_floor,
    }
    for key, value in propagation_overrides.items():
        if value is not None:
            config.setdefault("propagation", {})[key] = value
    preprocessing_overrides = {
        "max_input_genes": args.max_input_genes,
        "spatial_gene_fraction": args.spatial_gene_fraction,
        "pca_whiten_power": args.pca_whiten_power,
    }
    for key, value in preprocessing_overrides.items():
        if value is not None:
            config.setdefault("preprocessing", {})[key] = value
    clustering_overrides = {
        "potts_iterations": args.potts_iterations,
        "potts_strength": args.potts_strength,
        "potts_temperature": args.potts_temperature,
    }
    for key, value in clustering_overrides.items():
        if value is not None:
            config.setdefault("clustering", {})[key] = value
    boundary_overrides = {
        "mode": args.boundary_mode,
        "probability_weight": args.boundary_probability_weight,
        "cut_weight": args.boundary_cut_weight,
        "expression_weight": args.boundary_expression_weight,
    }
    for key, value in boundary_overrides.items():
        if value is not None:
            config.setdefault("boundary", {})[key] = value
    run_pipeline(config, synthetic=args.synthetic)


if __name__ == "__main__":
    main()

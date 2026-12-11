"""Publication-friendly demo visualizations."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from sklearn.decomposition import PCA

from HGB_ST.granular_ball.hierarchy import GranularBallHierarchy


def _scatter(
    coordinates: np.ndarray,
    values: np.ndarray | None,
    title: str,
    path: Path,
    point_size: float = 10,
    cmap: str = "tab20",
    colorbar: bool = False,
    invert_y: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    dpi: int = 160,
) -> None:
    fig, axis = plt.subplots(figsize=(7, 6))
    if values is None:
        plot = axis.scatter(coordinates[:, 0], coordinates[:, 1], s=point_size, c="#607d8b", linewidths=0)
    else:
        plot = axis.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            s=point_size,
            c=values,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            linewidths=0,
        )
    if colorbar and values is not None:
        fig.colorbar(plot, ax=axis, fraction=0.046, pad=0.04)
    axis.set_title(title)
    axis.set_aspect("equal")
    if invert_y:
        axis.invert_yaxis()
    axis.set_xlabel("spatial x")
    axis.set_ylabel("spatial y")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_ball_boundaries(
    spatial: np.ndarray,
    hierarchy: GranularBallHierarchy,
    path: Path,
    dpi: int,
) -> None:
    fig, axis = plt.subplots(figsize=(8, 7))
    axis.scatter(spatial[:, 0], spatial[:, 1], s=4, c="#cfd8dc", linewidths=0)
    balls = hierarchy.levels[1]
    boundary_values = np.asarray([ball.boundary_score for ball in balls])
    plot = axis.scatter(
        [ball.center_position[0] for ball in balls],
        [ball.center_position[1] for ball in balls],
        c=boundary_values,
        cmap="magma",
        s=np.clip([ball.size * 2 for ball in balls], 8, 50),
        linewidths=0,
        zorder=3,
    )
    # Drawing every circle makes a 400-ball plot unreadable; show the most
    # uncertain 80 balls, where boundaries are scientifically interesting.
    show = np.argsort(boundary_values)[-min(80, len(balls)) :]
    for index in show:
        ball = balls[int(index)]
        axis.add_patch(
            Circle(
                ball.center_position,
                max(ball.radius, 1e-6),
                fill=False,
                lw=0.45,
                ec="#5d4037",
                alpha=0.45,
            )
        )
    fig.colorbar(plot, ax=axis, label="ball boundary score", fraction=0.046, pad=0.04)
    axis.set_title(f"Fine granular balls (n={len(balls)})")
    axis.set_aspect("equal")
    axis.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_hierarchy(
    spatial: np.ndarray,
    hierarchy: GranularBallHierarchy,
    path: Path,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, hierarchy.depth, figsize=(5 * hierarchy.depth, 5), squeeze=False)
    for level in range(1, hierarchy.depth + 1):
        axis = axes[0, level - 1]
        labels = hierarchy.assignments[level]
        axis.scatter(spatial[:, 0], spatial[:, 1], c=labels, cmap="turbo", s=5, linewidths=0)
        balls = hierarchy.levels[level]
        axis.scatter(
            [ball.center_position[0] for ball in balls],
            [ball.center_position[1] for ball in balls],
            c="black",
            marker="x",
            s=10,
            linewidths=0.5,
        )
        axis.set_title(f"Level {level}: {len(balls)} balls")
        axis.set_aspect("equal")
        axis.invert_yaxis()
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("Spatial granular-ball hierarchy")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_tree(hierarchy: GranularBallHierarchy, path: Path, dpi: int) -> None:
    fig, axis = plt.subplots(figsize=(10, 5))
    x_by_level: dict[int, np.ndarray] = {}
    for level, balls in hierarchy.levels.items():
        order = np.argsort([ball.center_position[0] for ball in balls])
        x = np.empty(len(balls), dtype=float)
        x[order] = np.linspace(0, 1, len(balls))
        x_by_level[level] = x
    for child_level, parent_map in hierarchy.parent_maps.items():
        if child_level == 0 and len(parent_map) > 1200:
            stride = max(1, len(parent_map) // 1200)
            child_indices = range(0, len(parent_map), stride)
        else:
            child_indices = range(len(parent_map))
        for child in child_indices:
            parent = int(parent_map[child])
            axis.plot(
                [x_by_level[child_level][child], x_by_level[child_level + 1][parent]],
                [child_level, child_level + 1],
                color="#78909c",
                alpha=0.10 if child_level == 0 else 0.25,
                lw=0.35,
            )
    for level, balls in hierarchy.levels.items():
        size = 1 if level == 0 else 8 + level * 5
        axis.scatter(x_by_level[level], np.full(len(balls), level), s=size, label=f"L{level}: {len(balls)}")
    axis.set_yticks(list(hierarchy.levels))
    axis.set_ylabel("hierarchy level")
    axis.set_xlabel("spatially ordered granular balls")
    axis.set_title("Granular-ball tree")
    axis.legend(frameon=False, ncol=min(4, len(hierarchy.levels)))
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_boundary_evaluation(
    spatial: np.ndarray,
    ground_truth: np.ndarray,
    predicted_boundary: np.ndarray,
    spot_edge_index: np.ndarray,
    boundary_auroc: float | None,
    path: Path,
    dpi: int,
) -> None:
    """Compare predicted boundary probability with label-derived boundaries."""
    labels = np.asarray(ground_truth)
    edges = np.asarray(spot_edge_index, dtype=np.int64)
    source, target = edges
    keep = source != target
    truth_boundary = np.zeros(len(labels), dtype=bool)
    mismatch = labels[source[keep]] != labels[target[keep]]
    truth_boundary[source[keep][mismatch]] = True
    truth_boundary[target[keep][mismatch]] = True

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.3))
    domain_plot = axes[0].scatter(
        spatial[:, 0], spatial[:, 1], c=labels, cmap="tab20", s=8, linewidths=0
    )
    axes[0].set_title("Reference spatial domains")
    # A domain colorbar is intentionally omitted because annotation ids are
    # categorical and their numeric order has no quantitative meaning.
    del domain_plot

    display_max = max(float(np.quantile(predicted_boundary, 0.99)), 1e-8)
    probability_plot = axes[1].scatter(
        spatial[:, 0],
        spatial[:, 1],
        c=predicted_boundary,
        cmap="magma",
        vmin=0.0,
        vmax=display_max,
        s=8,
        linewidths=0,
    )
    axes[1].set_title("Predicted boundary score")
    fig.colorbar(
        probability_plot, ax=axes[1], fraction=0.046, pad=0.04, label="score"
    )

    axes[2].scatter(
        spatial[:, 0],
        spatial[:, 1],
        c=truth_boundary.astype(np.int64),
        cmap="gray_r",
        vmin=0,
        vmax=1,
        s=8,
        linewidths=0,
    )
    axes[2].set_title("Reference boundary from annotations")

    for axis in axes:
        axis.set_aspect("equal")
        axis.invert_yaxis()
        axis.set_xlabel("spatial x")
        axis.set_ylabel("spatial y")
    if boundary_auroc is None or not np.isfinite(boundary_auroc):
        fig.suptitle("Boundary evaluation")
    else:
        fig.suptitle(f"Boundary evaluation (AUROC = {boundary_auroc:.4f})")
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def create_result_figures(
    output_dir: str | Path,
    spatial: np.ndarray,
    hierarchy: GranularBallHierarchy,
    fine_embedding: np.ndarray,
    fine_labels: np.ndarray,
    spot_labels: np.ndarray,
    boundary: np.ndarray,
    ground_truth: np.ndarray | None = None,
    spot_edge_index: np.ndarray | None = None,
    diffusion_edge_gate: np.ndarray | None = None,
    posterior_confidence: np.ndarray | None = None,
    boundary_auroc: float | None = None,
    use_umap: bool = True,
    dpi: int = 160,
) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _scatter(
        spatial,
        ground_truth,
        "Original spatial map" if ground_truth is None else "Reference spatial domains",
        output / "original_spatial_map.png",
        dpi=dpi,
    )
    if diffusion_edge_gate is not None and spot_edge_index is not None:
        edges = np.asarray(spot_edge_index, dtype=np.int64)
        gate = np.asarray(diffusion_edge_gate, dtype=np.float32)
        source, target = edges
        keep = source != target
        gate_sum = np.bincount(
            source[keep], weights=gate[keep], minlength=len(spatial)
        )
        gate_count = np.bincount(source[keep], minlength=len(spatial))
        spot_gate = gate_sum / np.maximum(gate_count, 1)
        _scatter(
            spatial,
            spot_gate,
            "Mean posterior-guided edge gate",
            output / "diffusion_gate_map.png",
            cmap="viridis",
            colorbar=True,
            vmin=0.0,
            vmax=1.0,
            dpi=dpi,
        )
    if posterior_confidence is not None:
        _scatter(
            spatial,
            posterior_confidence,
            "Warm-up posterior confidence",
            output / "posterior_confidence_map.png",
            cmap="viridis",
            colorbar=True,
            vmin=0.0,
            vmax=1.0,
            dpi=dpi,
        )
    if ground_truth is not None and spot_edge_index is not None:
        _plot_boundary_evaluation(
            spatial,
            ground_truth,
            boundary,
            spot_edge_index,
            boundary_auroc,
            output / "boundary_evaluation.png",
            dpi,
        )
    _plot_ball_boundaries(spatial, hierarchy, output / "granular_ball_visualization.png", dpi)
    _plot_hierarchy(spatial, hierarchy, output / "hierarchy_visualization.png", dpi)
    _plot_tree(hierarchy, output / "granular_ball_tree.png", dpi)

    embedding_method = "PCA"
    if fine_embedding.shape[1] > 2 and use_umap:
        try:
            from umap import UMAP

            embedding_2d = UMAP(
                n_components=2,
                n_neighbors=min(15, max(2, len(fine_embedding) - 1)),
                min_dist=0.2,
                random_state=0,
            ).fit_transform(fine_embedding)
            embedding_method = "UMAP"
        except Exception:
            embedding_2d = PCA(n_components=2, random_state=0).fit_transform(fine_embedding)
    elif fine_embedding.shape[1] > 2:
        embedding_2d = PCA(n_components=2, random_state=0).fit_transform(fine_embedding)
    else:
        embedding_2d = fine_embedding
    _scatter(
        embedding_2d,
        fine_labels,
        f"Fine-ball embedding ({embedding_method})",
        output / "embedding_umap.png",
        point_size=22,
        invert_y=False,
        dpi=dpi,
    )
    _scatter(spatial, spot_labels, "HGB-ST spatial clusters", output / "spatial_cluster_map.png", dpi=dpi)
    _scatter(
        spatial,
        boundary,
        "Spot boundary score",
        output / "boundary_probability.png",
        cmap="magma",
        colorbar=True,
        vmin=0.0,
        vmax=max(float(np.quantile(boundary, 0.99)), 1e-8),
        dpi=dpi,
    )

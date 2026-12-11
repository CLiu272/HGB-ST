"""Visualise the saved L1/L2/L3 granular-ball hierarchy on selected sections.

Colours encode spatial location, not biological labels or cluster identities.
The same two-dimensional colour field is used at every level, so descendants
and their spatially nearby parents retain similar hues.  Convex hulls show the
actual hard memberships; a fourth panel overlays all three boundary scales.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from scipy.spatial import ConvexHull, QhullError

from HGB_ST.preprocessing import load_spatial_data  # noqa: E402


OUT_DIR = ROOT / "results" / "multilevel_granular_ball_visualization_20260902"
SELECTED_KEYS = [
    "DLPFC_151673",
    "Human_Breast_Cancer",
    "Mouse_Brain_Anterior",
    "BZ5",
    "MERFISH_0.04",
]
CURRENT_RESULT_DIRS = {
    "DLPFC_151673": ROOT / "results" / "simple_hierarchical_fusion_full_benchmark_20260822" / "seed0" / "DLPFC" / "151673",
    "Human_Breast_Cancer": ROOT / "results" / "simple_hierarchical_fusion_full_benchmark_20260822" / "seed0" / "HBC" / "Human_Breast_Cancer",
    "Mouse_Brain_Anterior": ROOT / "results" / "simple_hierarchical_fusion_full_benchmark_20260822" / "seed0" / "MBA" / "Mouse_Brain_Anterior_K52",
    "BZ5": ROOT / "results" / "simple_hierarchical_fusion_full_benchmark_20260822" / "seed0" / "mPFC" / "BZ5",
    "MERFISH_0.04": ROOT / "results" / "simple_hierarchical_fusion_full_benchmark_20260822" / "seed0" / "HPR" / "MERFISH_0.04",
}
DISPLAY_NAMES = {
    "DLPFC_151673": "DLPFC 151673",
    "Human_Breast_Cancer": "Human Breast Cancer",
    "Mouse_Brain_Anterior": "Mouse Brain Anterior",
    "BZ5": "mPFC STARmap BZ5",
    "MERFISH_0.04": "HPR MERFISH Bregma -0.04 mm",
}

# Nature-style pastel corner colours for a continuous two-dimensional spatial
# colour field. They have no categorical semantics.
CORNER_COLOURS = np.asarray(
    [
        to_rgb("#9ECAE1"),  # upper-left blue
        to_rgb("#FDD0A2"),  # upper-right orange
        to_rgb("#A1D99B"),  # lower-left green
        to_rgb("#BCBDDC"),  # lower-right purple
    ],
    dtype=np.float64,
)
BOUNDARY_COLOURS = {1: "#8DB9CF", 2: "#D8945F", 3: "#4F5361"}
BOUNDARY_WIDTHS = {1: 0.58, 2: 0.88, 3: 1.30}
BOUNDARY_ALPHAS = {1: 0.76, 2: 0.84, 3: 0.96}


def _load_hierarchy(path: Path, n_spots: int) -> dict[str, Any]:
    hierarchy = json.loads(path.read_text(encoding="utf-8"))
    required = {"0", "1", "2", "3"}
    if not required.issubset(hierarchy):
        raise ValueError(f"Expected levels 0--3 in {path}")
    if len(hierarchy["0"]) != n_spots:
        raise ValueError(f"Spot count mismatch in {path}")
    return hierarchy


def _assignments(hierarchy: dict[str, Any]) -> dict[int, np.ndarray]:
    spot_to_l1 = np.asarray([node["parent"] for node in hierarchy["0"]], dtype=np.int64)
    l1_to_l2 = np.asarray([node["parent"] for node in hierarchy["1"]], dtype=np.int64)
    l2_to_l3 = np.asarray([node["parent"] for node in hierarchy["2"]], dtype=np.int64)
    l1 = spot_to_l1
    l2 = l1_to_l2[l1]
    l3 = l2_to_l3[l2]
    output = {1: l1, 2: l2, 3: l3}
    for level, values in output.items():
        expected = len(hierarchy[str(level)])
        observed = np.unique(values)
        if observed.min() < 0 or observed.max() >= expected:
            raise ValueError(f"Invalid L{level} assignments")
        if observed.size != expected:
            raise ValueError(f"L{level} contains empty saved balls")
    return output


def _centres(spatial: np.ndarray, labels: np.ndarray, n_balls: int) -> np.ndarray:
    centres = np.zeros((n_balls, 2), dtype=np.float64)
    np.add.at(centres, labels, spatial)
    counts = np.bincount(labels, minlength=n_balls).astype(np.float64)
    return centres / np.maximum(counts[:, None], 1.0)


def _formula3_mean(features: np.ndarray, labels: np.ndarray, n_balls: int) -> np.ndarray:
    totals = np.zeros((n_balls, features.shape[1]), dtype=np.float64)
    np.add.at(totals, labels, features)
    counts = np.bincount(labels, minlength=n_balls).astype(np.float64)
    return (totals / np.maximum(counts[:, None], 1.0)).astype(np.float32)


def _weighted_parent_mean(
    child_z: np.ndarray,
    child_sizes: np.ndarray,
    child_to_parent: np.ndarray,
    n_parents: int,
) -> np.ndarray:
    totals = np.zeros((n_parents, child_z.shape[1]), dtype=np.float64)
    weights = np.zeros(n_parents, dtype=np.float64)
    np.add.at(totals, child_to_parent, child_z * child_sizes[:, None])
    np.add.at(weights, child_to_parent, child_sizes)
    return (totals / np.maximum(weights[:, None], 1.0)).astype(np.float32)


def _normalised_xy(points: np.ndarray, spatial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low = np.nanpercentile(spatial, 1.0, axis=0)
    high = np.nanpercentile(spatial, 99.0, axis=0)
    scaled = (points - low) / np.maximum(high - low, 1e-8)
    scaled = np.clip(scaled, 0.0, 1.0)
    return scaled[:, 0], scaled[:, 1]


def _spatial_colours(points: np.ndarray, spatial: np.ndarray) -> np.ndarray:
    x, y = _normalised_xy(points, spatial)
    upper = (1.0 - x[:, None]) * CORNER_COLOURS[0] + x[:, None] * CORNER_COLOURS[1]
    lower = (1.0 - x[:, None]) * CORNER_COLOURS[2] + x[:, None] * CORNER_COLOURS[3]
    colours = (1.0 - y[:, None]) * upper + y[:, None] * lower
    # Slightly increase contrast without turning the palette into saturated RGB.
    colours = 0.90 * colours + 0.10 * np.clip((colours - 0.5) * 1.25 + 0.5, 0.0, 1.0)
    return np.clip(colours, 0.0, 1.0)


def _hull_segments(spatial: np.ndarray, labels: np.ndarray, n_balls: int) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    polygon_segments: list[np.ndarray] = []
    pair_segments: list[np.ndarray] = []
    singleton_points: list[np.ndarray] = []
    for ball_id in range(n_balls):
        points = spatial[labels == ball_id]
        unique = np.unique(points, axis=0)
        if unique.shape[0] >= 3:
            try:
                hull = ConvexHull(unique)
                polygon = unique[hull.vertices]
                polygon = np.vstack([polygon, polygon[0]])
                polygon_segments.extend(np.stack([polygon[:-1], polygon[1:]], axis=1))
            except QhullError:
                order = np.argsort(unique[:, 0] + 1e-6 * unique[:, 1])
                pair_segments.append(unique[order[[0, -1]]])
        elif unique.shape[0] == 2:
            pair_segments.append(unique)
        elif unique.shape[0] == 1:
            singleton_points.append(unique[0])
    return polygon_segments, pair_segments, singleton_points


def _add_boundaries(
    axis: plt.Axes,
    spatial: np.ndarray,
    labels: np.ndarray,
    n_balls: int,
    *,
    colour: str,
    linewidth: float,
    alpha: float,
    zorder: int,
) -> None:
    polygons, pairs, singletons = _hull_segments(spatial, labels, n_balls)
    if polygons:
        axis.add_collection(LineCollection(polygons, colors=colour, linewidths=linewidth, alpha=alpha, zorder=zorder))
    if pairs:
        axis.add_collection(LineCollection(pairs, colors=colour, linewidths=max(linewidth, 0.45), alpha=alpha, zorder=zorder))
    if singletons:
        points = np.asarray(singletons)
        axis.scatter(
            points[:, 0],
            points[:, 1],
            s=max(3.0, linewidth * 5.0),
            facecolors="none",
            edgecolors=colour,
            linewidths=max(0.3, linewidth),
            alpha=alpha,
            zorder=zorder,
        )


def _format_spatial_axis(axis: plt.Axes) -> None:
    axis.set_aspect("equal")
    axis.invert_yaxis()
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _plot_level(axis: plt.Axes, result: dict[str, Any], level: int, show_title: bool) -> None:
    spatial = result["spatial"]
    labels = result["assignments"][level]
    centres = result["centres"][level]
    n_balls = centres.shape[0]
    colours = _spatial_colours(centres, spatial)
    point_size = max(2.0, min(8.0, 12000.0 / spatial.shape[0]))
    axis.scatter(
        spatial[:, 0],
        spatial[:, 1],
        s=point_size,
        c=colours[labels],
        linewidths=0,
        alpha=0.94,
        rasterized=True,
        zorder=1,
    )
    _add_boundaries(
        axis,
        spatial,
        labels,
        n_balls,
        colour="#4D4D4D",
        linewidth={1: 0.58, 2: 0.74, 3: 0.98}[level],
        alpha={1: 0.70, 2: 0.76, 3: 0.84}[level],
        zorder=2,
    )
    centre_size = {1: 3.5, 2: 5.0, 3: 7.0}[level]
    axis.scatter(
        centres[:, 0],
        centres[:, 1],
        s=centre_size,
        c="#202020",
        marker=".",
        linewidths=0,
        alpha=0.75,
        zorder=3,
    )
    if show_title:
        axis.set_title(f"L{level}", fontsize=11.5, fontweight="bold", pad=7)
    axis.text(
        0.01,
        0.015,
        f"{n_balls} balls",
        transform=axis.transAxes,
        fontsize=8,
        color="#4D4D4D",
        ha="left",
        va="bottom",
    )
    _format_spatial_axis(axis)


def _plot_nested(axis: plt.Axes, result: dict[str, Any], show_title: bool) -> None:
    spatial = result["spatial"]
    point_size = max(1.8, min(5.5, 9000.0 / spatial.shape[0]))
    axis.scatter(
        spatial[:, 0],
        spatial[:, 1],
        s=point_size,
        c="#D9D9D9",
        linewidths=0,
        alpha=0.82,
        rasterized=True,
        zorder=0,
    )
    for level in (1, 2, 3):
        _add_boundaries(
            axis,
            spatial,
            result["assignments"][level],
            result["centres"][level].shape[0],
            colour=BOUNDARY_COLOURS[level],
            linewidth=BOUNDARY_WIDTHS[level],
            alpha=BOUNDARY_ALPHAS[level],
            zorder=level,
        )
    if show_title:
        axis.set_title("Nested boundaries", fontsize=11.5, fontweight="bold", pad=7)
    legend = [
        Line2D([0], [0], color=BOUNDARY_COLOURS[level], lw=max(1.0, BOUNDARY_WIDTHS[level] * 1.5), label=f"L{level}")
        for level in (1, 2, 3)
    ]
    axis.legend(
        handles=legend,
        loc="lower left",
        frameon=False,
        fontsize=7.5,
        ncol=3,
        handlelength=1.4,
        handletextpad=0.3,
        columnspacing=0.8,
        borderaxespad=0.1,
    )
    _format_spatial_axis(axis)


# Delayed import avoids adding Line2D to the top-level import list before the
# plotting backend is initialised.
from matplotlib.lines import Line2D  # noqa: E402


def _load_selected() -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for key in SELECTED_KEYS:
        result_dir = CURRENT_RESULT_DIRS[key]
        run_config = yaml.safe_load((result_dir / "run_config.yaml").read_text(encoding="utf-8"))
        raw = load_spatial_data(run_config["data"]["path"], label_key=run_config["data"].get("label_key"))
        spatial = np.asarray(raw.spatial, dtype=np.float64)
        hierarchy = _load_hierarchy(result_dir / "hierarchy.json", spatial.shape[0])
        assignments = _assignments(hierarchy)
        centres = {
            level: _centres(spatial, assignments[level], len(hierarchy[str(level)]))
            for level in (1, 2, 3)
        }
        formula3_representations = {
            level: np.asarray(
                np.load(result_dir / f"level_{level}_ball_representation.npy"),
                dtype=np.float32,
            )
            for level in (1, 2, 3)
        }
        representation_config = run_config.get("ball_representation", {})
        formula3_audit: dict[int, dict[str, Any]] = {}
        for level in (1, 2, 3):
            formula3_audit[level] = {
                "configured_mode": str(representation_config.get("mode", "")),
                "configured_input": str(representation_config.get("input", "")),
                "next_level_weighted_mean_max_abs_error": float("nan"),
                "next_level_weighted_mean_allclose_1e-5": None,
            }
            if formula3_representations[level].shape[0] != len(hierarchy[str(level)]):
                raise ValueError(f"Saved Formula (3) shape mismatch for {key} L{level}")
        for child_level in (1, 2):
            child_to_parent = np.asarray(
                [node["parent"] for node in hierarchy[str(child_level)]],
                dtype=np.int64,
            )
            child_sizes = np.asarray(
                [node["size"] for node in hierarchy[str(child_level)]],
                dtype=np.float64,
            )
            reconstructed_parent = _weighted_parent_mean(
                formula3_representations[child_level],
                child_sizes,
                child_to_parent,
                formula3_representations[child_level + 1].shape[0],
            )
            error = np.abs(reconstructed_parent - formula3_representations[child_level + 1])
            formula3_audit[child_level]["next_level_weighted_mean_max_abs_error"] = float(np.max(error))
            formula3_audit[child_level]["next_level_weighted_mean_allclose_1e-5"] = bool(
                np.allclose(
                    reconstructed_parent,
                    formula3_representations[child_level + 1],
                    atol=1e-5,
                    rtol=1e-5,
                )
            )
        results.append(
            {
                "key": key,
                "title": DISPLAY_NAMES[key],
                "spatial": spatial,
                "obs_names": np.asarray(raw.obs_names).astype(str),
                "hierarchy_path": result_dir / "hierarchy.json",
                "result_dir": result_dir,
                "assignments": assignments,
                "centres": centres,
                "hierarchy": hierarchy,
                "formula3_representations": formula3_representations,
                "formula3_audit": formula3_audit,
                "run_config": run_config,
            }
        )
    return results


def _plot_individual(result: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 4, figsize=(15.2, 4.15))
    fig.subplots_adjust(left=0.025, right=0.99, top=0.88, bottom=0.075, wspace=0.07)
    for level in (1, 2, 3):
        _plot_level(axes[level - 1], result, level, show_title=True)
    _plot_nested(axes[3], result, show_title=True)
    output = OUT_DIR / "individual" / f"{result['key']}_multilevel_granular_balls.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=360, bbox_inches="tight", facecolor="white")
    review = OUT_DIR / "review" / f"{result['key']}_multilevel_granular_balls_review.png"
    review.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(review, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def _plot_overview(results: list[dict[str, Any]]) -> Path:
    rows = len(results)
    fig, axes = plt.subplots(rows, 4, figsize=(15.4, 3.55 * rows), squeeze=False)
    fig.subplots_adjust(left=0.105, right=0.992, top=0.965, bottom=0.025, wspace=0.06, hspace=0.17)
    column_titles = ["L1", "L2", "L3", "Nested boundaries"]
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, fontsize=12, fontweight="bold", pad=8)
    for row, result in enumerate(results):
        for level in (1, 2, 3):
            _plot_level(axes[row, level - 1], result, level, show_title=False)
        _plot_nested(axes[row, 3], result, show_title=False)
        axes[row, 0].text(
            -0.16,
            0.5,
            result["title"],
            transform=axes[row, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    output = OUT_DIR / "selected_sections_multilevel_granular_ball_overview.png"
    fig.savefig(output, dpi=260, bbox_inches="tight", facecolor="white")
    review = OUT_DIR / "review" / "selected_sections_multilevel_granular_ball_overview_review.png"
    review.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(review, dpi=95, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output


def _save_tables(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    summary_rows = []
    assignment_dir = OUT_DIR / "assignments"
    assignment_dir.mkdir(parents=True, exist_ok=True)
    assignment_paths = []
    for result in results:
        assignment_path = assignment_dir / f"{result['key']}_spot_to_multilevel_ball.csv"
        pd.DataFrame(
            {
                "spot_id": result["obs_names"],
                "spatial_x": result["spatial"][:, 0],
                "spatial_y": result["spatial"][:, 1],
                "L1_ball": result["assignments"][1],
                "L2_ball": result["assignments"][2],
                "L3_ball": result["assignments"][3],
            }
        ).to_csv(assignment_path, index=False)
        assignment_paths.append(str(assignment_path))
        for level in (1, 2, 3):
            sizes = np.bincount(
                result["assignments"][level],
                minlength=result["centres"][level].shape[0],
            )
            summary_rows.append(
                {
                    "dataset": result["key"],
                    "display_name": result["title"],
                    "level": f"L{level}",
                    "n_spots": int(result["spatial"].shape[0]),
                    "n_balls": int(sizes.size),
                    "median_spots_per_ball": float(np.median(sizes)),
                    "p90_spots_per_ball": float(np.quantile(sizes, 0.90)),
                    "max_spots_per_ball": int(np.max(sizes)),
                    "formula3_configured_mode": result["formula3_audit"][level]["configured_mode"],
                    "formula3_configured_input": result["formula3_audit"][level]["configured_input"],
                    "next_level_weighted_mean_max_abs_error": result["formula3_audit"][level]["next_level_weighted_mean_max_abs_error"],
                    "next_level_weighted_mean_allclose_1e-5": result["formula3_audit"][level]["next_level_weighted_mean_allclose_1e-5"],
                }
            )
    summary_path = OUT_DIR / "multilevel_ball_size_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    assignment_manifest = OUT_DIR / "assignment_tables.json"
    assignment_manifest.write_text(json.dumps(assignment_paths, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path, assignment_manifest


def _write_report(results: list[dict[str, Any]], summary_path: Path) -> None:
    lines = [
        "# Selected-section multilevel granular-ball visualisation",
        "",
        "## Selected sections",
        "",
    ]
    for result in results:
        counts = [result["centres"][level].shape[0] for level in (1, 2, 3)]
        lines.append(
            f"- {result['title']}: {result['spatial'].shape[0]} spots; "
            f"L1/L2/L3 = {counts[0]}/{counts[1]}/{counts[2]} balls."
        )
    lines.extend(
        [
            "",
            "## Reading the figure",
            "",
            "- Each coloured region is one saved hard granular-ball membership at the displayed level.",
            "- The representation attached to every ball is the current-paper Formula (3), Z_b^(l) = |I_b|^{-1} sum_{i in I_b} F_i, evaluated directly from original member spots at each level.",
            "- Colours encode the ball centroid's spatial location and have no biological or cluster-label meaning.",
            "- Similar hues across levels arise because the same spatial colour field is used at L1/L2/L3; they are not label alignments.",
            "- Thin, medium and thick outlines in the nested panel denote L1, L2 and L3 boundaries, respectively.",
            "- Convex hulls are a visual summary of hard membership and may bridge a concave indentation; the exported spot-to-ball table is the exact assignment.",
            "",
            "## Interpretation",
            "",
            "L1 retains fine local tissue geometry, L2 merges neighbouring L1 units into intermediate spatial structures, and L3 provides the coarsest context used by the top-down consensus. These visualisations demonstrate geometric nesting only; they do not by themselves establish that L2/L3 correspond to annotated biological tissue hierarchies.",
            "The current result configurations explicitly use ball_representation.mode=mean and input=features. Formula (3) also implies that a parent Z equals the spot-count-weighted mean of its child-ball Z values; this identity was checked for L1-to-L2 and L2-to-L3, with errors reported in the summary table.",
            "",
            f"Ball-size statistics: `{summary_path}`.",
        ]
    )
    (OUT_DIR / "REPORT_CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "figure.dpi": 150})
    results = _load_selected()
    figures = []
    for index, result in enumerate(results, start=1):
        print(f"[{index}/{len(results)}] {result['title']}", flush=True)
        figures.append(str(_plot_individual(result)))
    overview = _plot_overview(results)
    summary_path, assignment_manifest = _save_tables(results)
    _write_report(results, summary_path)
    manifest = {
        "purpose": "review visualisation; not inserted into manuscript",
        "selected_sections": SELECTED_KEYS,
        "colour_semantics": "continuous two-dimensional spatial centroid field; not biological labels",
        "boundary_semantics": {
            "L1": "thin blue",
            "L2": "medium orange",
            "L3": "thick charcoal",
        },
        "figures": {"overview": str(overview), "individual": figures},
        "tables": {"ball_size_summary": str(summary_path), "assignments": str(assignment_manifest)},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(overview)


if __name__ == "__main__":
    main()

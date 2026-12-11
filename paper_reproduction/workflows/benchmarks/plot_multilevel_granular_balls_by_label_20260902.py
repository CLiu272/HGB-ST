"""Colour the selected L1/L2/L3 granular-ball overview by reference label.

Spot colours always denote the original reference annotation.  A faint hull
fill denotes each ball's majority reference label, while dark outlines denote
the saved hard granular-ball memberships.  The nested panel keeps coloured
reference spots in the background and overlays L1/L2/L3 boundaries.

This complements, rather than overwrites, the spatial-gradient overview.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull, QhullError

from HGB_ST.preprocessing import load_spatial_data  # noqa: E402
from benchmarks.plot_multilevel_granular_balls_20260902 import (  # noqa: E402
    BOUNDARY_ALPHAS,
    BOUNDARY_COLOURS,
    BOUNDARY_WIDTHS,
    OUT_DIR as BASE_OUT_DIR,
    _add_boundaries,
    _format_spatial_axis,
    _load_selected,
)


OUT_DIR = ROOT / "results" / "multilevel_granular_ball_visualization_by_label_20260902"

NATURE20 = [
    "#4E79A7", "#F28E2B", "#59A14F", "#E15759", "#B07AA1",
    "#76B7B2", "#EDC948", "#9C755F", "#FF9DA7", "#BAB0AC",
    "#6B8EAD", "#D99058", "#78A667", "#C86B6D", "#9C82B0",
    "#77A9A5", "#D8B84A", "#8E7468", "#D58E9C", "#8F969B",
]


def _display_label(value: str) -> str:
    return str(value).replace("_", " ")


def _label_data(result: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    config = result["run_config"]
    data_config = config["data"]
    label_key = data_config.get("label_key")
    if result["key"] == "DLPFC_151673":
        label_key = "ground_truth"
    loaded = load_spatial_data(
        data_config["path"],
        label_key=label_key,
        max_spots=data_config.get("max_spots"),
        seed=int(config.get("seed", 42)),
    )
    if loaded.labels is None:
        raise ValueError(f"No reference labels found for {result['key']}")
    codes = np.asarray(loaded.labels, dtype=np.int64)
    names = list(loaded.label_names or [str(value) for value in np.unique(codes)])
    if result["key"] == "BZ5":
        mapping = {"1": "L1", "2": "L2/3", "3": "L5", "4": "L6"}
        names = [mapping.get(str(name), str(name)) for name in names]

    # Align by spot identifier so the colour assignment is robust to any
    # reader-level ordering difference.
    lookup = {str(name): int(code) for name, code in zip(loaded.obs_names, codes)}
    aligned = np.asarray([lookup[str(name)] for name in result["obs_names"]], dtype=np.int64)
    if aligned.min() < 0 or aligned.max() >= len(names):
        raise ValueError(f"Invalid categorical reference codes for {result['key']}")
    observed = sorted(np.unique(aligned).tolist())
    remap = {old: new for new, old in enumerate(observed)}
    compact = np.asarray([remap[int(code)] for code in aligned], dtype=np.int64)
    compact_names = [_display_label(names[old]) for old in observed]
    return compact, compact_names


def _palette(n_labels: int) -> np.ndarray:
    if n_labels <= len(NATURE20):
        return np.asarray([to_rgb(value) for value in NATURE20[:n_labels]], dtype=np.float64)
    base = np.asarray([to_rgb(value) for value in cc.glasbey[:n_labels]], dtype=np.float64)
    # Slightly soften Glasbey for a print-friendly, Nature-style appearance.
    return np.clip(0.88 * base + 0.12, 0.0, 1.0)


def _majority_by_ball(
    spot_labels: np.ndarray,
    assignments: np.ndarray,
    n_balls: int,
) -> tuple[np.ndarray, np.ndarray]:
    majority = np.zeros(n_balls, dtype=np.int64)
    purity = np.zeros(n_balls, dtype=np.float64)
    for ball_id in range(n_balls):
        local = spot_labels[assignments == ball_id]
        counts = np.bincount(local)
        majority[ball_id] = int(np.argmax(counts))
        purity[ball_id] = float(np.max(counts) / max(1, local.size))
    return majority, purity


def _hull_polygons(spatial: np.ndarray, assignments: np.ndarray, n_balls: int) -> tuple[list[np.ndarray], list[int]]:
    polygons: list[np.ndarray] = []
    ball_ids: list[int] = []
    for ball_id in range(n_balls):
        points = np.unique(spatial[assignments == ball_id], axis=0)
        if points.shape[0] < 3:
            continue
        try:
            hull = ConvexHull(points)
        except QhullError:
            continue
        polygons.append(points[hull.vertices])
        ball_ids.append(ball_id)
    return polygons, ball_ids


def _add_majority_fills(
    axis: plt.Axes,
    result: dict[str, Any],
    level: int,
) -> None:
    assignments = result["assignments"][level]
    n_balls = result["centres"][level].shape[0]
    polygons, ball_ids = _hull_polygons(result["spatial"], assignments, n_balls)
    colours = [result["palette"][result["majority"][level][ball_id]] for ball_id in ball_ids]
    if polygons:
        axis.add_collection(
            PolyCollection(
                polygons,
                facecolors=colours,
                edgecolors="none",
                alpha=0.16,
                zorder=0,
            )
        )


def _scatter_reference(axis: plt.Axes, result: dict[str, Any], *, nested: bool) -> None:
    spatial = result["spatial"]
    size = max(2.0, min(7.5, 12500.0 / spatial.shape[0]))
    if nested:
        size *= 0.88
    axis.scatter(
        spatial[:, 0],
        spatial[:, 1],
        s=size,
        c=result["palette"][result["spot_labels"]],
        linewidths=0,
        alpha=0.88 if not nested else 0.72,
        rasterized=True,
        zorder=1,
    )


def _plot_level(axis: plt.Axes, result: dict[str, Any], level: int, show_title: bool) -> None:
    spatial = result["spatial"]
    assignments = result["assignments"][level]
    n_balls = result["centres"][level].shape[0]
    _add_majority_fills(axis, result, level)
    _scatter_reference(axis, result, nested=False)
    _add_boundaries(
        axis,
        spatial,
        assignments,
        n_balls,
        colour="#4D4D4D",
        linewidth={1: 0.56, 2: 0.74, 3: 0.98}[level],
        alpha={1: 0.68, 2: 0.76, 3: 0.86}[level],
        zorder=3,
    )
    if show_title:
        axis.set_title(f"L{level}", fontsize=11.5, fontweight="bold", pad=7)
    median_purity = float(np.median(result["purity"][level]))
    axis.text(
        0.01,
        0.015,
        f"{n_balls} balls | median purity={median_purity:.2f}",
        transform=axis.transAxes,
        fontsize=7.5,
        color="#4D4D4D",
        ha="left",
        va="bottom",
    )
    _format_spatial_axis(axis)


def _plot_nested(axis: plt.Axes, result: dict[str, Any], show_title: bool) -> None:
    _scatter_reference(axis, result, nested=True)
    for level in (1, 2, 3):
        _add_boundaries(
            axis,
            result["spatial"],
            result["assignments"][level],
            result["centres"][level].shape[0],
            colour=BOUNDARY_COLOURS[level],
            linewidth=BOUNDARY_WIDTHS[level],
            alpha=BOUNDARY_ALPHAS[level],
            zorder=level + 2,
        )
    if show_title:
        axis.set_title("Nested boundaries", fontsize=11.5, fontweight="bold", pad=7)
    handles = [
        Line2D([0], [0], color=BOUNDARY_COLOURS[level], lw=max(1.0, BOUNDARY_WIDTHS[level] * 1.5), label=f"L{level}")
        for level in (1, 2, 3)
    ]
    axis.legend(
        handles=handles,
        loc="lower left",
        frameon=False,
        fontsize=7.2,
        ncol=3,
        handlelength=1.4,
        handletextpad=0.3,
        columnspacing=0.8,
        borderaxespad=0.1,
    )
    _format_spatial_axis(axis)


def _plot_label_key(axis: plt.Axes, result: dict[str, Any], show_title: bool) -> None:
    axis.axis("off")
    if show_title:
        axis.set_title("Reference labels", fontsize=11.5, fontweight="bold", pad=7)
    n_labels = len(result["label_names"])
    handles = [
        Line2D(
            [0], [0], marker="o", linestyle="none",
            markerfacecolor=result["palette"][index], markeredgecolor="none",
            markersize=4.7, label=label,
        )
        for index, label in enumerate(result["label_names"])
    ]
    if n_labels <= 10:
        ncol, fontsize, spacing = 1, 7.7, 0.38
    elif n_labels <= 24:
        ncol, fontsize, spacing = 2, 6.8, 0.25
    else:
        ncol, fontsize, spacing = 3, 5.4, 0.12
    axis.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.0, 0.5),
        frameon=False,
        ncol=ncol,
        fontsize=fontsize,
        handletextpad=0.25,
        columnspacing=0.60,
        labelspacing=spacing,
        borderaxespad=0.0,
    )


def _augment_results() -> list[dict[str, Any]]:
    results = _load_selected()
    for result in results:
        spot_labels, label_names = _label_data(result)
        palette = _palette(len(label_names))
        majority: dict[int, np.ndarray] = {}
        purity: dict[int, np.ndarray] = {}
        for level in (1, 2, 3):
            majority[level], purity[level] = _majority_by_ball(
                spot_labels,
                result["assignments"][level],
                result["centres"][level].shape[0],
            )
        result.update(
            {
                "spot_labels": spot_labels,
                "label_names": label_names,
                "palette": palette,
                "majority": majority,
                "purity": purity,
            }
        )
    return results


def _plot_individual(result: dict[str, Any]) -> tuple[Path, Path]:
    label_ratio = 1.55 if len(result["label_names"]) > 24 else 1.15
    fig, axes = plt.subplots(
        1,
        5,
        figsize=(18.2 if label_ratio < 1.5 else 20.0, 4.2),
        gridspec_kw={"width_ratios": [1, 1, 1, 1, label_ratio]},
    )
    fig.subplots_adjust(left=0.02, right=0.995, top=0.88, bottom=0.07, wspace=0.07)
    for level in (1, 2, 3):
        _plot_level(axes[level - 1], result, level, show_title=True)
    _plot_nested(axes[3], result, show_title=True)
    _plot_label_key(axes[4], result, show_title=True)
    high = OUT_DIR / "individual" / f"{result['key']}_multilevel_granular_balls_by_label.png"
    review = OUT_DIR / "review" / f"{result['key']}_multilevel_granular_balls_by_label_review.png"
    high.parent.mkdir(parents=True, exist_ok=True)
    review.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(high, dpi=360, bbox_inches="tight", facecolor="white")
    fig.savefig(review, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return high, review


def _plot_overview(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    rows = len(results)
    fig, axes = plt.subplots(
        rows,
        5,
        figsize=(21.0, 3.55 * rows),
        squeeze=False,
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.65]},
    )
    fig.subplots_adjust(left=0.09, right=0.995, top=0.965, bottom=0.025, wspace=0.06, hspace=0.17)
    titles = ["L1", "L2", "L3", "Nested boundaries", "Reference labels"]
    for column, title in enumerate(titles):
        axes[0, column].set_title(title, fontsize=12, fontweight="bold", pad=8)
    for row, result in enumerate(results):
        for level in (1, 2, 3):
            _plot_level(axes[row, level - 1], result, level, show_title=False)
        _plot_nested(axes[row, 3], result, show_title=False)
        _plot_label_key(axes[row, 4], result, show_title=False)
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
    high = OUT_DIR / "selected_sections_multilevel_granular_ball_overview_by_label.png"
    review = OUT_DIR / "review" / "selected_sections_multilevel_granular_ball_overview_by_label_review.png"
    fig.savefig(high, dpi=270, bbox_inches="tight", facecolor="white")
    fig.savefig(review, dpi=90, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return high, review


def _save_tables(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    purity_rows: list[dict[str, Any]] = []
    colour_rows: list[dict[str, Any]] = []
    for result in results:
        for index, (label, colour) in enumerate(zip(result["label_names"], result["palette"])):
            colour_rows.append(
                {
                    "dataset": result["key"],
                    "label_id": index,
                    "reference_label": label,
                    "hex_colour": "#{:02X}{:02X}{:02X}".format(*np.rint(np.asarray(colour) * 255).astype(int)),
                }
            )
        for level in (1, 2, 3):
            values = result["purity"][level]
            purity_rows.append(
                {
                    "dataset": result["key"],
                    "display_name": result["title"],
                    "level": f"L{level}",
                    "n_reference_labels": len(result["label_names"]),
                    "n_balls": len(values),
                    "mean_majority_label_purity": float(np.mean(values)),
                    "median_majority_label_purity": float(np.median(values)),
                    "p10_majority_label_purity": float(np.quantile(values, 0.10)),
                    "fraction_pure_balls": float(np.mean(np.isclose(values, 1.0))),
                }
            )
    purity_path = OUT_DIR / "multilevel_reference_label_purity_summary.csv"
    colour_path = OUT_DIR / "reference_label_colour_key.csv"
    pd.DataFrame(purity_rows).to_csv(purity_path, index=False)
    pd.DataFrame(colour_rows).to_csv(colour_path, index=False)
    return purity_path, colour_path


def _write_report(results: list[dict[str, Any]], purity_path: Path, colour_path: Path) -> None:
    lines = [
        "# Label-coloured multilevel granular-ball overview",
        "",
        "- Spot colour is the original reference annotation and remains fixed across L1/L2/L3.",
        "- The faint hull fill is the majority reference label within each granular ball.",
        "- Dark outlines are saved hard granular-ball memberships, not reference boundaries.",
        "- In the nested panel, blue/orange/charcoal outlines denote L1/L2/L3.",
        "- The figure is diagnostic: reference labels are used only after model fitting and do not participate in hierarchy construction.",
        "",
        "Datasets and label counts:",
    ]
    for result in results:
        lines.append(f"- {result['title']}: {len(result['label_names'])} reference labels.")
    lines.extend(
        [
            "",
            f"Ball-label purity statistics: `{purity_path}`.",
            f"Exact label-colour mapping: `{colour_path}`.",
            f"The original spatial-gradient figure remains at `{BASE_OUT_DIR}`.",
        ]
    )
    (OUT_DIR / "REPORT_CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "figure.dpi": 150})
    results = _augment_results()
    individual = []
    for index, result in enumerate(results, start=1):
        print(f"[{index}/{len(results)}] {result['title']}", flush=True)
        high, review = _plot_individual(result)
        individual.append({"dataset": result["title"], "high_resolution": str(high), "review": str(review)})
    overview, review_overview = _plot_overview(results)
    purity_path, colour_path = _save_tables(results)
    _write_report(results, purity_path, colour_path)
    manifest = {
        "purpose": "label-coloured review figure; not inserted into manuscript",
        "spot_colour": "original reference annotation",
        "ball_fill": "majority reference annotation within the saved hard ball",
        "overview": str(overview),
        "review_overview": str(review_overview),
        "individual": individual,
        "tables": {"purity": str(purity_path), "colour_key": str(colour_path)},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(overview)


if __name__ == "__main__":
    main()

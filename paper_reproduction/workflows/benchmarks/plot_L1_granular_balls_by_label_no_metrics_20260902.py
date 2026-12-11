"""Extract label-coloured L1 granular-ball panels without metric text."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt

from benchmarks.plot_multilevel_granular_balls_20260902 import (  # noqa: E402
    _add_boundaries,
    _format_spatial_axis,
)
from benchmarks.plot_multilevel_granular_balls_by_label_20260902 import (  # noqa: E402
    _add_majority_fills,
    _augment_results,
    _plot_label_key,
    _scatter_reference,
)


OUT_DIR = ROOT / "results" / "L1_granular_ball_visualization_by_label_no_metrics_20260902"


def _plot_l1(axis: plt.Axes, result: dict[str, Any], *, show_title: bool) -> None:
    level = 1
    assignments = result["assignments"][level]
    n_balls = result["centres"][level].shape[0]
    _add_majority_fills(axis, result, level)
    _scatter_reference(axis, result, nested=False)
    _add_boundaries(
        axis,
        result["spatial"],
        assignments,
        n_balls,
        colour="#4D4D4D",
        linewidth=0.58,
        alpha=0.72,
        zorder=3,
    )
    if show_title:
        axis.set_title("L1 granular balls", fontsize=11.5, fontweight="bold", pad=8)
    _format_spatial_axis(axis)


def _plot_individual(result: dict[str, Any]) -> tuple[Path, Path]:
    label_ratio = 1.62 if len(result["label_names"]) > 24 else 1.20
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(8.0 if label_ratio < 1.5 else 9.4, 4.35),
        gridspec_kw={"width_ratios": [1, label_ratio]},
    )
    fig.subplots_adjust(left=0.03, right=0.99, top=0.88, bottom=0.06, wspace=0.08)
    _plot_l1(axes[0], result, show_title=True)
    _plot_label_key(axes[1], result, show_title=True)
    high = OUT_DIR / "individual" / f"{result['key']}_L1_by_label_no_metrics.png"
    review = OUT_DIR / "review" / f"{result['key']}_L1_by_label_no_metrics_review.png"
    high.parent.mkdir(parents=True, exist_ok=True)
    review.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(high, dpi=380, bbox_inches="tight", facecolor="white")
    fig.savefig(review, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return high, review


def _plot_overview(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    rows = len(results)
    fig, axes = plt.subplots(
        rows,
        2,
        figsize=(9.7, 3.55 * rows),
        squeeze=False,
        gridspec_kw={"width_ratios": [1, 1.65]},
    )
    fig.subplots_adjust(left=0.16, right=0.995, top=0.965, bottom=0.025, wspace=0.08, hspace=0.17)
    axes[0, 0].set_title("L1 granular balls", fontsize=12, fontweight="bold", pad=8)
    axes[0, 1].set_title("Reference labels", fontsize=12, fontweight="bold", pad=8)
    for row, result in enumerate(results):
        _plot_l1(axes[row, 0], result, show_title=False)
        _plot_label_key(axes[row, 1], result, show_title=False)
        axes[row, 0].text(
            -0.21,
            0.5,
            result["title"],
            transform=axes[row, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
        )
    high = OUT_DIR / "selected_sections_L1_granular_balls_by_label_no_metrics.png"
    review = OUT_DIR / "review" / "selected_sections_L1_granular_balls_by_label_no_metrics_review.png"
    fig.savefig(high, dpi=320, bbox_inches="tight", facecolor="white")
    fig.savefig(review, dpi=115, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return high, review


def _plot_horizontal_overview(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    """Place all five L1 maps in one row with dataset-specific keys below."""
    columns = len(results)
    fig, axes = plt.subplots(
        2,
        columns,
        figsize=(4.75 * columns, 7.2),
        squeeze=False,
        gridspec_kw={"height_ratios": [1.0, 0.48]},
    )
    fig.subplots_adjust(left=0.018, right=0.995, top=0.945, bottom=0.035, wspace=0.11, hspace=0.01)
    for column, result in enumerate(results):
        _plot_l1(axes[0, column], result, show_title=False)
        axes[0, column].set_title(result["title"], fontsize=10.7, fontweight="bold", pad=8)
        _plot_label_key(axes[1, column], result, show_title=False)
        axes[1, column].text(
            0.0,
            0.98,
            "Reference labels",
            transform=axes[1, column].transAxes,
            fontsize=8.3,
            fontweight="bold",
            ha="left",
            va="top",
        )
    high = OUT_DIR / "selected_sections_L1_granular_balls_by_label_horizontal.png"
    review = OUT_DIR / "review" / "selected_sections_L1_granular_balls_by_label_horizontal_review.png"
    fig.savefig(high, dpi=340, bbox_inches="tight", facecolor="white")
    fig.savefig(review, dpi=125, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return high, review


def _plot_horizontal_maps_only(results: list[dict[str, Any]]) -> tuple[Path, Path, Path]:
    """Publication layout: four maps only, without reference-label keys."""
    columns = len(results)
    fig, axes = plt.subplots(1, columns, figsize=(4.65 * columns, 4.6), squeeze=False)
    fig.subplots_adjust(left=0.018, right=0.995, top=0.91, bottom=0.025, wspace=0.10)
    for column, result in enumerate(results):
        axis = axes[0, column]
        _plot_l1(axis, result, show_title=False)
        axis.set_title(result["title"], fontsize=10.8, fontweight="bold", pad=8)
    stem = OUT_DIR / "selected_sections_L1_granular_balls_horizontal_no_reference_labels"
    png = stem.with_suffix(".png")
    pdf = stem.with_suffix(".pdf")
    review = OUT_DIR / "review" / f"{stem.name}_review.png"
    fig.savefig(png, dpi=380, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, dpi=380, bbox_inches="tight", facecolor="white")
    fig.savefig(review, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png, pdf, review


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
    horizontal_results = [result for result in results if result["key"] != "BZ5"]
    horizontal, review_horizontal = _plot_horizontal_overview(horizontal_results)
    maps_only_png, maps_only_pdf, review_maps_only = _plot_horizontal_maps_only(horizontal_results)
    manifest = {
        "purpose": "L1-only label-coloured review figure without metric annotations",
        "removed_text": ["number of balls", "median label purity", "other metric annotations"],
        "retained": ["dataset names", "L1 title", "reference-label legends"],
        "overview": str(overview),
        "review_overview": str(review_overview),
        "horizontal_overview": str(horizontal),
        "review_horizontal_overview": str(review_horizontal),
        "horizontal_datasets": [result["title"] for result in horizontal_results],
        "horizontal_excluded": ["mPFC STARmap BZ5"],
        "publication_maps_only_png": str(maps_only_png),
        "publication_maps_only_pdf": str(maps_only_pdf),
        "review_publication_maps_only": str(review_maps_only),
        "publication_removed": ["Reference labels heading", "all label keys", "all metric annotations"],
        "individual": individual,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(maps_only_pdf)


if __name__ == "__main__":
    main()

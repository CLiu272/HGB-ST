"""Create a current-revision DLPFC marker--SVG heatmap for the manuscript."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.publication_validation_20260814 import (
    prepare_grouped_marker_heatmaps as grouped,
)


BIOLOGY_ROOT = (
    ROOT
    / "results"
    / "dlpfc_shared_parameter_tuning_20260823"
    / "biological_validation"
)
PREDICTION = (
    ROOT
    / "results"
    / "dlpfc_shared_parameter_tuning_20260823"
    / "final_shared_config"
    / "151673"
    / "spot_clusters.csv"
)
FIGURE_ROOT = (
    ROOT / "HGB-ST Bioinformatics" / "paper" / "latex" / "figures" / "dlpfc"
)
RESULT_ROOT = ROOT / "results" / "dlpfc_shared_parameter_tuning_20260823"


def main() -> None:
    grouped._style()
    panel = grouped._load_panel(
        "DLPFC_151673",
        "DLPFC 151673",
        biology_root=BIOLOGY_ROOT,
        prediction_path=PREDICTION,
        max_genes_per_domain=2,
    )

    figure = plt.figure(figsize=(7.25, 3.25))
    grid = figure.add_gridspec(
        1,
        2,
        width_ratios=[1.0, 0.025],
        left=0.075,
        right=0.965,
        bottom=0.30,
        top=0.70,
        wspace=0.055,
    )
    axis = figure.add_subplot(grid[0, 0])
    color_axis = figure.add_subplot(grid[0, 1])
    image = grouped._draw_grouped_heatmap(axis, panel, "a", title_pad=47)
    axis.set_title("DLPFC 151673", loc="left", fontweight="bold", pad=47)
    colorbar = figure.colorbar(image, cax=color_axis)
    colorbar.set_ticks([0.0, 0.5, 1.0])
    colorbar.set_label("Scaled mean expression", rotation=90, labelpad=7)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png", "svg"):
        options = {"dpi": 320} if extension == "png" else {}
        figure.savefig(
            FIGURE_ROOT / f"dlpfc_151673_current_marker_svg.{extension}",
            bbox_inches="tight",
            **options,
        )
    plt.close(figure)

    manifest = panel.selected_rows.copy()
    manifest["scaling"] = "per-gene min-max scaling of cluster-mean log expression"
    manifest["prediction"] = PREDICTION.relative_to(ROOT).as_posix()
    manifest.to_csv(RESULT_ROOT / "dlpfc_marker_svg_figure_manifest.csv", index=False)


if __name__ == "__main__":
    main()

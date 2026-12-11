"""Create manuscript comparison figures with histology behind every method.

The three Visium figures retain the earlier 2-by-6 comparison composition:
reference annotation, HGB-ST, and ten baseline methods. Histology is used only
as a display background. Predicted identifiers are Hungarian-aligned to the
annotation identifiers only for color consistency; metrics are computed from
the original predictions.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from sklearn.metrics import adjusted_rand_score

from benchmarks.dlpfc_official_20260810.plot_slice_comparison import (
    METHODS,
    align_for_display as align_dlpfc,
    prediction_path as dlpfc_prediction_path,
    read_prediction as read_dlpfc_prediction,
)
from benchmarks.external_official_20260811.plot_spatial_2x6_completed import (
    _mouse_source,
    _read_prediction as read_external_prediction,
    _standard_source,
    align_for_display as align_external,
)
from benchmarks.histology_overlay_review_20260814.generate_review import (
    OverlayData,
    _load_dlpfc,
    _load_visium,
    _palette,
    _plot_overlay,
    _style,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = (
    ROOT
    / "paper"
    / "bioinformatics_before_round1"
    / "figures"
    / "spatial_comparisons"
)
DLPFC_BENCHMARK = ROOT / "results" / "dlpfc_official_benchmark_20260810"
EXPECTED_EXTERNAL = (
    ROOT
    / "results"
    / "HGB_ST_publication_visualizations_20260814"
    / "external_datasets"
    / "external_panel_manifest_completed.csv"
)
EXPECTED_DLPFC = (
    ROOT
    / "results"
    / "HGB_ST_publication_visualizations_20260814"
    / "DLPFC"
    / "dlpfc_spatial_panel_manifest.csv"
)


def _load_method_predictions(
    dataset: OverlayData,
) -> tuple[list[tuple[str, np.ndarray, float]], list[dict[str, object]]]:
    """Load the exact saved outputs used by the manuscript benchmark."""
    panels: list[tuple[str, np.ndarray, float]] = []
    records: list[dict[str, object]] = []
    for method in METHODS:
        if dataset.key == "DLPFC_151673":
            source = dlpfc_prediction_path(DLPFC_BENCHMARK, method, "151673")
            prediction = read_dlpfc_prediction(
                source, method, np.asarray(dataset.data.obs_names)
            )
            displayed = align_dlpfc(dataset.truth, prediction)
        elif dataset.key == "Human_Breast_Cancer":
            source_spec = _standard_source(method, dataset.key)
            source = source_spec.path
            prediction = read_external_prediction(
                source_spec, np.asarray(dataset.data.obs_names)
            )
            displayed = align_external(dataset.truth, prediction)
        elif dataset.key == "Mouse_Brain_Anterior_K52":
            source_spec = _mouse_source(method)
            source = source_spec.path
            prediction = read_external_prediction(
                source_spec, np.asarray(dataset.data.obs_names)
            )
            displayed = align_external(dataset.truth, prediction)
        else:
            raise ValueError(f"Unsupported manuscript dataset: {dataset.key}")

        ari = float(adjusted_rand_score(dataset.truth, prediction))
        panels.append((method, displayed, ari))
        records.append(
            {
                "dataset": dataset.key,
                "method": method,
                "n_spots": len(dataset.truth),
                "ground_truth_k": dataset.n_classes,
                "predicted_k": int(np.unique(prediction).size),
                "ARI": ari,
                "prediction_file": source.relative_to(ROOT).as_posix(),
                "histology_used_as_model_input": False,
                "hungarian_alignment_for_color_display_only": True,
            }
        )
    return panels, records


def _verify_metrics(records: list[dict[str, object]]) -> None:
    """Require every plotted ARI to equal the previously audited figure value."""
    plotted = pd.DataFrame(records)
    external = pd.read_csv(EXPECTED_EXTERNAL)
    external = external.loc[
        external["dataset"].isin(["Human_Breast_Cancer", "Mouse_Brain_Anterior"])
        & external["method"].isin(METHODS)
        & external["status"].eq("completed")
    ].copy()
    external["dataset"] = external["dataset"].replace(
        {"Mouse_Brain_Anterior": "Mouse_Brain_Anterior_K52"}
    )
    dlpfc = pd.read_csv(EXPECTED_DLPFC)
    dlpfc = dlpfc.loc[dlpfc["slice"].astype(str).eq("151673")].copy()
    dlpfc["dataset"] = "DLPFC_151673"
    expected = pd.concat(
        [
            external[["dataset", "method", "ARI"]],
            dlpfc[["dataset", "method", "ARI"]],
        ],
        ignore_index=True,
    ).rename(columns={"ARI": "expected_ARI"})
    checked = plotted.merge(expected, on=["dataset", "method"], how="left")
    if checked["expected_ARI"].isna().any():
        missing = checked.loc[
            checked["expected_ARI"].isna(), ["dataset", "method"]
        ].to_dict("records")
        raise AssertionError(f"Missing audited metric rows: {missing}")
    if not np.allclose(checked["ARI"], checked["expected_ARI"], atol=5e-10):
        mismatch = checked.loc[
            ~np.isclose(checked["ARI"], checked["expected_ARI"], atol=5e-10),
            ["dataset", "method", "ARI", "expected_ARI"],
        ]
        raise AssertionError(f"Plotted metrics differ from audited values:\n{mismatch}")


def _add_legend(
    axis: plt.Axes, dataset: OverlayData, cmap: ListedColormap
) -> None:
    axis.axis("off")
    axis.set_title("Color / annotated class", loc="left", fontsize=14.0, pad=6)
    handles = [
        Patch(facecolor=cmap.colors[index], edgecolor="none", label=name)
        for index, name in enumerate(dataset.class_names)
    ]
    if dataset.n_classes > 36:
        ncol, fontsize, spacing = 2, 7.4, 0.17
    elif dataset.n_classes > 12:
        ncol, fontsize, spacing = 1, 10.2, 0.26
    else:
        ncol, fontsize, spacing = 1, 11.5, 0.47
    axis.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        frameon=False,
        borderaxespad=0.0,
        ncol=ncol,
        fontsize=fontsize,
        labelspacing=spacing,
        handlelength=0.85,
        handleheight=0.72,
        handletextpad=0.38,
        columnspacing=0.72,
    )


def _create_dataset_figure(
    dataset: OverlayData,
    stem_name: str,
    *,
    panel_letters: bool = True,
    figure_title: bool = True,
) -> tuple[Path, Path, list[dict[str, object]]]:
    method_panels, records = _load_method_predictions(dataset)
    panels: list[tuple[str, np.ndarray, float | None]] = [
        ("Reference annotation", dataset.truth, None)
    ]
    panels.extend(method_panels)
    if len(panels) != 12:
        raise AssertionError(f"{dataset.key}: expected 12 panels, found {len(panels)}")

    cmap, norm = _palette(dataset.n_classes)
    figure = plt.figure(figsize=(19.4, 6.65), constrained_layout=True)
    outer = figure.add_gridspec(1, 2, width_ratios=[12.0, 1.70])
    panel_grid = outer[0, 0].subgridspec(2, 12)
    axes = []
    for index in range(12):
        row = index // 6
        start = 2 * (index % 6)
        axes.append(figure.add_subplot(panel_grid[row, start : start + 2]))
    legend_axis = figure.add_subplot(outer[0, 1])

    for index, (method, labels, ari) in enumerate(panels):
        axis = axes[index]
        _plot_overlay(axis, dataset, labels, cmap, norm, point_scale=0.54)
        title = method if ari is None else f"{method}\nARI={ari:.3f}"
        axis.set_title(title, fontsize=13.3, pad=3.0)
        if panel_letters:
            axis.text(
                0.012,
                0.985,
                chr(ord("a") + index),
                transform=axis.transAxes,
                va="top",
                ha="left",
                fontsize=12.0,
                fontweight="bold",
                bbox={
                    "boxstyle": "round,pad=0.10",
                    "fc": "white",
                    "ec": "none",
                    "alpha": 0.76,
                },
                zorder=6,
            )

    _add_legend(legend_axis, dataset, cmap)
    if figure_title:
        figure.suptitle(dataset.title, fontsize=20.0)
    pdf_path = OUTPUT / f"{stem_name}.pdf"
    png_path = OUTPUT / f"{stem_name}.png"
    # Rasterized spots and the histology layer remain sharp at manuscript scale
    # while avoiding publication-hostile PDF sizes from 600-dpi rasterization.
    figure.savefig(pdf_path, dpi=250, bbox_inches="tight")
    figure.savefig(png_path, dpi=350, bbox_inches="tight")
    plt.close(figure)
    return pdf_path, png_path, records


def create_figures() -> list[Path]:
    _style()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    datasets = [
        (
            _load_dlpfc(),
            "dlpfc_151673_histology_all_methods",
        ),
        (
            _load_visium(
                "Human_Breast_Cancer",
                "Human Breast Cancer",
                outline_boundaries=False,
            ),
            "hbc_histology_all_methods",
        ),
        (
            _load_visium(
                "Mouse_Brain_Anterior_K52",
                "Mouse Brain Anterior",
                outline_boundaries=True,
            ),
            "mouse_brain_anterior_histology_all_methods",
        ),
    ]
    outputs: list[Path] = []
    all_records: list[dict[str, object]] = []
    for dataset, stem in datasets:
        # Figure S1 already has outer (a)/(b) labels in LaTeX.
        pdf_path, png_path, records = _create_dataset_figure(
            dataset, stem, panel_letters=stem == "dlpfc_151673_histology_all_methods"
        )
        outputs.extend([pdf_path, png_path])
        all_records.extend(records)
    _verify_metrics(all_records)
    manifest = OUTPUT / "histology_overlay_all_methods_manifest.csv"
    pd.DataFrame(all_records).to_csv(manifest, index=False)
    outputs.append(manifest)
    return outputs


if __name__ == "__main__":
    for output in create_figures():
        print(output)

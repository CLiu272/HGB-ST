"""Prepare reference-style grouped marker-SVG heatmaps for the manuscript.

Domains are rows and marker genes are columns. Genes are grouped by the
post-inference annotation attached to the domain in which they were selected,
with brackets above the heatmap. Each gene column is min-max scaled to [0, 1]
across domain-level mean expression, matching the supplied visual reference.

The manuscript figure uses DLPFC 151673 and STARmap because their biological
validation partitions match the reported benchmark partitions. An HBC review
PNG is generated separately; it is not inserted into the manuscript because
its existing marker statistics were computed from a different saved HGB-ST
partition than the HBC comparison table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmarks.publication_validation_20260814.biological_validation import (
    DATASETS,
    _cluster_means,
    _deduplicate_genes,
    _load_predictions,
    _normalize_log,
    load_dataset,
)


ROOT = Path(__file__).resolve().parents[2]
BIOLOGY_ROOT = (
    ROOT / "results" / "publication_validation_20260814" / "biological_validation"
)
FIGURE_ROOT = (
    ROOT
    / "HGB-ST Bioinformatics"
    / "paper"
    / "latex"
    / "figures"
    / "biological_validation"
)
REVIEW_ROOT = ROOT / "output" / "marker_svg_reference_style_review_20260814"


@dataclass
class HeatmapPanel:
    dataset: str
    title: str
    values: np.ndarray
    row_labels: list[str]
    genes: list[str]
    gene_groups: list[str]
    selected_rows: pd.DataFrame


DOMAIN_ORDER = {
    "DLPFC_151673": ["Layer1", "Layer2", "Layer3", "Layer4", "Layer5", "Layer6", "WM"],
    "STARmap_visual_cortex": ["L1", "L2/3", "L4", "L5", "L6", "CC", "HPC"],
}


def _as_bool(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower().eq("true")


def _family(annotation: str) -> str:
    if annotation.startswith("Tumor_edge"):
        return "Tumour edge"
    if annotation.startswith("DCIS/LCIS"):
        return "DCIS/LCIS"
    if annotation.startswith("Healthy"):
        return "Healthy"
    if annotation.startswith("IDC"):
        return "IDC"
    return annotation


def _annotation_sort_key(dataset: str, annotation: str) -> tuple[int, int, str]:
    if dataset in DOMAIN_ORDER:
        order = DOMAIN_ORDER[dataset]
        return (order.index(annotation) if annotation in order else 999, 0, annotation)
    family_order = {"Healthy": 0, "DCIS/LCIS": 1, "IDC": 2, "Tumour edge": 3}
    family = _family(annotation)
    suffix = annotation.rsplit("_", 1)[-1]
    number = int(suffix) if suffix.isdigit() else 999
    return (family_order.get(family, 999), number, annotation)


def _group_label(dataset: str, annotation: str) -> str:
    if dataset == "DLPFC_151673":
        return annotation.replace("Layer", "L")
    if dataset == "Human_Breast_Cancer":
        return _family(annotation)
    return annotation


def _load_panel(
    dataset: str,
    title: str,
    *,
    biology_root: Path = BIOLOGY_ROOT,
    prediction_path: Path | None = None,
    max_genes_per_domain: int = 2,
) -> HeatmapPanel:
    data = _deduplicate_genes(load_dataset(dataset))
    expression = _normalize_log(data.expression)
    prediction = _load_predictions(
        data,
        prediction_path
        if prediction_path is not None
        else Path(DATASETS[dataset]["prediction"]),
    )
    mapping_table = pd.read_csv(
        biology_root / dataset / "cluster_annotation_mapping.csv"
    )
    annotation_map = {
        int(row.cluster): str(row.mapped_annotation)
        for row in mapping_table.itertuples(index=False)
    }
    marker_table = pd.read_csv(
        biology_root / dataset / "domain_markers_top200.csv"
    )
    marker_table["marker_svg_pass"] = _as_bool(marker_table["marker_svg_pass"])

    selected_records: list[dict[str, object]] = []
    seen: set[str] = set()
    # Replicate the source heatmap selection exactly: take the two strongest
    # marker-SVGs per numeric cluster, then remove duplicated genes globally.
    for cluster in sorted(int(value) for value in np.unique(prediction)):
        candidates = marker_table.loc[
            marker_table["cluster"].astype(int).eq(cluster)
            & marker_table["marker_svg_pass"]
        ].sort_values(["p_adjust_bh_marker", "morans_I"], ascending=[True, True])
        for row in candidates.head(max_genes_per_domain).itertuples(index=False):
            gene = str(row.gene)
            if gene in seen:
                continue
            seen.add(gene)
            annotation = annotation_map[cluster]
            selected_records.append(
                {
                    "dataset": dataset,
                    "gene": gene,
                    "target_cluster": cluster,
                    "target_annotation": annotation,
                    "display_group": _group_label(dataset, annotation),
                    "avg_log2FC": float(row.avg_log2FC),
                    "morans_I": float(row.morans_I),
                    "p_adjust_bh_marker": float(row.p_adjust_bh_marker),
                    "p_adjust_bh_svg": float(row.p_adjust_bh_svg),
                }
            )
    selected = pd.DataFrame(selected_records)
    if selected.empty:
        raise ValueError(f"No marker-SVG genes were selected for {dataset}")

    selected["group_order"] = selected["target_annotation"].map(
        lambda value: _annotation_sort_key(dataset, str(value))
    )
    selected = selected.sort_values(
        ["group_order", "target_cluster", "p_adjust_bh_marker", "morans_I"]
    ).reset_index(drop=True)
    genes = selected["gene"].astype(str).tolist()

    means_gene_by_cluster, retained, clusters = _cluster_means(
        expression, prediction, data.genes, genes
    )
    if retained != genes:
        raise AssertionError(f"Gene ordering changed while loading {dataset}")
    cluster_index = {cluster: index for index, cluster in enumerate(clusters)}
    ordered_clusters = sorted(
        clusters,
        key=lambda cluster: _annotation_sort_key(dataset, annotation_map[cluster]),
    )
    means = means_gene_by_cluster[:, [cluster_index[c] for c in ordered_clusters]].T
    minimum = means.min(axis=0, keepdims=True)
    maximum = means.max(axis=0, keepdims=True)
    scaled = (means - minimum) / np.maximum(maximum - minimum, 1e-8)
    row_labels = [
        _group_label(dataset, annotation_map[cluster])
        if dataset != "Human_Breast_Cancer"
        else annotation_map[cluster].replace("Tumor_edge", "Tumour edge").replace("_", " ")
        for cluster in ordered_clusters
    ]
    return HeatmapPanel(
        dataset=dataset,
        title=title,
        values=scaled,
        row_labels=row_labels,
        genes=genes,
        gene_groups=selected["display_group"].astype(str).tolist(),
        selected_rows=selected,
    )


def _group_spans(groups: list[str]) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    start = 0
    for index in range(1, len(groups) + 1):
        if index == len(groups) or groups[index] != groups[start]:
            spans.append((groups[start], start, index))
            start = index
    return spans


def _draw_grouped_heatmap(
    axis: plt.Axes,
    panel: HeatmapPanel,
    panel_letter: str,
    title_pad: float,
) -> mpl.image.AxesImage:
    image = axis.imshow(
        panel.values,
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
    )
    n_rows, n_columns = panel.values.shape
    axis.set_xticks(np.arange(n_columns))
    axis.set_xticklabels(
        panel.genes,
        rotation=68,
        ha="right",
        va="top",
        rotation_mode="anchor",
        fontstyle="italic",
    )
    axis.set_yticks(np.arange(n_rows))
    axis.set_yticklabels(panel.row_labels, rotation=0)
    axis.set_xlabel("Marker-SVG gene")
    axis.set_ylabel("HGB-ST domain")
    axis.set_xticks(np.arange(-0.5, n_columns, 1), minor=True)
    axis.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.42)
    axis.tick_params(which="minor", bottom=False, left=False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.75)
        spine.set_color("#222222")

    transform = axis.get_xaxis_transform()
    spans = _group_spans(panel.gene_groups)
    for group_index, (label, start, end) in enumerate(spans):
        left = start - 0.42
        right = end - 0.58
        axis.plot(
            [left, left, right, right],
            [1.025, 1.065, 1.065, 1.025],
            transform=transform,
            color="#222222",
            linewidth=0.80,
            clip_on=False,
        )
        axis.text(
            (start + end - 1) / 2,
            1.083,
            label,
            transform=transform,
            ha="center",
            va="bottom",
            fontsize=8.0 if len(spans) > 10 else 8.8,
            rotation=0,
            clip_on=False,
        )
        if group_index < len(spans) - 1:
            axis.axvline(end - 0.5, color="#454545", linewidth=0.75)

    axis.set_title(
        f"({panel_letter}) {panel.title}",
        loc="left",
        fontsize=12.0,
        fontweight="bold",
        pad=title_pad,
    )
    return image


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 12.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 8.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _create_main_figure(
    dlpfc: HeatmapPanel, starmap: HeatmapPanel
) -> tuple[Path, Path]:
    figure = plt.figure(figsize=(12.4, 4.9))
    grid = figure.add_gridspec(
        1,
        3,
        width_ratios=[1.0, 1.0, 0.035],
        left=0.060,
        right=0.955,
        bottom=0.275,
        top=0.690,
        wspace=0.22,
    )
    axis_a = figure.add_subplot(grid[0, 0])
    axis_b = figure.add_subplot(grid[0, 1])
    color_axis = figure.add_subplot(grid[0, 2])
    image = _draw_grouped_heatmap(axis_a, dlpfc, "a", title_pad=47)
    _draw_grouped_heatmap(axis_b, starmap, "b", title_pad=47)
    colorbar = figure.colorbar(image, cax=color_axis)
    colorbar.set_ticks([0.0, 0.5, 1.0])
    colorbar.set_label("Scaled mean expression", rotation=90, labelpad=8)

    pdf_path = FIGURE_ROOT / "marker_svg_grouped_expression_main.pdf"
    png_path = FIGURE_ROOT / "marker_svg_grouped_expression_main.png"
    figure.savefig(pdf_path, dpi=300, bbox_inches="tight")
    figure.savefig(png_path, dpi=320, bbox_inches="tight")
    plt.close(figure)
    return pdf_path, png_path


def _create_hbc_review(hbc: HeatmapPanel) -> tuple[Path, Path]:
    figure = plt.figure(figsize=(12.6, 7.2))
    grid = figure.add_gridspec(
        1,
        2,
        width_ratios=[1.0, 0.026],
        left=0.135,
        right=0.955,
        bottom=0.245,
        top=0.735,
        wspace=0.08,
    )
    axis = figure.add_subplot(grid[0, 0])
    color_axis = figure.add_subplot(grid[0, 1])
    image = _draw_grouped_heatmap(axis, hbc, "c", title_pad=48)
    colorbar = figure.colorbar(image, cax=color_axis)
    colorbar.set_ticks([0.0, 0.5, 1.0])
    colorbar.set_label("Scaled mean expression", rotation=90, labelpad=8)
    full = REVIEW_ROOT / "hbc_marker_svg_reference_style_review.png"
    preview = REVIEW_ROOT / "hbc_marker_svg_reference_style_preview.png"
    figure.savefig(full, dpi=260, bbox_inches="tight")
    figure.savefig(preview, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return full, preview


def create_outputs() -> list[Path]:
    _style()
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    REVIEW_ROOT.mkdir(parents=True, exist_ok=True)
    dlpfc = _load_panel("DLPFC_151673", "DLPFC 151673")
    starmap = _load_panel("STARmap_visual_cortex", "STARmap visual cortex")
    hbc = _load_panel("Human_Breast_Cancer", "Human Breast Cancer")
    pdf_path, png_path = _create_main_figure(dlpfc, starmap)
    hbc_full, hbc_preview = _create_hbc_review(hbc)

    manifest = pd.concat(
        [dlpfc.selected_rows, starmap.selected_rows, hbc.selected_rows],
        ignore_index=True,
    )
    manifest["scaling"] = "per-gene min-max scaling of cluster-mean log expression"
    manifest_path = REVIEW_ROOT / "marker_svg_reference_style_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    return [pdf_path, png_path, hbc_full, hbc_preview, manifest_path]


if __name__ == "__main__":
    for output in create_outputs():
        print(output)

"""Publication spatial panels with completed SpaGCN/GraphST external results."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import colorcet as cc
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from .common import DEFAULT_MANIFEST, load_external


ROOT = Path(__file__).resolve().parents[2]
STANDARD = ROOT / "results" / "external_official_benchmark_20260811"
SPARSE = ROOT / "results" / "external_spagcn_graphst_sparse_20260812"
MOUSE = ROOT / "results" / "mouse_brain_anterior_52_20260812"
MOUSE_SPARSE = ROOT / "results" / "external_spagcn_graphst_mouse_brain_k52_20260812"
MOUSE_SELECTED = ROOT / "results" / "mouse_brain_anterior_52_tuning_20260812"
MOUSE_MANIFEST = ROOT / "benchmarks" / "mouse_brain_52_20260812" / "manifest.yaml"
OUTPUT = (
    ROOT
    / "results"
    / "HGB_ST_publication_visualizations_20260814"
    / "external_datasets"
)

DATASET_TITLES = {
    "Human_Breast_Cancer": "Human Breast Cancer",
    "MOSTA_E9.5_E1S1": "MOSTA E9.5 E1S1",
    "STARmap_visual_cortex": "STARmap Visual Cortex",
    "Mouse_Brain_Anterior": "Mouse Brain Anterior",
}

METHODS = [
    "HGB-ST",
    "Leiden",
    "UTAG",
    "BANKSY",
    "BayesSpace",
    "SpaGCN",
    "STAGATE",
    "GraphST",
    "MENDER",
    "BASS",
    "DR-SC",
]
STANDARD_DATASETS = [
    "Human_Breast_Cancer",
    "MOSTA_E9.5_E1S1",
    "STARmap_visual_cortex",
]


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


@dataclass(frozen=True)
class PredictionSource:
    path: Path
    column: str = "prediction"
    display_name: str | None = None
    note: str = ""


def _standard_source(method: str, dataset: str) -> PredictionSource:
    if method in {"SpaGCN", "GraphST"}:
        return PredictionSource(SPARSE / "predictions" / method / f"{dataset}.csv")
    if method in {"BANKSY", "STAGATE"}:
        return PredictionSource(
            STANDARD / "native_mclust_results" / "predictions" / method / f"{dataset}.csv"
        )
    if method in {"BayesSpace", "BASS", "DR-SC"}:
        return PredictionSource(
            STANDARD / "r_native_results" / "predictions" / method / f"{dataset}.csv"
        )
    return PredictionSource(STANDARD / "predictions" / method / f"{dataset}.csv")


def _mouse_source(method: str) -> PredictionSource:
    dataset = "Mouse_Brain_Anterior"
    if method == "HGB-ST":
        return PredictionSource(
            MOUSE_SELECTED / "best_hierarchical_k52" / "spot_clusters.csv",
            column="hgb_st_cluster",
            display_name="HGB-ST",
            note="K52 same-slice label-guided development result",
        )
    if method in {"SpaGCN", "GraphST"}:
        return PredictionSource(
            MOUSE_SPARSE / "predictions" / method / f"{dataset}.csv"
        )
    if method in {"BANKSY", "STAGATE"}:
        return PredictionSource(
            MOUSE / "native_mclust_results" / "predictions" / method / f"{dataset}.csv"
        )
    if method in {"BayesSpace", "BASS", "DR-SC"}:
        return PredictionSource(
            MOUSE / "r_native_results" / "predictions" / method / f"{dataset}.csv"
        )
    return PredictionSource(MOUSE / "predictions" / method / f"{dataset}.csv")


def align_for_display(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Hungarian-match predicted IDs to truth IDs for color consistency only."""
    truth = np.asarray(truth)
    prediction = np.asarray(prediction)
    truth_values = np.unique(truth)
    predicted_values = np.unique(prediction)
    contingency = np.zeros((len(predicted_values), len(truth_values)), dtype=np.int64)
    for row, predicted in enumerate(predicted_values):
        mask = prediction == predicted
        for column, target in enumerate(truth_values):
            contingency[row, column] = int(np.sum(mask & (truth == target)))
    rows, columns = linear_sum_assignment(-contingency)
    mapping = {
        predicted_values[row]: truth_values[column]
        for row, column in zip(rows, columns)
    }
    next_value = int(truth_values.max()) + 1
    for value in predicted_values:
        if value not in mapping:
            mapping[value] = next_value
            next_value += 1
    return np.asarray([mapping[value] for value in prediction], dtype=np.int64)


def _read_prediction(source: PredictionSource, obs_names: np.ndarray) -> np.ndarray:
    table = pd.read_csv(source.path)
    if "spot" not in table or source.column not in table:
        raise ValueError(
            f"{source.path}: required columns spot and {source.column!r} were not found"
        )
    if table["spot"].duplicated().any():
        raise ValueError(f"{source.path}: duplicated spot identifiers")
    indexed = table.assign(spot=table["spot"].astype(str)).set_index("spot")
    missing = pd.Index(obs_names.astype(str)).difference(indexed.index)
    if len(missing):
        raise ValueError(f"{source.path}: {len(missing)} benchmark spots are missing")
    return indexed.loc[obs_names.astype(str), source.column].to_numpy()


def _categorical_palette(n_categories: int) -> tuple[ListedColormap, BoundaryNorm]:
    """Return a white-background contrast palette for spatial-domain IDs."""
    # Glasbey dark restricts maximum lightness while preserving categorical
    # separation, preventing pale classes from fading into the white canvas.
    colors = list(cc.glasbey_dark[:n_categories])
    cmap = ListedColormap(colors, name=f"hgb_st_domains_dark_{n_categories}")
    norm = BoundaryNorm(np.arange(-0.5, n_categories + 0.5), cmap.N)
    return cmap, norm


def _class_names(data) -> list[str]:
    names = list(data.label_names)
    if len(names) != data.n_clusters:
        return [f"Class {value}" for value in np.unique(data.truth)]
    return names


def _add_class_legend(
    figure: plt.Figure,
    legend_axis: plt.Axes,
    class_names: list[str],
    cmap: ListedColormap,
) -> list[dict[str, object]]:
    """Render the requested color-to-class column without shrinking the panels."""
    legend_axis.axis("off")
    legend_axis.set_title("Color / annotated class", loc="left", fontsize=9.4, pad=5)
    handles = [
        Patch(facecolor=cmap.colors[index], edgecolor="none", label=name)
        for index, name in enumerate(class_names)
    ]
    ncols = 2 if len(class_names) > 24 else 1
    legend = legend_axis.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        frameon=False,
        borderaxespad=0.0,
        handlelength=0.85,
        handleheight=0.7,
        handletextpad=0.38,
        columnspacing=0.8,
        labelspacing=0.24 if len(class_names) > 24 else 0.42,
        ncol=ncols,
        fontsize=5.4 if len(class_names) > 24 else 7.0,
    )
    for text in legend.get_texts():
        text.set_ha("left")
    return [
        {"class_id": index, "annotated_class": name, "color_hex": cmap.colors[index]}
        for index, name in enumerate(class_names)
    ]


def _plot_dataset(
    dataset: str, mouse_k52: bool
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    _style()
    manifest = MOUSE_MANIFEST if mouse_k52 else DEFAULT_MANIFEST
    data = load_external(dataset, manifest)
    cmap, normalize = _categorical_palette(data.n_clusters)
    class_names = _class_names(data)
    panels: list[tuple[str, np.ndarray | None, str]] = [
        (f"Ground truth\nK={data.n_clusters}", data.truth, "completed")
    ]
    records: list[dict[str, object]] = []

    for method in METHODS:
        source = _mouse_source(method) if mouse_k52 else _standard_source(method, dataset)
        if not source.path.exists():
            records.append(
                {
                    "dataset": dataset,
                    "ground_truth_k": data.n_clusters,
                    "method": method,
                    "display_name": method,
                    "status": "not_applicable",
                    "prediction_file": "",
                    "ARI": np.nan,
                    "NMI": np.nan,
                    "predicted_k": np.nan,
                    "note": "platform not supported in the benchmark",
                    "shown_in_figure": False,
                }
            )
            continue
        prediction = _read_prediction(source, data.obs_names)
        ari = float(adjusted_rand_score(data.truth, prediction))
        nmi = float(normalized_mutual_info_score(data.truth, prediction))
        predicted_k = int(np.unique(prediction).size)
        aligned = align_for_display(data.truth, prediction)
        display_name = source.display_name or method
        panels.append((f"{display_name}\nARI={ari:.3f}", aligned, "completed"))
        records.append(
            {
                "dataset": dataset,
                "ground_truth_k": data.n_clusters,
                "method": method,
                "display_name": display_name,
                "status": "completed",
                "prediction_file": source.path.relative_to(ROOT).as_posix(),
                "ARI": ari,
                "NMI": nmi,
                "predicted_k": predicted_k,
                "note": source.note,
                "shown_in_figure": True,
            }
        )

    expected_panels = 11 if dataset in {"MOSTA_E9.5_E1S1", "STARmap_visual_cortex"} else 12
    if len(panels) != expected_panels:
        raise RuntimeError(
            f"{dataset}: expected {expected_panels} displayed panels, got {len(panels)}"
        )

    if len(panels) == 11:
        # For non-Visium data, omit unavailable BayesSpace and use its twelfth
        # 2x6 slot for the color-to-class legend. This preserves a strict 2x6
        # composition without an empty or artificial method panel.
        compact_starmap = dataset == "STARmap_visual_cortex"
        if compact_starmap:
            # STARmap is much wider than it is tall. A shorter, explicitly
            # spaced canvas keeps the two method rows together instead of
            # inheriting the excess vertical whitespace needed by MOSTA.
            figure = plt.figure(figsize=(16.9, 4.35))
            panel_grid = figure.add_gridspec(
                2,
                6,
                left=0.025,
                right=0.985,
                top=0.88,
                bottom=0.055,
                wspace=0.10,
                hspace=0.03,
            )
        else:
            figure = plt.figure(figsize=(16.9, 6.55), constrained_layout=True)
            panel_grid = figure.add_gridspec(2, 6)
        axes = [
            figure.add_subplot(panel_grid[index // 6, index % 6])
            for index in range(len(panels))
        ]
        legend_axis = figure.add_subplot(panel_grid[1, 5])
        if compact_starmap:
            # Keep the bottom method row visually high while lowering the
            # legend slightly so its heading aligns with the class entries.
            for axis in axes[6:]:
                axis.set_anchor("N")
            legend_box = legend_axis.get_position()
            legend_axis.set_position(
                [
                    legend_box.x0,
                    legend_box.y0 - 0.035,
                    legend_box.width,
                    legend_box.height,
                ]
            )
    else:
        # Visium and Mouse Brain have all 12 result panels, so retain the
        # independent class-legend column to the right of the 2x6 panel grid.
        figure = plt.figure(figsize=(19.4, 6.55), constrained_layout=True)
        outer_grid = figure.add_gridspec(1, 2, width_ratios=[12, 1.42])
        panel_grid = outer_grid[0, 0].subgridspec(2, 12)
        legend_axis = figure.add_subplot(outer_grid[0, 1])
        axes = []
        for panel_index in range(len(panels)):
            row = panel_index // 6
            start = 2 * (panel_index % 6)
            axes.append(figure.add_subplot(panel_grid[row, start : start + 2]))

    point_size = max(2.0, min(7.0, 10500.0 / len(data.truth)))
    for axis, (title, labels, _status) in zip(axes, panels):
        axis.scatter(
            data.spatial[:, 0],
            data.spatial[:, 1],
            c=labels,
            cmap=cmap,
            norm=normalize,
            s=point_size,
            linewidths=0,
            rasterized=True,
        )
        axis.invert_yaxis()
        axis.set_title(title, fontsize=9.2, pad=2.5)
        axis.set_aspect("equal")
        axis.axis("off")

    class_legend = _add_class_legend(figure, legend_axis, class_names, cmap)
    for row in class_legend:
        row["dataset"] = dataset
        row["ground_truth_k"] = data.n_clusters

    figure.suptitle(DATASET_TITLES[dataset], fontsize=14)
    stem = OUTPUT / f"{dataset}_spatial_comparison_2x6_completed"
    # Dataset identifiers can contain dots (e.g. MOSTA E9.5); appending avoids
    # Path.with_suffix truncating the intended stem at that dot.
    figure.savefig(Path(f"{stem}.png"), dpi=350, bbox_inches="tight")
    figure.savefig(Path(f"{stem}.pdf"), bbox_inches="tight")
    figure.savefig(Path(f"{stem}.svg"), bbox_inches="tight")
    plt.close(figure)
    return records, class_legend


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    class_legend_rows: list[dict[str, object]] = []
    for dataset in STANDARD_DATASETS:
        dataset_records, dataset_legend = _plot_dataset(dataset, mouse_k52=False)
        records.extend(dataset_records)
        class_legend_rows.extend(dataset_legend)
    dataset_records, dataset_legend = _plot_dataset(
        "Mouse_Brain_Anterior", mouse_k52=True
    )
    records.extend(dataset_records)
    class_legend_rows.extend(dataset_legend)
    manifest = pd.DataFrame(records)
    manifest.to_csv(OUTPUT / "external_panel_manifest_completed.csv", index=False)
    pd.DataFrame(class_legend_rows)[
        ["dataset", "ground_truth_k", "class_id", "annotated_class", "color_hex"]
    ].to_csv(OUTPUT / "spatial_class_color_legend.csv", index=False)
    (OUTPUT / "FIGURE_CAPTIONS.md").write_text(
        """# Spatial-domain comparison captions

## Main caption

Spatial-domain identification results on four representative spatial
transcriptomics datasets. Ground-truth annotations and predictions from HGB-ST
and comparison methods are displayed in the original spatial coordinates.
Predicted cluster identifiers were aligned to the ground-truth label space by
Hungarian matching for color display only; this operation does not affect ARI.
The right-hand column maps the shared Glasbey colors to the original annotated
classes. BayesSpace is omitted from the non-Visium MOSTA and STARmap panels
because it is not applicable to those datasets. Their remaining 11 spatial
panels occupy the first 11 positions of a 2-by-6 grid, and the color-to-class
legend occupies the final bottom-right position instead of an empty placeholder.

## Dataset panels

- Human Breast Cancer: 20 annotated regions.
- MOSTA E9.5 E1S1: 12 annotated embryonic tissue classes.
- STARmap Visual Cortex: 7 annotated cortical/brain regions.
- Mouse Brain Anterior: 52 annotated anatomical classes.

The HGB-ST development-protocol qualification should remain in the manuscript
methods/table notes even though presentation-only qualifiers are omitted from
the panel title.
""",
        encoding="utf-8",
    )
    completed = manifest.loc[manifest.status == "completed"]
    if not (
        completed.loc[completed.method.isin(["SpaGCN", "GraphST"])]
        .groupby("method")["dataset"]
        .nunique()
        .eq(4)
        .all()
    ):
        raise AssertionError("SpaGCN and GraphST were not completed on all four datasets")
    mouse_hgb = completed.loc[
        (completed.dataset == "Mouse_Brain_Anterior") & (completed.method == "HGB-ST")
    ].iloc[0]
    if "best_hierarchical_k52" not in str(mouse_hgb.prediction_file):
        raise AssertionError("Mouse Brain panel did not use the selected K52 HGB-ST result")
    print(
        manifest[["dataset", "method", "status", "predicted_k", "ARI", "NMI"]]
        .to_string(index=False)
    )
    print(f"\nSaved four completed compact spatial figures to {OUTPUT}")


if __name__ == "__main__":
    main()

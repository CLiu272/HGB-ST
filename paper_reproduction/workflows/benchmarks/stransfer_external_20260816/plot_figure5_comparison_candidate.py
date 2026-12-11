"""Create a review-only Figure 5 candidate with representative baselines.

The spatial panels use the median-ARI HGB-ST section within each cohort under
the fixed seed-0 protocol. The full multi-section evidence is retained in the
two five-seed stability panels. This script does not modify the manuscript.
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


ROOT = Path(__file__).resolve().parents[2]
RESULT_ROOT = ROOT / "results" / "stransfer_external_20260816"
BASELINE_ROOT = RESULT_ROOT / "baselines_seed0"
OUTPUT = RESULT_ROOT / "figure5_comparison_candidate"

COLORS = [
    "#4E79A7",
    "#E69F63",
    "#59A14F",
    "#D56B6B",
    "#8E6C9E",
    "#76B7B2",
    "#EDC948",
    "#9C755F",
]

COHORTS = [
    {
        "cohort": "mPFC",
        "dataset": "BZ5",
        "data": ROOT / "data/stransfer_external/mPFC/20180417_BZ5_control.h5ad",
        "label_key": "region",
        "panel": "(a) mPFC STARmap: BZ5 (166 genes; median-ARI section)",
        "methods": ["Reference", "HGB-ST", "MENDER", "BASS"],
        "point_size": 8.0,
        "map_anchor": "S",
        "panel_title_y": 1.46,
    },
    {
        "cohort": "HPR",
        "dataset": "MERFISH_0.04",
        "data": ROOT / "data/stransfer_external/HPR/MERFISH_0.04.h5ad",
        "label_key": "domain",
        "panel": "(b) HPR MERFISH: Bregma 0.04 (155 genes; median-ARI section)",
        "methods": ["Reference", "HGB-ST", "MENDER", "GraphST"],
        "point_size": 3.0,
        "map_anchor": "C",
        "panel_title_y": 1.23,
    },
]


def encode_truth(values: np.ndarray, cohort: str) -> tuple[np.ndarray, list[str]]:
    text = np.asarray(values).astype(str)
    categories = sorted(np.unique(text).tolist())
    encoded = np.asarray([categories.index(value) for value in text], dtype=int)
    if cohort == "mPFC" and categories == ["1", "2", "3", "4"]:
        categories = ["L1", "L2/3", "L5", "L6"]
    return encoded, categories


def align_prediction(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    true_values = np.unique(truth)
    pred_values = np.unique(prediction)
    matrix = np.zeros((len(true_values), len(pred_values)), dtype=int)
    for row, true_value in enumerate(true_values):
        for column, pred_value in enumerate(pred_values):
            matrix[row, column] = int(
                np.sum((truth == true_value) & (prediction == pred_value))
            )
    rows, columns = linear_sum_assignment(-matrix)
    mapping = {
        pred_values[column]: true_values[row]
        for row, column in zip(rows, columns)
    }
    return np.asarray(
        [mapping.get(value, int(value) % len(true_values)) for value in prediction],
        dtype=int,
    )


def load_baseline_table() -> pd.DataFrame:
    table = pd.read_csv(BASELINE_ROOT / "combined_section_runs.csv")
    table["ARI"] = pd.to_numeric(table["ARI"])
    table["NMI"] = pd.to_numeric(table["NMI"])
    return table


def prediction_path(method: str, dataset: str, table: pd.DataFrame) -> Path:
    if method == "HGB-ST":
        return RESULT_ROOT / "hgb_initial" / dataset / "spot_clusters.csv"
    row = table[(table["method"] == method) & (table["dataset"] == dataset)]
    if len(row) != 1:
        raise RuntimeError(f"Expected one result for {method}/{dataset}, found {len(row)}")
    relative_json = str(row.iloc[0]["source_file"]).replace("\\", "/")
    return (ROOT / relative_json).with_suffix(".csv")


def load_prediction(
    method: str,
    dataset: str,
    spot_names: np.ndarray,
    table: pd.DataFrame,
) -> np.ndarray:
    frame = pd.read_csv(prediction_path(method, dataset, table)).set_index("spot")
    column = "hgb_st_cluster" if method == "HGB-ST" else "prediction"
    values = frame.reindex(spot_names.astype(str))[column]
    if values.isna().any():
        missing = int(values.isna().sum())
        raise RuntimeError(f"Missing {missing} predictions for {method}/{dataset}")
    return values.to_numpy(dtype=int)


def method_metrics(method: str, dataset: str, table: pd.DataFrame) -> tuple[float, float]:
    row = table[(table["method"] == method) & (table["dataset"] == dataset)]
    if len(row) != 1:
        raise RuntimeError(f"Expected one metric row for {method}/{dataset}")
    return float(row.iloc[0]["ARI"]), float(row.iloc[0]["NMI"])


def draw_map_row(
    figure: plt.Figure,
    grid,
    spec: dict[str, object],
    table: pd.DataFrame,
) -> None:
    adata = ad.read_h5ad(Path(spec["data"]))
    spatial = np.asarray(adata.obsm["spatial"])
    truth, categories = encode_truth(
        adata.obs[str(spec["label_key"])].astype(str).to_numpy(), str(spec["cohort"])
    )
    methods = list(spec["methods"])
    for index, method in enumerate(methods):
        axis = figure.add_subplot(grid[0, index])
        if method == "Reference":
            displayed = truth
            title = "Reference"
        else:
            prediction = load_prediction(
                method, str(spec["dataset"]), adata.obs_names.to_numpy(), table
            )
            displayed = align_prediction(truth, prediction)
            ari, nmi = method_metrics(method, str(spec["dataset"]), table)
            title = f"{method}\nARI={ari:.3f}  NMI={nmi:.3f}"
        axis.scatter(
            spatial[:, 0],
            spatial[:, 1],
            c=[COLORS[int(value) % len(COLORS)] for value in displayed],
            s=float(spec["point_size"]),
            linewidths=0,
            alpha=0.95,
            rasterized=True,
        )
        axis.set_title(title, fontsize=10.2, pad=5)
        axis.set_aspect("equal")
        axis.set_anchor(str(spec["map_anchor"]))
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
        if index == 0:
            axis.text(
                -0.08,
                float(spec["panel_title_y"]),
                str(spec["panel"]),
                transform=axis.transAxes,
                fontsize=11.5,
                fontweight="bold",
                ha="left",
                va="bottom",
                clip_on=False,
            )

    legend_axis = figure.add_subplot(grid[0, 4])
    legend_axis.axis("off")
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=COLORS[index],
            label=label,
            markersize=5.5,
        )
        for index, label in enumerate(categories)
    ]
    legend_axis.legend(
        handles=handles,
        loc="center left",
        frameon=False,
        fontsize=8.8,
        handletextpad=0.5,
        borderaxespad=0,
    )


def draw_stability_panel(
    axis: plt.Axes,
    frame: pd.DataFrame,
    cohort: str,
    title: str,
    color: str,
) -> None:
    cohort_frame = frame[frame["cohort"] == cohort]
    datasets = cohort_frame["dataset"].drop_duplicates().tolist()
    values = [
        cohort_frame.loc[cohort_frame["dataset"] == dataset, "ARI"].to_numpy()
        for dataset in datasets
    ]
    box = axis.boxplot(
        values,
        patch_artist=True,
        widths=0.55,
        showfliers=False,
        medianprops={"color": "#333333", "linewidth": 1.25},
        whiskerprops={"color": "#555555", "linewidth": 0.9},
        capprops={"color": "#555555", "linewidth": 0.9},
    )
    for patch in box["boxes"]:
        patch.set_facecolor(color)
        patch.set_edgecolor("#555555")
        patch.set_alpha(0.72)
    for position, seed_values in enumerate(values, start=1):
        jitter = np.linspace(-0.11, 0.11, len(seed_values))
        axis.scatter(
            position + jitter,
            seed_values,
            s=18,
            color="#3F3F3F",
            alpha=0.78,
            linewidths=0,
            zorder=3,
        )
    axis.axhline(
        cohort_frame["ARI"].mean(), color=color, linestyle="--", linewidth=1.2
    )
    labels = [dataset.replace("MERFISH_", "") for dataset in datasets]
    axis.set_xticks(range(1, len(datasets) + 1), labels, rotation=22, ha="right")
    axis.set_title(title, loc="left", fontsize=11.2, fontweight="bold")
    axis.set_xlabel("Section")
    axis.set_ylim(0.35, 0.92)
    axis.grid(axis="y", color="#E5E5E5", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    table = load_baseline_table()
    seed_frame = pd.read_csv(RESULT_ROOT / "seed_stability/per_slice_seed_metrics.csv")

    figure = plt.figure(figsize=(13.4, 10.0))
    outer = figure.add_gridspec(
        3,
        1,
        height_ratios=[2.35, 3.15, 2.55],
        left=0.035,
        right=0.985,
        top=0.965,
        bottom=0.07,
        hspace=0.42,
    )
    mpfc_grid = outer[0].subgridspec(
        1, 5, width_ratios=[1, 1, 1, 1, 0.42], wspace=0.08
    )
    hpr_grid = outer[1].subgridspec(
        1, 5, width_ratios=[1, 1, 1, 1, 0.42], wspace=0.08
    )
    draw_map_row(figure, mpfc_grid, COHORTS[0], table)
    draw_map_row(figure, hpr_grid, COHORTS[1], table)

    stability_grid = outer[2].subgridspec(1, 2, wspace=0.23)
    mpfc_axis = figure.add_subplot(stability_grid[0, 0])
    hpr_axis = figure.add_subplot(stability_grid[0, 1], sharey=mpfc_axis)
    draw_stability_panel(
        mpfc_axis,
        seed_frame,
        "mPFC",
        "(c) mPFC STARmap: five-seed stability",
        "#D98C73",
    )
    draw_stability_panel(
        hpr_axis,
        seed_frame,
        "HPR",
        "(d) HPR MERFISH: five-seed stability",
        "#76A9A9",
    )
    mpfc_axis.set_ylabel("ARI")
    hpr_axis.set_ylabel("")
    hpr_axis.tick_params(labelleft=False)

    for suffix in ("pdf", "png"):
        figure.savefig(
            OUTPUT / f"figure5_with_representative_baselines.{suffix}",
            dpi=400,
            bbox_inches="tight",
        )
    plt.close(figure)

    selection = pd.DataFrame(
        [
            {
                "cohort": spec["cohort"],
                "dataset": spec["dataset"],
                "selection_rule": "median HGB-ST ARI among cohort sections at seed 0",
                "displayed_methods": ";".join(spec["methods"]),
            }
            for spec in COHORTS
        ]
    )
    selection.to_csv(OUTPUT / "selection_manifest.csv", index=False)


if __name__ == "__main__":
    main()

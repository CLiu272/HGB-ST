"""Publication-ready 2x6 DLPFC spatial comparisons with class legends."""

from __future__ import annotations

import argparse
from pathlib import Path

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from .common import DLPFC_SLICES, load_dlpfc


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARK = ROOT / "results" / "dlpfc_official_benchmark_20260810"
DEFAULT_OUTPUT = (
    ROOT / "results" / "HGB_ST_publication_visualizations_20260814" / "DLPFC"
)
HGB_ROOT = ROOT / "results" / "dlpfc_gwep_all_visualized"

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

# The source DLPFC files encode WM as 0 and cortical layers as 1--6.
DLPFC_CLASS_NAMES = {
    0: "White matter (WM)",
    1: "Layer 1",
    2: "Layer 2",
    3: "Layer 3",
    4: "Layer 4",
    5: "Layer 5",
    6: "Layer 6",
}


def align_for_display(truth: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Hungarian-match predicted IDs to truth IDs for display only."""
    truth_values = np.unique(truth)
    prediction_values = np.unique(prediction)
    contingency = np.zeros((len(prediction_values), len(truth_values)), dtype=np.int64)
    for row, predicted in enumerate(prediction_values):
        mask = prediction == predicted
        for column, target in enumerate(truth_values):
            contingency[row, column] = int(np.sum(mask & (truth == target)))
    rows, columns = linear_sum_assignment(-contingency)
    mapping = {
        prediction_values[row]: truth_values[column]
        for row, column in zip(rows, columns)
    }
    next_value = int(truth_values.max()) + 1
    for value in prediction_values:
        if value not in mapping:
            mapping[value] = next_value
            next_value += 1
    return np.asarray([mapping[value] for value in prediction], dtype=np.int64)


def prediction_path(root: Path, method: str, slice_id: str) -> Path:
    if method == "HGB-ST":
        return HGB_ROOT / slice_id / "spot_clusters.csv"
    if method in {"BANKSY", "STAGATE", "GraphST"}:
        return root / "native_mclust_results" / "predictions" / method / f"{slice_id}.csv"
    if method in {"BayesSpace", "BASS", "DR-SC"}:
        return root / "r_native_results" / "predictions" / method / f"{slice_id}.csv"
    return root / "predictions" / method / f"{slice_id}.csv"


def read_prediction(
    path: Path,
    method: str,
    obs_names: np.ndarray,
) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing {method} prediction: {path}")
    column = "hgb_st_cluster" if method == "HGB-ST" else "prediction"
    table = pd.read_csv(path)
    if "spot" not in table or column not in table:
        raise ValueError(f"{path} must contain spot and {column!r}")
    indexed = table.assign(spot=table.spot.astype(str)).set_index("spot")
    missing = pd.Index(obs_names.astype(str)).difference(indexed.index)
    if len(missing):
        raise ValueError(f"{path}: {len(missing)} DLPFC spots are missing")
    return indexed.loc[obs_names.astype(str), column].to_numpy()


def categorical_palette(max_display_id: int) -> tuple[ListedColormap, BoundaryNorm]:
    colors = list(cc.glasbey_dark[: max_display_id + 1])
    cmap = ListedColormap(colors, name=f"dlpfc_classes_dark_{max_display_id + 1}")
    norm = BoundaryNorm(np.arange(-0.5, max_display_id + 1.5), cmap.N)
    return cmap, norm


def add_class_legend(
    axis: plt.Axes,
    truth_values: np.ndarray,
    max_display_id: int,
    cmap: ListedColormap,
) -> list[dict[str, object]]:
    axis.axis("off")
    axis.set_title("Color / annotated class", loc="left", fontsize=9.4, pad=5)
    # Present layers anatomically, followed by white matter.
    annotated_order = [value for value in (1, 2, 3, 4, 5, 6, 0) if value in truth_values]
    entries: list[tuple[int, str, str]] = [
        (value, DLPFC_CLASS_NAMES[value], "annotated class")
        for value in annotated_order
    ]
    for value in range(7, max_display_id + 1):
        entries.append(
            (value, f"Unmatched predicted cluster {value - 6}", "display-only unmatched")
        )
    handles = [
        Patch(facecolor=cmap.colors[value], edgecolor="none", label=label)
        for value, label, _ in entries
    ]
    axis.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.0),
        frameon=False,
        borderaxespad=0.0,
        handlelength=0.9,
        handleheight=0.8,
        handletextpad=0.42,
        labelspacing=0.46,
        fontsize=7.3,
    )
    return [
        {
            "class_id": value,
            "display_label": label,
            "entry_type": entry_type,
            "color_hex": cmap.colors[value],
        }
        for value, label, entry_type in entries
    ]


def plot_slice(
    slice_id: str,
    benchmark_dir: Path,
    output_dir: Path,
    metrics: pd.DataFrame,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    data = load_dlpfc(slice_id)
    metric_map = (
        metrics.loc[metrics.dataset.eq(slice_id) & metrics.method.isin(METHODS)]
        .set_index("method")["ARI"]
        .to_dict()
    )
    predictions: dict[str, np.ndarray] = {}
    sources: dict[str, Path] = {}
    aligned: dict[str, np.ndarray] = {}
    records: list[dict[str, object]] = []
    for method in METHODS:
        source = prediction_path(benchmark_dir, method, slice_id)
        prediction = read_prediction(source, method, data.obs_names)
        predictions[method] = prediction
        sources[method] = source
        aligned[method] = align_for_display(data.truth, prediction)
        measured_ari = float(adjusted_rand_score(data.truth, prediction))
        reported_ari = float(metric_map[method])
        if not np.isclose(measured_ari, reported_ari, atol=5e-10):
            raise AssertionError(
                f"{slice_id}/{method}: plotted ARI {measured_ari} != table {reported_ari}"
            )
        records.append(
            {
                "slice": slice_id,
                "method": method,
                "ground_truth_k": data.n_clusters,
                "predicted_k": int(np.unique(prediction).size),
                "ARI": measured_ari,
                "prediction_file": source.relative_to(ROOT).as_posix(),
            }
        )

    max_display_id = max(
        int(data.truth.max()),
        max(int(values.max()) for values in aligned.values()),
    )
    cmap, norm = categorical_palette(max_display_id)
    panels: list[tuple[str, np.ndarray]] = [("Ground truth", data.truth)]
    panels.extend((method, aligned[method]) for method in METHODS)

    figure = plt.figure(figsize=(19.4, 6.55), constrained_layout=True)
    grid = figure.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 1, 1, 1.36])
    axes = np.asarray(
        [[figure.add_subplot(grid[row, column]) for column in range(6)] for row in range(2)]
    )
    legend_axis = figure.add_subplot(grid[:, 6])
    point_size = max(2.0, min(6.0, 10500.0 / len(data.truth)))
    for axis, (method, shown) in zip(axes.flat, panels):
        axis.scatter(
            data.spatial[:, 0],
            -data.spatial[:, 1],
            c=shown,
            cmap=cmap,
            norm=norm,
            s=point_size,
            linewidths=0,
            rasterized=True,
        )
        title = method
        if method == "Ground truth":
            title += f"\nK={data.n_clusters}"
        else:
            title += f"\nARI={metric_map[method]:.3f}"
        axis.set_title(title, fontsize=9.2, pad=2.5)
        axis.set_aspect("equal")
        axis.axis("off")

    legend_rows = add_class_legend(
        legend_axis, np.unique(data.truth), max_display_id, cmap
    )
    for row in legend_rows:
        row["slice"] = slice_id
        row["ground_truth_k"] = data.n_clusters

    figure.suptitle(slice_id, fontsize=14)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"{slice_id}_spatial_comparison_2x6_completed"
    figure.savefig(Path(f"{stem}.png"), dpi=350, bbox_inches="tight")
    figure.savefig(Path(f"{stem}.pdf"), bbox_inches="tight")
    figure.savefig(Path(f"{stem}.svg"), bbox_inches="tight")
    plt.close(figure)
    return records, legend_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--slice",
        action="append",
        choices=DLPFC_SLICES,
        help="Slice to plot; repeat for multiple slices. Default: all 12 slices.",
    )
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    metrics = pd.read_csv(args.benchmark_dir / "combined_runs.csv")
    metrics["dataset"] = metrics.dataset.astype(str)
    slices = tuple(args.slice) if args.slice else DLPFC_SLICES
    manifest_rows: list[dict[str, object]] = []
    legend_rows: list[dict[str, object]] = []
    for slice_id in slices:
        slice_records, slice_legend = plot_slice(
            slice_id, args.benchmark_dir, args.output_dir, metrics
        )
        manifest_rows.extend(slice_records)
        legend_rows.extend(slice_legend)

    pd.DataFrame(manifest_rows).to_csv(
        args.output_dir / "dlpfc_spatial_panel_manifest.csv", index=False
    )
    pd.DataFrame(legend_rows)[
        ["slice", "ground_truth_k", "class_id", "display_label", "entry_type", "color_hex"]
    ].to_csv(args.output_dir / "dlpfc_class_color_legend.csv", index=False)
    caption = """# DLPFC spatial-domain comparison caption

Spatial-domain identification results across 12 human dorsolateral prefrontal
cortex sections. Ground-truth annotations and predictions from HGB-ST and ten
comparison methods are displayed in the original spatial coordinates. Predicted
cluster identifiers were aligned to the ground-truth label space by Hungarian
matching for color display only; this operation does not affect ARI. The
right-hand column maps the shared Glasbey colors to the cortical layers and
white matter present in each section. Display-only unmatched entries identify
predicted clusters that could not be assigned one-to-one to an annotated class.
"""
    (args.output_dir / "FIGURE_CAPTIONS.md").write_text(caption, encoding="utf-8")
    print(
        f"Saved {len(slices)} DLPFC 2x6 comparison figures to {args.output_dir}"
    )


if __name__ == "__main__":
    main()

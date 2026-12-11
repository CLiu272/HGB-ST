"""Plot the current HGB-ST DLPFC results against the frozen baselines."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASELINE_RUNS = (
    ROOT / "results" / "dlpfc_official_benchmark_20260810" / "combined_runs.csv"
)
CURRENT_RUNS = (
    ROOT / "results" / "dlpfc_shared_parameter_tuning_20260823"
    / "final_shared_config" / "per_slice.csv"
)
RESULT_ROOT = (
    ROOT / "results" / "dlpfc_shared_parameter_tuning_20260823"
    / "final_shared_config"
)
FIGURE_ROOT = (
    ROOT / "HGB-ST Bioinformatics" / "paper" / "latex" / "figures" / "dlpfc"
)

METHOD_ORDER = [
    "HGB-ST",
    "GraphST",
    "BANKSY",
    "SpaGCN",
    "BASS",
    "STAGATE",
    "BayesSpace",
    "MENDER",
    "DR-SC",
    "UTAG",
    "Leiden",
]
BASELINES = [method for method in METHOD_ORDER if method != "HGB-ST"]
METHOD_COLORS = {
    "HGB-ST": "#E85D64",
    "GraphST": "#E9A13B",
    "BANKSY": "#F0C05A",
    "SpaGCN": "#9A8AD8",
    "BASS": "#B48AD5",
    "STAGATE": "#7F9BD4",
    "BayesSpace": "#5FA8A3",
    "MENDER": "#4C9C93",
    "DR-SC": "#63B6C0",
    "UTAG": "#8AB6A2",
    "Leiden": "#A9A9A9",
}


def load_values() -> pd.DataFrame:
    baselines = pd.read_csv(BASELINE_RUNS)
    baselines = baselines.loc[baselines["method"].isin(BASELINES)].copy()
    baselines = baselines[["method", "dataset", "ARI", "NMI"]]

    current = pd.read_csv(CURRENT_RUNS)
    current = current.loc[current["cohort"].eq("DLPFC")].copy()
    current = current[["method", "dataset", "ARI", "NMI"]]

    values = pd.concat([baselines, current], ignore_index=True)
    expected = set(BASELINES + ["HGB-ST"])
    if set(values["method"]) != expected:
        raise ValueError("The DLPFC comparison does not contain the expected methods")
    counts = values.groupby("method")["dataset"].nunique()
    if not counts.eq(12).all():
        raise ValueError(f"Every method must contain 12 DLPFC sections: {counts.to_dict()}")
    return values


def draw_metric(
    axis: plt.Axes,
    values: pd.DataFrame,
    metric: str,
    seed: int,
) -> None:
    arrays = [
        values.loc[values["method"].eq(method), metric].to_numpy(float)
        for method in METHOD_ORDER
    ]
    positions = np.arange(len(METHOD_ORDER))
    boxes = axis.boxplot(
        arrays,
        positions=positions,
        vert=True,
        widths=0.62,
        patch_artist=True,
        showfliers=True,
        whis=1.5,
        medianprops={"color": "#333333", "linewidth": 1.0},
        whiskerprops={"color": "#555555", "linewidth": 0.8},
        capprops={"color": "#555555", "linewidth": 0.8},
        flierprops={
            "marker": "o",
            "markerfacecolor": "none",
            "markeredgecolor": "#686868",
            "markeredgewidth": 0.6,
            "markersize": 2.7,
        },
    )
    for box, method in zip(boxes["boxes"], METHOD_ORDER):
        color = METHOD_COLORS[method]
        box.set_facecolor(color)
        box.set_edgecolor("#3F3F3F")
        box.set_alpha(0.92)
        box.set_linewidth(1.15 if method == "HGB-ST" else 0.8)

    generator = np.random.default_rng(seed)
    for position, method, method_values in zip(positions, METHOD_ORDER, arrays):
        jitter = generator.uniform(-0.15, 0.15, size=len(method_values))
        axis.scatter(
            position + jitter,
            method_values,
            s=6.5,
            color="#505050",
            edgecolor="none",
            alpha=0.58,
            zorder=3,
        )

    axis.set_xticks(positions)
    axis.set_xticklabels(METHOD_ORDER, rotation=52, ha="right", rotation_mode="anchor")
    metric_values = values[metric].to_numpy(dtype=float)
    lower = np.floor((metric_values.min() - 0.025) * 10.0) / 10.0
    upper = np.ceil((metric_values.max() + 0.025) * 10.0) / 10.0
    axis.set_ylim(max(0.0, lower), min(1.0, upper))
    axis.set_yticks(np.arange(max(0.0, lower), min(1.0, upper) + 0.001, 0.1))
    axis.set_title(metric, fontsize=13, pad=4)
    axis.yaxis.grid(True, color="#C8C8C8", linewidth=0.55, linestyle="--")
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#222222")
        spine.set_linewidth(0.9)
    axis.tick_params(axis="x", length=2.5, width=0.7, pad=2)
    axis.tick_params(axis="y", length=2.5, width=0.7)
    for label, method in zip(axis.get_xticklabels(), METHOD_ORDER):
        if method == "HGB-ST":
            label.set_color("#B32635")
            label.set_fontweight("bold")


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.titlesize": 13,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    values = load_values()
    figure, axes = plt.subplots(1, 2, figsize=(7.15, 4.25), sharey=False)
    draw_metric(axes[0], values, "NMI", 20260823)
    draw_metric(axes[1], values, "ARI", 20260824)
    figure.subplots_adjust(left=0.075, right=0.99, top=0.91, bottom=0.34, wspace=0.28)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png", "svg"):
        options = {"dpi": 350} if extension == "png" else {}
        figure.savefig(
            FIGURE_ROOT / f"dlpfc_12_slice_ari_nmi_boxplots.{extension}",
            bbox_inches="tight",
            **options,
        )
    plt.close(figure)
    values.to_csv(RESULT_ROOT / "dlpfc_boxplot_source_values.csv", index=False)


if __name__ == "__main__":
    main()

"""Plot current mPFC and HPR section-wise performance against baselines."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from publication_figure_style import apply_publication_font

ROOT = Path(__file__).resolve().parents[1]
BASELINE_RUNS = (
    ROOT
    / "results"
    / "stransfer_external_20260816"
    / "baselines_seed0"
    / "combined_section_runs.csv"
)
CURRENT_RUNS = (
    ROOT
    / "results"
    / "simple_hierarchical_fusion_full_benchmark_20260822"
    / "per_run.csv"
)
RESULT_ROOT = (
    ROOT / "results" / "simple_hierarchical_fusion_full_benchmark_20260822"
)
FIGURE_ROOT = (
    ROOT
    / "HGB-ST Bioinformatics"
    / "paper"
    / "latex"
    / "figures"
    / "external_validation"
)

METHOD_ORDER = [
    "HGB-ST",
    "MENDER",
    "BASS",
    "GraphST",
    "BANKSY",
    "UTAG",
    "DR-SC",
    "STAGATE",
    "Leiden",
    "SpaGCN",
]
METHOD_COLORS = {
    "HGB-ST": "#E85D64",
    "MENDER": "#4C9C93",
    "BASS": "#B48AD5",
    "GraphST": "#E9A13B",
    "BANKSY": "#F0C05A",
    "UTAG": "#8AB6A2",
    "DR-SC": "#63B6C0",
    "STAGATE": "#7F9BD4",
    "Leiden": "#A9A9A9",
    "SpaGCN": "#9A8AD8",
}
EXPECTED_SECTIONS = {"mPFC": 3, "HPR": 5}


def load_values() -> pd.DataFrame:
    baselines = pd.read_csv(BASELINE_RUNS)
    baselines = baselines.loc[
        baselines["cohort"].isin(EXPECTED_SECTIONS)
        & baselines["method"].isin(METHOD_ORDER)
        & baselines["method"].ne("HGB-ST"),
        ["cohort", "dataset", "method", "ARI", "NMI"],
    ].copy()

    current = pd.read_csv(CURRENT_RUNS)
    current = current.loc[
        current["cohort"].isin(EXPECTED_SECTIONS)
        & current["clustering_seed"].astype(int).eq(0),
        ["cohort", "dataset", "ARI", "NMI"],
    ].copy()
    current["method"] = "HGB-ST"

    values = pd.concat([baselines, current], ignore_index=True)
    values["method"] = pd.Categorical(
        values["method"], categories=METHOD_ORDER, ordered=True
    )
    values = values.sort_values(["cohort", "method", "dataset"]).reset_index(
        drop=True
    )

    for cohort, expected_count in EXPECTED_SECTIONS.items():
        cohort_values = values.loc[values["cohort"].eq(cohort)]
        if set(cohort_values["method"].astype(str)) != set(METHOD_ORDER):
            raise ValueError(f"{cohort}: comparison methods are incomplete")
        counts = cohort_values.groupby("method", observed=True)["dataset"].nunique()
        if not counts.eq(expected_count).all():
            raise ValueError(
                f"{cohort}: every method must contain {expected_count} sections: "
                f"{counts.to_dict()}"
            )
    if not np.isfinite(values[["ARI", "NMI"]].to_numpy(dtype=float)).all():
        raise ValueError("Low-plex comparison contains non-finite scores")
    return values


def draw_metric(
    axis: plt.Axes,
    values: pd.DataFrame,
    cohort: str,
    metric: str,
    seed: int,
    panel_label: str,
) -> None:
    cohort_values = values.loc[values["cohort"].eq(cohort)]
    arrays = [
        cohort_values.loc[cohort_values["method"].eq(method), metric].to_numpy(
            dtype=float
        )
        for method in METHOD_ORDER
    ]
    positions = np.arange(len(METHOD_ORDER), dtype=float)
    boxes = axis.boxplot(
        arrays,
        positions=positions,
        widths=0.60,
        patch_artist=True,
        showfliers=False,
        whis=1.5,
        medianprops={"color": "#2F2F2F", "linewidth": 1.05},
        whiskerprops={"color": "#555555", "linewidth": 0.8},
        capprops={"color": "#555555", "linewidth": 0.8},
    )
    for box, method in zip(boxes["boxes"], METHOD_ORDER):
        box.set_facecolor(METHOD_COLORS[method])
        box.set_edgecolor("#3F3F3F")
        box.set_alpha(0.92)
        box.set_linewidth(1.2 if method == "HGB-ST" else 0.8)

    generator = np.random.default_rng(seed)
    for position, method_values in zip(positions, arrays):
        jitter = generator.uniform(-0.14, 0.14, size=len(method_values))
        axis.scatter(
            position + jitter,
            method_values,
            s=20,
            facecolor="#444444",
            edgecolor="white",
            linewidth=0.35,
            alpha=0.76,
            zorder=3,
        )

    axis.set_xticks(positions)
    axis.set_xticklabels(
        METHOD_ORDER,
        rotation=60,
        ha="right",
        rotation_mode="anchor",
    )
    for label, method in zip(axis.get_xticklabels(), METHOD_ORDER):
        if method == "HGB-ST":
            label.set_color("#B32635")
            label.set_fontweight("bold")
    axis.set_xlim(-0.65, len(METHOD_ORDER) - 0.35)
    score_min = min(float(array.min()) for array in arrays)
    score_max = max(float(array.max()) for array in arrays)
    lower = max(0.0, np.floor((score_min - 0.04) * 10.0) / 10.0)
    upper = min(1.0, np.ceil((score_max + 0.04) * 10.0) / 10.0)
    if upper - lower < 0.4:
        lower = max(0.0, lower - 0.1)
        upper = min(1.0, upper + 0.1)
    axis.set_ylim(lower, upper)
    axis.set_yticks(np.arange(lower, upper + 0.001, 0.1))
    axis.set_title(f"{cohort} {metric}", fontsize=14.0, pad=9)
    axis.text(
        -0.14,
        1.06,
        panel_label,
        transform=axis.transAxes,
        fontsize=14.0,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    axis.yaxis.grid(True, color="#C8C8C8", linewidth=0.55, linestyle="--")
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#222222")
        spine.set_linewidth(0.85)
    axis.tick_params(axis="x", length=2.2, width=0.7, pad=2)
    axis.tick_params(axis="y", length=2.2, width=0.7)


def main() -> None:
    apply_publication_font()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "font.size": 10.0,
            "axes.titlesize": 14.0,
            "axes.labelsize": 12.0,
            "xtick.labelsize": 11.2,
            "ytick.labelsize": 11.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    values = load_values()
    # Retain the requested horizontal strip, but make each plotting area
    # square (physical box aspect, not equal scaling of the data coordinates).
    figure, axes = plt.subplots(1, 4, figsize=(14.8, 4.7), sharex=False, sharey=False)

    draw_metric(axes[0], values, "mPFC", "NMI", 20260825, "(a)")
    draw_metric(axes[1], values, "mPFC", "ARI", 20260826, "(b)")
    draw_metric(axes[2], values, "HPR", "NMI", 20260827, "(c)")
    draw_metric(axes[3], values, "HPR", "ARI", 20260828, "(d)")
    for axis, metric in zip(axes, ("NMI", "ARI", "NMI", "ARI")):
        axis.set_ylabel(metric)
        axis.set_box_aspect(1)

    figure.subplots_adjust(
        left=0.045,
        right=0.995,
        top=0.84,
        bottom=0.22,
        wspace=0.30,
    )

    # Guard against accidentally returning to shallow, wide panels.
    figure.canvas.draw()
    for axis in axes:
        extent = axis.get_window_extent()
        assert np.isclose(extent.width / extent.height, 1.0, atol=1e-8)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / "lowplex_multisection_ari_nmi_boxplots"
    for extension in ("pdf", "png", "svg"):
        options = {"dpi": 400} if extension == "png" else {}
        figure.savefig(Path(f"{stem}.{extension}"), bbox_inches="tight", **options)
    plt.close(figure)
    values.to_csv(RESULT_ROOT / "lowplex_boxplot_source_values.csv", index=False)


if __name__ == "__main__":
    main()

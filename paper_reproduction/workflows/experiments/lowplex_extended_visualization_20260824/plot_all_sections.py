"""Plot all mPFC and HPR sections with the current HGB-ST revision.

The figures reuse the fixed seed-0 predictions and the audited baseline outputs.
Hungarian alignment is applied only to the displayed colors; ARI and NMI are
computed from the original cluster identifiers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from benchmarks.stransfer_external_20260816 import (  # noqa: E402
    plot_figure5_comparison_candidate as lowplex,
)


CURRENT_ROOT = ROOT / "results/simple_hierarchical_fusion_full_benchmark_20260822"
BASELINE_TABLE = (
    ROOT
    / "results/stransfer_external_20260816/baselines_seed0/combined_section_runs.csv"
)
RESULT_ROOT = ROOT / "results/lowplex_extended_visualization_20260824"
FIGURE_ROOT = RESULT_ROOT / "figures"
PDF_ROOT = ROOT / "output/pdf"
MANUSCRIPT_ROOT = (
    ROOT
    / "HGB-ST Bioinformatics"
    / "paper"
    / "latex"
    / "figures"
    / "external_validation"
)


COHORTS = {
    "mPFC": {
        "title": "mPFC STARmap: cross-individual spatial comparison across three sections",
        "label_key": "region",
        "methods": ("Reference", "HGB-ST", "MENDER", "BASS"),
        "point_size": 7.0,
        "figsize": (10.8, 8.0),
        "output_stem": "mpfc_all_sections_spatial_comparison",
        "sections": (
            (
                "BZ5",
                "BZ5",
                ROOT / "data/stransfer_external/mPFC/20180417_BZ5_control.h5ad",
            ),
            (
                "BZ9",
                "BZ9",
                ROOT / "data/stransfer_external/mPFC/20180419_BZ9_control.h5ad",
            ),
            (
                "BZ14",
                "BZ14",
                ROOT / "data/stransfer_external/mPFC/20180424_BZ14_control.h5ad",
            ),
        ),
    },
    "HPR": {
        "title": "HPR MERFISH: serial-section spatial comparison across five Bregma positions",
        "label_key": "domain",
        "methods": ("Reference", "HGB-ST", "MENDER", "GraphST"),
        "point_size": 2.2,
        "figsize": (14.5, 8.5),
        "output_stem": "hpr_all_sections_spatial_comparison",
        "sections": tuple(
            (
                f"MERFISH_0.{position}",
                f"Bregma 0.{position}",
                ROOT / f"data/stransfer_external/HPR/MERFISH_0.{position}.h5ad",
            )
            for position in ("04", "09", "14", "19", "24")
        ),
    },
}


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _read_current_table() -> pd.DataFrame:
    table = pd.read_csv(CURRENT_ROOT / "per_run.csv")
    table = table[
        table["cohort"].isin(COHORTS)
        & (pd.to_numeric(table["clustering_seed"]) == 0)
    ].copy()
    return table.set_index(["cohort", "dataset"])


def _read_baseline_table() -> pd.DataFrame:
    table = pd.read_csv(BASELINE_TABLE)
    table["ARI"] = pd.to_numeric(table["ARI"])
    table["NMI"] = pd.to_numeric(table["NMI"])
    return table


def _prediction_path(
    cohort: str,
    dataset: str,
    method: str,
    baseline_table: pd.DataFrame,
) -> Path:
    if method == "HGB-ST":
        return CURRENT_ROOT / f"seed0/{cohort}/{dataset}/spot_clusters.csv"
    row = baseline_table[
        (baseline_table["dataset"] == dataset)
        & (baseline_table["method"] == method)
    ]
    if len(row) != 1:
        raise RuntimeError(
            f"Expected one baseline prediction for {dataset}/{method}; found {len(row)}"
        )
    source = str(row.iloc[0]["source_file"]).replace("\\", "/")
    return (ROOT / source).with_suffix(".csv")


def _load_prediction(path: Path, method: str, spots: np.ndarray) -> np.ndarray:
    frame = pd.read_csv(path)
    column = "hgb_st_cluster" if method == "HGB-ST" else "prediction"
    if "spot" not in frame or column not in frame:
        raise ValueError(f"Missing spot/{column} columns in {path}")
    values = (
        frame.assign(spot=frame["spot"].astype(str))
        .set_index("spot")
        .reindex(spots.astype(str))[column]
    )
    if values.isna().any():
        raise ValueError(f"{path} misses {int(values.isna().sum())} observations")
    return values.to_numpy(dtype=int)


def _metrics(
    cohort: str,
    dataset: str,
    method: str,
    current_table: pd.DataFrame,
    baseline_table: pd.DataFrame,
) -> tuple[float, float]:
    if method == "HGB-ST":
        row = current_table.loc[(cohort, dataset)]
        return float(row["ARI"]), float(row["NMI"])
    row = baseline_table[
        (baseline_table["dataset"] == dataset)
        & (baseline_table["method"] == method)
    ]
    if len(row) != 1:
        raise RuntimeError(f"Missing metric row for {dataset}/{method}")
    return float(row.iloc[0]["ARI"]), float(row.iloc[0]["NMI"])


def _plot_cohort(
    cohort: str,
    spec: dict[str, object],
    current_table: pd.DataFrame,
    baseline_table: pd.DataFrame,
) -> tuple[list[Path], list[dict[str, object]]]:
    sections = list(spec["sections"])
    methods = list(spec["methods"])
    figure = plt.figure(figsize=spec["figsize"])
    grid = figure.add_gridspec(
        len(methods),
        len(sections) + 1,
        width_ratios=[1.0] * len(sections) + [0.50],
        left=0.075 if cohort == "mPFC" else 0.050,
        right=0.985,
        top=0.895,
        bottom=0.045,
        hspace=0.25,
        wspace=0.09,
    )
    records: list[dict[str, object]] = []
    canonical_categories: list[str] | None = None

    for column, (dataset, section_title, data_path) in enumerate(sections):
        data = ad.read_h5ad(Path(data_path))
        spatial = np.asarray(data.obsm["spatial"])
        truth, categories = lowplex.encode_truth(
            data.obs[str(spec["label_key"])].astype(str).to_numpy(), cohort
        )
        if canonical_categories is None:
            canonical_categories = categories
        elif categories != canonical_categories:
            raise ValueError(
                f"Category order changed in {dataset}: {categories} vs {canonical_categories}"
            )

        for row_index, method in enumerate(methods):
            axis = figure.add_subplot(grid[row_index, column])
            if method == "Reference":
                displayed = truth
                metric_title = section_title if row_index == 0 else ""
                prediction_file = Path(data_path)
                ari = nmi = np.nan
            else:
                prediction_file = _prediction_path(
                    cohort, dataset, method, baseline_table
                )
                prediction = _load_prediction(
                    prediction_file, method, data.obs_names.to_numpy()
                )
                displayed = lowplex.align_prediction(truth, prediction)
                ari, nmi = _metrics(
                    cohort, dataset, method, current_table, baseline_table
                )
                metric_title = f"ARI={ari:.3f}  NMI={nmi:.3f}"
            axis.scatter(
                spatial[:, 0],
                spatial[:, 1],
                c=[
                    lowplex.COLORS[int(value) % len(lowplex.COLORS)]
                    for value in displayed
                ],
                s=float(spec["point_size"]),
                linewidths=0,
                alpha=0.96,
                rasterized=True,
            )
            axis.set_title(
                metric_title,
                fontsize=9.5 if cohort == "mPFC" else 8.4,
                fontweight="bold" if method == "Reference" else "normal",
                pad=3,
            )
            axis.set_aspect("equal")
            axis.set_anchor("C")
            axis.axis("off")
            if column == 0:
                axis.text(
                    -0.12 if cohort == "mPFC" else -0.10,
                    0.50,
                    method,
                    transform=axis.transAxes,
                    ha="right",
                    va="center",
                    fontsize=10.2,
                    fontweight="bold" if method == "HGB-ST" else "normal",
                    clip_on=False,
                )
            records.append(
                {
                    "cohort": cohort,
                    "dataset": dataset,
                    "section_label": section_title,
                    "method": method,
                    "ARI": ari,
                    "NMI": nmi,
                    "n_observations": int(data.n_obs),
                    "prediction_file": prediction_file.relative_to(ROOT).as_posix(),
                    "hungarian_alignment_for_color_display_only": method != "Reference",
                }
            )

    legend_axis = figure.add_subplot(grid[:, -1])
    legend_axis.axis("off")
    assert canonical_categories is not None
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=lowplex.COLORS[index],
            label=label,
            markersize=5.5,
        )
        for index, label in enumerate(canonical_categories)
    ]
    legend_axis.legend(
        handles=handles,
        title="Annotated class",
        loc="center left",
        frameon=False,
        fontsize=8.6,
        title_fontsize=9.2,
        handletextpad=0.5,
        borderaxespad=0,
    )
    figure.suptitle(str(spec["title"]), y=0.965, fontsize=13.0, fontweight="bold")

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    PDF_ROOT.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = str(spec["output_stem"])
    pdf_path = PDF_ROOT / f"{stem}.pdf"
    manuscript_pdf_path = MANUSCRIPT_ROOT / f"{stem}.pdf"
    png_path = FIGURE_ROOT / f"{stem}.png"
    figure.savefig(pdf_path, dpi=400, bbox_inches="tight")
    figure.savefig(manuscript_pdf_path, dpi=400, bbox_inches="tight")
    figure.savefig(png_path, dpi=400, bbox_inches="tight")
    plt.close(figure)
    return [pdf_path, manuscript_pdf_path, png_path], records


def main() -> None:
    _style()
    current_table = _read_current_table()
    baseline_table = _read_baseline_table()
    outputs: list[Path] = []
    records: list[dict[str, object]] = []
    for cohort, spec in COHORTS.items():
        cohort_outputs, cohort_records = _plot_cohort(
            cohort, spec, current_table, baseline_table
        )
        outputs.extend(cohort_outputs)
        records.extend(cohort_records)
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(RESULT_ROOT / "all_sections_manifest.csv", index=False)
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()

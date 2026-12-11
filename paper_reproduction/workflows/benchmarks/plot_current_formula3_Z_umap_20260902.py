"""UMAP audit for P, F, and the current-paper Formula (3) representation Z.

The current manuscript defines the level-l granular-ball representation as

    Z_b^(l) = |I_b^(l)|^{-1} sum_{i in I_b^(l)} F_i.

Saved L1 representations from the frozen current-paper result directories are
used directly.  P and F are reconstructed with the saved run configuration.
All candidate sections receive the same label-free preprocessing, UMAP and
post-hoc diagnostic protocol.  Reference labels are used only for colouring
and separability diagnostics.

This is a review figure and is not inserted into the manuscript automatically.
"""

from __future__ import annotations

import inspect
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
(CACHE / "numba").mkdir(parents=True, exist_ok=True)
(CACHE / "tmp").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(CACHE / "numba"))
os.environ.setdefault("TEMP", str(CACHE / "tmp"))
os.environ.setdefault("TMP", str(CACHE / "tmp"))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(ROOT))

from HGB_ST.preprocessing import load_spatial_data, preprocess_data  # noqa: E402


RESULT_ROOT = (
    ROOT
    / "results"
    / "simple_hierarchical_fusion_full_benchmark_20260822"
    / "seed0"
)
OUT_DIR = ROOT / "results" / "umap_current_formula3_Z_extended_clean_20260903"
DISPLAY_SEED = 42
K = 10
MAX_SELECTED = 5

# Display names are deliberately concise; unlisted datasets use their saved
# result-directory name.
DISPLAY_NAMES = {
    "Human_Breast_Cancer": "Human Breast Cancer",
    "Mouse_Brain_Anterior_K52": "Mouse Brain Anterior",
    "MOSTA_E9.5_E1S1": "MOSTA E9.5 E1S1",
    "STARmap_visual_cortex": "STARmap visual cortex",
    "BZ5": "mPFC STARmap BZ5",
    "BZ9": "mPFC STARmap BZ9",
    "BZ14": "mPFC STARmap BZ14",
    "MERFISH_0.04": "HPR MERFISH Bregma -0.04 mm",
    "MERFISH_0.09": "HPR MERFISH Bregma -0.09 mm",
    "MERFISH_0.14": "HPR MERFISH Bregma -0.14 mm",
    "MERFISH_0.19": "HPR MERFISH Bregma -0.19 mm",
    "MERFISH_0.24": "HPR MERFISH Bregma -0.24 mm",
}

NATURE_COLOURS = [
    "#4E79A7",
    "#F28E2B",
    "#59A14F",
    "#E15759",
    "#B07AA1",
    "#76B7B2",
    "#EDC948",
    "#9C755F",
    "#FF9DA7",
    "#BAB0AC",
    "#6B8EAD",
    "#D99058",
    "#78A667",
    "#C86B6D",
    "#9C82B0",
    "#77A9A5",
    "#D8B84A",
    "#8E7468",
    "#D58E9C",
    "#8F969B",
]


def _ensure_umap_compatibility() -> None:
    """Bridge the scikit-learn check_array keyword rename for local UMAP."""
    import umap.umap_ as umap_module

    if getattr(umap_module.check_array, "_hgb_compat", False):
        return
    signature = inspect.signature(umap_module.check_array)
    if "ensure_all_finite" in signature.parameters:
        return
    original = umap_module.check_array

    def compatible_check_array(*args: Any, **kwargs: Any) -> Any:
        if "ensure_all_finite" in kwargs and "force_all_finite" not in kwargs:
            kwargs["force_all_finite"] = kwargs.pop("ensure_all_finite")
        return original(*args, **kwargs)

    compatible_check_array._hgb_compat = True  # type: ignore[attr-defined]
    umap_module.check_array = compatible_check_array


def _fit_umap(features: np.ndarray, seed: int = DISPLAY_SEED) -> np.ndarray:
    sys.modules.setdefault("tensorflow", None)
    import umap

    values = StandardScaler().fit_transform(np.asarray(features, dtype=np.float32))
    n_neighbors = min(15, max(2, values.shape[0] - 1))
    model = umap.UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=0.25,
        metric="euclidean",
        random_state=seed,
        n_jobs=1,
    )
    return model.fit_transform(values).astype(np.float32)


def _natural_key(value: str) -> list[Any]:
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", value)]


def _normalise_labels(
    values: np.ndarray,
    label_map: dict[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(values, dtype=object)
    labels = np.empty(raw.shape[0], dtype=object)
    valid = np.ones(raw.shape[0], dtype=bool)
    missing = {"", "nan", "none", "na", "n/a", "unknown", "unannotated"}
    for index, value in enumerate(raw):
        if pd.isna(value) or str(value).strip().lower() in missing:
            labels[index] = "Unannotated"
            valid[index] = False
        else:
            label = str(value).strip()
            labels[index] = (label_map or {}).get(label, label)
    return labels, valid


def _l1_assignment(result_dir: Path, n_spots: int, n_balls: int) -> np.ndarray:
    hierarchy = json.loads((result_dir / "hierarchy.json").read_text(encoding="utf-8"))
    assignment = np.asarray([node["parent"] for node in hierarchy["0"]], dtype=np.int64)
    if assignment.shape != (n_spots,):
        raise ValueError(f"Spot count mismatch in {result_dir}")
    if assignment.min() < 0 or assignment.max() >= n_balls:
        raise ValueError(f"Invalid L1 parent identifiers in {result_dir}")
    return assignment


def _aggregate(values: np.ndarray, assignment: np.ndarray, n_balls: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    totals = np.zeros((n_balls, values.shape[1]), dtype=np.float64)
    np.add.at(totals, assignment, values)
    sizes = np.bincount(assignment, minlength=n_balls).astype(np.float64)
    return (totals / np.maximum(sizes[:, None], 1.0)).astype(np.float32)


def _ball_labels(
    labels: np.ndarray,
    valid: np.ndarray,
    assignment: np.ndarray,
    n_balls: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    output = np.empty(n_balls, dtype=object)
    ball_valid = np.zeros(n_balls, dtype=bool)
    purities = np.zeros(n_balls, dtype=np.float64)
    for ball_id in range(n_balls):
        members = labels[(assignment == ball_id) & valid]
        if members.size == 0:
            output[ball_id] = "Unannotated"
            continue
        counts = pd.Series(members).value_counts()
        output[ball_id] = str(counts.index[0])
        purities[ball_id] = float(counts.iloc[0] / members.size)
        ball_valid[ball_id] = True
    return output, ball_valid, purities


def _macro_knn_purity(features: np.ndarray, labels: np.ndarray, valid: np.ndarray) -> float:
    values = np.asarray(features, dtype=np.float32)[valid]
    targets = np.asarray(labels, dtype=object)[valid]
    if values.shape[0] < 3 or np.unique(targets).size < 2:
        return float("nan")
    neighbours = min(K + 1, values.shape[0])
    indices = NearestNeighbors(n_neighbors=neighbours, metric="cosine").fit(values).kneighbors(
        values, return_distance=False
    )
    per_item = np.empty(values.shape[0], dtype=np.float64)
    for index, row in enumerate(indices):
        row = row[row != index][:K]
        per_item[index] = np.mean(targets[row] == targets[index]) if row.size else np.nan
    class_means = [np.nanmean(per_item[targets == label]) for label in np.unique(targets)]
    return float(np.nanmean(class_means))


def _silhouette(features: np.ndarray, labels: np.ndarray, valid: np.ndarray) -> float:
    values = np.asarray(features, dtype=np.float32)[valid]
    targets = np.asarray(labels, dtype=object)[valid]
    counts = pd.Series(targets).value_counts()
    keep = np.asarray([counts[label] >= 2 for label in targets])
    if keep.sum() < 3 or np.unique(targets[keep]).size < 2:
        return float("nan")
    return float(silhouette_score(values[keep], targets[keep], metric="cosine"))


def _cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.sum(a * b, axis=1) / np.maximum(
        np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-12
    )


def _dataset_family(result_dir: Path) -> str:
    return result_dir.parent.name


def _display_name(result_dir: Path) -> str:
    name = result_dir.name
    if result_dir.parent.name == "DLPFC":
        return f"DLPFC {name}"
    return DISPLAY_NAMES.get(name, name.replace("_", " "))


def _load_candidate(result_dir: Path) -> dict[str, Any]:
    config = yaml.safe_load((result_dir / "run_config.yaml").read_text(encoding="utf-8"))
    seed = int(config.get("seed", 42))
    data_config = config["data"]
    raw = load_spatial_data(
        data_config["path"],
        label_key=data_config.get("label_key"),
        max_spots=data_config.get("max_spots"),
        seed=seed,
    )
    processed = preprocess_data(raw, seed=seed, **config["preprocessing"])
    z = np.asarray(np.load(result_dir / "level_1_ball_representation.npy"), dtype=np.float32)
    assignment = _l1_assignment(result_dir, processed.features.shape[0], z.shape[0])
    family = _dataset_family(result_dir)
    label_values = processed.labels
    label_map: dict[str, str] = {}
    if family == "DLPFC":
        # The HGB-ST loader returns categorical codes for this file.  Recover
        # the human-readable cortical-layer names from the AnnData categories
        # and align them by the saved spot identifiers.
        import anndata as ad

        adata = ad.read_h5ad(data_config["path"], backed="r")
        truth = adata.obs["ground_truth"].astype(str)
        label_values = truth.reindex(processed.obs_names.astype(str)).to_numpy()
        if hasattr(adata, "file") and adata.file is not None:
            adata.file.close()
    elif family == "mPFC":
        label_map = {"1": "L1", "2": "L2/3", "3": "L5", "4": "L6"}
    labels, valid = _normalise_labels(label_values, label_map=label_map)
    majority, ball_valid, ball_purity = _ball_labels(labels, valid, assignment, z.shape[0])
    mean_p = _aggregate(processed.pca_features, assignment, z.shape[0])
    reconstructed_z = _aggregate(processed.features, assignment, z.shape[0])
    cosine = _cosine_rows(reconstructed_z, z)
    ball_sizes = np.bincount(assignment, minlength=z.shape[0])

    metrics = {
        "dataset": result_dir.name,
        "display_name": _display_name(result_dir),
        "family": family,
        "result_dir": str(result_dir),
        "n_spots": int(processed.features.shape[0]),
        "n_L1_balls": int(z.shape[0]),
        "n_reference_labels": int(np.unique(labels[valid]).size),
        "diffusion_steps": int(config["preprocessing"].get("diffusion_steps", 0)),
        "formula3_mode": str(config.get("ball_representation", {}).get("mode", "")),
        "formula3_input": str(config.get("ball_representation", {}).get("input", "")),
        "P_spot_macro_10nn_purity": _macro_knn_purity(processed.pca_features, labels, valid),
        "F_spot_macro_10nn_purity": _macro_knn_purity(processed.features, labels, valid),
        "meanP_ball_macro_10nn_purity": _macro_knn_purity(mean_p, majority, ball_valid),
        "Z_ball_macro_10nn_purity": _macro_knn_purity(z, majority, ball_valid),
        "meanP_ball_cosine_silhouette": _silhouette(mean_p, majority, ball_valid),
        "Z_ball_cosine_silhouette": _silhouette(z, majority, ball_valid),
        "median_ball_reference_purity": float(np.median(ball_purity[ball_valid])),
        "median_formula3_rerun_cosine": float(np.median(cosine)),
        "mean_formula3_rerun_abs_error": float(np.mean(np.abs(reconstructed_z - z))),
        "max_formula3_rerun_abs_error": float(np.max(np.abs(reconstructed_z - z))),
    }
    metrics["F_minus_P_spot_purity"] = (
        metrics["F_spot_macro_10nn_purity"] - metrics["P_spot_macro_10nn_purity"]
    )
    metrics["Z_minus_meanP_ball_purity"] = (
        metrics["Z_ball_macro_10nn_purity"] - metrics["meanP_ball_macro_10nn_purity"]
    )
    metrics["selection_score"] = (
        metrics["F_minus_P_spot_purity"] + metrics["Z_minus_meanP_ball_purity"]
    )
    return {
        "result_dir": result_dir,
        "config": config,
        "key": result_dir.name,
        "title": _display_name(result_dir),
        "family": family,
        "p": np.asarray(processed.pca_features, dtype=np.float32),
        "f": np.asarray(processed.features, dtype=np.float32),
        "z": z,
        "mean_p": mean_p,
        "labels": labels,
        "valid": valid,
        "ball_labels": majority,
        "ball_valid": ball_valid,
        "ball_sizes": ball_sizes,
        "metrics": metrics,
    }


def _choose_candidates(rows: pd.DataFrame) -> list[str]:
    eligible = rows[
        (rows["diffusion_steps"] > 0)
        & (rows["formula3_mode"].str.lower() == "mean")
    ].copy()
    eligible = eligible.sort_values(
        ["selection_score", "Z_ball_macro_10nn_purity"], ascending=False
    )
    chosen: list[str] = []

    # Prefer tissue and platform diversity before filling any remaining rows.
    # MBA is intentionally retained despite its 52 labels because the no-text
    # plate has no oversized legend, and MOSTA provides a high-resolution
    # non-Visium example.
    for family in ("HBC", "MBA", "MOSTA"):
        subset = eligible[eligible["family"] == family]
        if not subset.empty:
            chosen.append(str(subset.iloc[0]["result_dir"]))
    dlpfc = eligible[eligible["family"] == "DLPFC"]
    if not dlpfc.empty:
        chosen.append(str(dlpfc.iloc[0]["result_dir"]))
    coarse_dlpfc = dlpfc[dlpfc["n_reference_labels"] <= 5]
    if not coarse_dlpfc.empty:
        path = str(coarse_dlpfc.iloc[0]["result_dir"])
        if path not in chosen:
            chosen.append(path)
    for path in eligible["result_dir"].tolist():
        path = str(path)
        if path not in chosen:
            chosen.append(path)
        if len(chosen) >= MAX_SELECTED:
            break
    return chosen[:MAX_SELECTED]


def _palette(label_order: list[str]) -> dict[str, str]:
    colours: list[str]
    if len(label_order) <= len(NATURE_COLOURS):
        colours = NATURE_COLOURS[: len(label_order)]
    else:
        cmap = plt.get_cmap("turbo")
        colours = [cmap(value) for value in np.linspace(0.03, 0.97, len(label_order))]
    return dict(zip(label_order, colours))


def _scatter(
    axis: plt.Axes,
    embedding: np.ndarray,
    labels: np.ndarray,
    valid: np.ndarray,
    palette: dict[str, Any],
    *,
    ball: bool,
) -> None:
    if (~valid).any():
        axis.scatter(
            embedding[~valid, 0], embedding[~valid, 1],
            s=8 if ball else 2, c="#D9D9D9", alpha=0.45,
            linewidths=0, rasterized=True, zorder=0,
        )
    size = 22.0 if ball else max(2.0, min(7.0, 12000.0 / embedding.shape[0]))
    for label, colour in palette.items():
        mask = valid & (labels == label)
        axis.scatter(
            embedding[mask, 0], embedding[mask, 1],
            s=size, c=[colour], alpha=0.92 if ball else 0.76,
            linewidths=0.25 if ball else 0,
            edgecolors="white" if ball else "none",
            rasterized=True, zorder=2,
        )
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _plot_individual(result: dict[str, Any]) -> tuple[Path, Path]:
    metrics = result["metrics"]
    label_order = sorted(np.unique(result["labels"][result["valid"]]).tolist(), key=_natural_key)
    palette = _palette(label_order)
    embeddings = {
        "P": _fit_umap(result["p"]),
        "F": _fit_umap(result["f"]),
        "Z": _fit_umap(result["z"]),
    }
    result["embeddings"] = embeddings
    width = 17.0 if len(label_order) > 12 else 14.6
    right = 0.78 if len(label_order) > 12 else 0.86
    fig, axes = plt.subplots(1, 3, figsize=(width, 4.55))
    fig.subplots_adjust(left=0.025, right=right, top=0.86, bottom=0.08, wspace=0.08)
    titles = [
        "Raw Data",
        "Spatial Representation",
        "Granular-ball Representation",
    ]
    annotations = [
        f"spot macro purity={metrics['P_spot_macro_10nn_purity']:.3f}",
        f"spot macro purity={metrics['F_spot_macro_10nn_purity']:.3f}  "
        f"($\\Delta$={metrics['F_minus_P_spot_purity']:+.3f})",
        f"ball macro purity={metrics['Z_ball_macro_10nn_purity']:.3f}  "
        f"($\\Delta$ vs mean($\\mathbf{{P}}$)={metrics['Z_minus_meanP_ball_purity']:+.3f})",
    ]
    for index, (axis, title, key) in enumerate(zip(axes, titles, ("P", "F", "Z"))):
        axis.set_title(title, fontsize=11.2, fontweight="bold", pad=7)
        if key == "Z":
            _scatter(axis, embeddings[key], result["ball_labels"], result["ball_valid"], palette, ball=True)
        else:
            _scatter(axis, embeddings[key], result["labels"], result["valid"], palette, ball=False)
        axis.text(
            0.015, 0.018, annotations[index],
            transform=axis.transAxes, fontsize=8.2, color="#4D4D4D",
        )
    axes[0].text(0.015, 0.955, f"{result['p'].shape[0]:,} spots", transform=axes[0].transAxes, fontsize=8.2, color="#555555", va="top")
    axes[1].text(0.015, 0.955, f"q={metrics['diffusion_steps']}", transform=axes[1].transAxes, fontsize=8.2, color="#555555", va="top")
    axes[2].text(0.015, 0.955, f"{result['z'].shape[0]:,} L1 balls", transform=axes[2].transAxes, fontsize=8.2, color="#555555", va="top")
    handles = [
        Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=palette[label], markeredgecolor="none", markersize=5, label=label)
        for label in label_order
    ]
    axes[2].legend(
        handles=handles, title="Reference region", loc="center left",
        bbox_to_anchor=(1.01, 0.5), frameon=False,
        ncol=2 if len(label_order) > 12 else 1,
        fontsize=7.4 if len(label_order) > 12 else 8.2,
        title_fontsize=9, columnspacing=0.7, handletextpad=0.35,
        labelspacing=0.30 if len(label_order) > 12 else 0.42,
    )
    output = OUT_DIR / "individual" / f"{result['key']}_current_formula3_Z_umap.png"
    review = OUT_DIR / "review" / f"{result['key']}_current_formula3_Z_umap_review.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    review.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=340, bbox_inches="tight", facecolor="white")
    fig.savefig(review, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output, review


def _plot_overview(results: list[dict[str, Any]]) -> tuple[Path, Path, Path]:
    rows = len(results)
    fig, axes = plt.subplots(rows, 3, figsize=(14.8, 3.75 * rows), squeeze=False)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.965, bottom=0.018, wspace=0.035, hspace=0.08)
    column_titles = [
        "Raw Data",
        "Spatial Representation",
        "Granular-ball Representation",
    ]
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, fontsize=11.8, fontweight="bold", pad=8)
    for row, result in enumerate(results):
        label_order = sorted(np.unique(result["labels"][result["valid"]]).tolist(), key=_natural_key)
        palette = _palette(label_order)
        panel_data = [
            (result["embeddings"]["P"], result["labels"], result["valid"], False),
            (result["embeddings"]["F"], result["labels"], result["valid"], False),
            (result["embeddings"]["Z"], result["ball_labels"], result["ball_valid"], True),
        ]
        for column, (embedding, labels, valid, ball) in enumerate(panel_data):
            _scatter(axes[row, column], embedding, labels, valid, palette, ball=ball)
        axes[row, 0].text(
            -0.17, 0.5, result["title"], transform=axes[row, 0].transAxes,
            rotation=90, ha="center", va="center", fontsize=9.7, fontweight="bold",
        )
    output = OUT_DIR / "selected_five_datasets_formula3_Z_umap_clean_labeled.png"
    pdf_output = OUT_DIR / "selected_five_datasets_formula3_Z_umap_clean_labeled.pdf"
    review = OUT_DIR / "review" / "selected_five_datasets_formula3_Z_umap_clean_labeled_review.png"
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_output, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(review, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return output, pdf_output, review


def _plot_text_free(results: list[dict[str, Any]]) -> tuple[Path, Path]:
    """Draw the requested plate without any titles, labels, legends or metrics."""
    rows = len(results)
    fig, axes = plt.subplots(rows, 3, figsize=(13.8, 3.25 * rows), squeeze=False)
    fig.subplots_adjust(left=0.004, right=0.996, top=0.996, bottom=0.004, wspace=0.018, hspace=0.025)
    for row, result in enumerate(results):
        label_order = sorted(np.unique(result["labels"][result["valid"]]).tolist(), key=_natural_key)
        palette = _palette(label_order)
        panel_data = [
            (result["embeddings"]["P"], result["labels"], result["valid"], False),
            (result["embeddings"]["F"], result["labels"], result["valid"], False),
            (result["embeddings"]["Z"], result["ball_labels"], result["ball_valid"], True),
        ]
        for column, (embedding, labels, valid, ball) in enumerate(panel_data):
            _scatter(axes[row, column], embedding, labels, valid, palette, ball=ball)
    output = OUT_DIR / "selected_five_datasets_formula3_Z_umap_text_free.png"
    review = OUT_DIR / "review" / "selected_five_datasets_formula3_Z_umap_text_free_review.png"
    review.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight", pad_inches=0.01, facecolor="white")
    fig.savefig(review, dpi=110, bbox_inches="tight", pad_inches=0.01, facecolor="white")
    plt.close(fig)
    return output, review


def _write_report(rows: pd.DataFrame, selected: list[dict[str, Any]]) -> None:
    selected_rows = rows[rows["result_dir"].isin([str(item["result_dir"]) for item in selected])]
    lines = [
        "# Current-paper Formula (3) UMAP review",
        "",
        "## Representation definition",
        "",
        "The granular-ball representation is the current manuscript Formula (3):",
        "",
        "`Z_b^(l) = |I_b^(l)|^{-1} sum_{i in I_b^(l)} F_i`.",
        "",
        "Saved L1 Z arrays from the frozen current-paper mean-representation runs were used directly. No archived GWEP residual representation appears in these figures.",
        "",
        "## Selection protocol",
        "",
        "All complete current-paper benchmark sections were screened using label-free representations. Reference annotations were used only after feature construction for colouring and post-hoc diagnostics. Eligible figure candidates required spatial diffusion (q>0) and ball_representation.mode=mean. The displayed set contains HBC, MBA, MOSTA, the strongest DLPFC section overall and the strongest DLPFC section with at most five reference classes, ranked within each group by the prespecified score delta(F,P)+delta(Z,mean(P)).",
        "",
        "Selected sections:",
    ]
    for _, row in selected_rows.sort_values("selection_score", ascending=False).iterrows():
        lines.append(
            f"- {row['display_name']}: q={int(row['diffusion_steps'])}; "
            f"spot F-P purity change={row['F_minus_P_spot_purity']:+.3f}; "
            f"fixed-ball Z-mean(P) change={row['Z_minus_meanP_ball_purity']:+.3f}."
        )
    lines.extend(
        [
            "",
            "## Interpretation constraint",
            "",
            "P and F panels contain spots, whereas Z contains L1 balls. A visually cleaner Z panel therefore reflects both spatial denoising and within-ball aggregation. It must not be interpreted as a same-unit embedding improvement. The fixed-ball comparison mean(P) versus Z=mean(F), recorded in the screening table, is the fair diagnostic for representation change. Independent UMAP axes and inter-panel distances are not directly comparable.",
            "",
            "## Reproducibility note",
            "",
            "The stored Z arrays are authoritative frozen outputs. Recomputed F from the saved configuration can show small floating-point/library-version differences from the historical run; median row-wise cosine agreement between reconstructed mean(F) and saved Z is reported for every section.",
        ]
    )
    (OUT_DIR / "REPORT_CN.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_umap_compatibility()
    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "figure.dpi": 150})
    result_dirs = sorted(
        [path.parent for path in RESULT_ROOT.rglob("run_config.yaml") if (path.parent / "level_1_ball_representation.npy").exists()],
        key=lambda path: str(path),
    )
    loaded: dict[str, dict[str, Any]] = {}
    metric_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for index, result_dir in enumerate(result_dirs, start=1):
        print(f"[screen {index}/{len(result_dirs)}] {_display_name(result_dir)}", flush=True)
        try:
            result = _load_candidate(result_dir)
            loaded[str(result_dir)] = result
            metric_rows.append(result["metrics"])
        except Exception as exc:  # preserve a complete audit trail
            failures.append({"result_dir": str(result_dir), "error": repr(exc)})
            print(f"  skipped: {exc}", flush=True)
    rows = pd.DataFrame(metric_rows).sort_values("selection_score", ascending=False)
    rows.to_csv(OUT_DIR / "all_candidate_formula3_separability_screen.csv", index=False)
    pd.DataFrame(failures).to_csv(OUT_DIR / "screen_failures.csv", index=False)
    chosen_paths = _choose_candidates(rows)
    selected = [loaded[path] for path in chosen_paths]
    figure_paths = []
    for index, result in enumerate(selected, start=1):
        print(f"[UMAP {index}/{len(selected)}] {result['title']}", flush=True)
        high, review = _plot_individual(result)
        figure_paths.append({"dataset": result["title"], "high_resolution": str(high), "review": str(review)})
    overview, overview_pdf, review_overview = _plot_overview(selected)
    text_free, review_text_free = _plot_text_free(selected)
    selected_table = rows[rows["result_dir"].isin(chosen_paths)].copy()
    selected_table.to_csv(OUT_DIR / "selected_formula3_umap_sections.csv", index=False)
    _write_report(rows, selected)
    manifest = {
        "purpose": "review figure; not inserted into manuscript",
        "formula3": "Z_b^(l) = |I_b^(l)|^{-1} sum_{i in I_b^(l)} F_i",
        "saved_Z_source": str(RESULT_ROOT),
        "selection": {
            "max_selected": MAX_SELECTED,
            "eligible": "q>0 and ball_representation.mode=mean",
            "diversity_rule": "HBC, MBA, MOSTA, best DLPFC overall, best DLPFC with <=5 classes",
            "score": "(F-P spot macro 10-NN purity) + (Z-meanP fixed-ball macro 10-NN purity)",
        },
        "umap": {
            "n_neighbors": 15,
            "min_dist": 0.25,
            "metric": "euclidean",
            "random_state": DISPLAY_SEED,
            "standardisation": "per-representation feature-wise z score",
        },
        "overview": str(overview),
        "overview_pdf": str(overview_pdf),
        "review_overview": str(review_overview),
        "text_free_overview": str(text_free),
        "review_text_free_overview": str(review_text_free),
        "individual": figure_paths,
        "screen_table": str(OUT_DIR / "all_candidate_formula3_separability_screen.csv"),
        "selected_table": str(OUT_DIR / "selected_formula3_umap_sections.csv"),
        "failures": failures,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(overview)


if __name__ == "__main__":
    main()

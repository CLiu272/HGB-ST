"""Marker, spatially variable gene, and pathway validation for HGB-ST domains.

The script analyses the saved GWEP-before-round-1 predictions used by the
Bioinformatics manuscript.  Differential markers are computed on library-size
normalized log expression using Welch tests with Benjamini--Hochberg control.
Spatially variable genes (SVGs) are evaluated with Moran's I on a symmetric
spatial KNN graph and a normal-approximation test with genome-wide BH control.
Functional enrichment is requested from the documented g:Profiler g:GOSt API
using the assayed genes as a custom background.

Ground-truth annotations are used only after inference to assign readable names
to predicted clusters through maximum-overlap Hungarian matching.  Marker,
SVG, and pathway calculations operate on the predicted HGB-ST partition.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm, t
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors
from statsmodels.stats.multitest import multipletests


PROJECT_ROOT = Path(__file__).resolve().parents[2]
FROZEN_ROOT = (
    PROJECT_ROOT
    / "reproductions"
    / "HGB-ST_GWEP_before_round1_20260809_110100"
)
sys.path.insert(0, str(FROZEN_ROOT))

from HGB_ST.preprocessing.preprocess import (  # noqa: E402
    _decode_strings,
    _read_encoded_array,
    _read_obs_column,
)


OUTPUT_ROOT = PROJECT_ROOT / "results" / "publication_validation_20260814"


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


DATASETS: dict[str, dict[str, Any]] = {
    "DLPFC_151673": {
        "kind": "h5ad",
        "path": Path(
            "E:/研究数据/单细胞-空转源码/Spatial-MGCN-master/"
            "Spatial-MGCN-master/generate_data/DLPFC/151673/Spatial_MGCN.h5ad"
        ),
        "prediction": PROJECT_ROOT
        / "results"
        / "dlpfc_gwep_all_visualized"
        / "151673"
        / "spot_clusters.csv",
        "label_key": "ground",
        "organism": "hsapiens",
        "spatial_neighbors": 6,
    },
    "Human_Breast_Cancer": {
        "kind": "visium",
        "path": Path(
            "E:/研究数据/生信数据集/STDatasets/STCData/STCData/"
            "Human_Breast_Cancer"
        ),
        "prediction": PROJECT_ROOT
        / "results"
        / "gwep_ablation"
        / "Human_Breast_Cancer"
        / "features_m0025_n05"
        / "spot_clusters.csv",
        "label_key": "ground_truth",
        "organism": "hsapiens",
        "spatial_neighbors": 4,
    },
    "STARmap_visual_cortex": {
        "kind": "h5ad",
        "path": Path(
            "E:/研究数据/生信数据集/STDatasets/STCData/STCData/"
            "STARmap_mouse_visual_cortex/STARmap_20180505_BY3_1k.h5ad"
        ),
        "prediction": PROJECT_ROOT
        / "results"
        / "gwep_ablation"
        / "STARmap_visual_cortex"
        / "m010n025"
        / "spot_clusters.csv",
        "label_key": "label",
        "organism": "mmusculus",
        "spatial_neighbors": 6,
    },
    "MOSTA_E9.5_E1S1": {
        "kind": "h5ad",
        "path": Path(
            "E:/研究数据/生信数据集/STDatasets/STCData/STCData/"
            "E9.5_E1S1.MOSTA.h5ad"
        ),
        "prediction": PROJECT_ROOT
        / "results"
        / "gwep_ablation"
        / "MOSTA_E9.5_E1S1"
        / "features_m0025n025"
        / "spot_clusters.csv",
        "label_key": "annotation",
        "organism": "mmusculus",
        "spatial_neighbors": 10,
    },
    "Mouse_Brain_Anterior_K52": {
        "kind": "visium",
        "path": Path(
            "E:/研究数据/生信数据集/STDatasets/STCData/STCData/"
            "Mouse_Brain_Anterior"
        ),
        "prediction": PROJECT_ROOT
        / "results"
        / "mouse_brain_anterior_52_tuning_20260812"
        / "best_hierarchical_k52"
        / "spot_clusters.csv",
        "label_key": "ground_truth",
        "organism": "mmusculus",
        "spatial_neighbors": 10,
        "selection_note": "same-slice label-guided K=52 development upper bound",
    },
}


CURATED_MARKERS: dict[str, dict[str, list[str]]] = {
    "DLPFC_151673": {
        "Layer 1": ["RELN", "LAMP5", "CPLX3"],
        "Layer 2/3": ["CUX1", "CUX2", "CALB1"],
        "Layer 4": ["RORB", "SCN4B"],
        "Layer 5": ["BCL11B", "FEZF2", "PCP4"],
        "Layer 6": ["TLE4", "FOXP2", "CRYM"],
        "White matter": ["MBP", "PLP1", "MOG", "MAG"],
    },
    "Human_Breast_Cancer": {
        "Epithelial/tumour": ["EPCAM", "KRT8", "KRT18", "KRT19", "MUC1"],
        "Immune": ["PTPRC", "CD3D", "CD3E", "CD74", "MS4A1", "LST1"],
        "Stromal": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM"],
        "Endothelial": ["PECAM1", "VWF", "KDR", "EMCN"],
        "Myoepithelial": ["ACTA2", "TAGLN", "MYL9", "KRT5", "KRT14"],
        "Proliferation": ["MKI67", "TOP2A", "PCNA", "TUBA1B"],
    },
    "STARmap_visual_cortex": {
        "Layer 1": ["Reln", "Lamp5", "Cplx3"],
        "Layer 2/3": ["Cux1", "Cux2", "Calb1"],
        "Layer 4": ["Rorb", "Scn4b"],
        "Layer 5": ["Bcl11b", "Fezf2", "Pcp4"],
        "Layer 6": ["Tle4", "Foxp2", "Crym"],
        "Inhibitory neuron": ["Gad1", "Gad2", "Slc6a1"],
        "Oligodendrocyte": ["Mbp", "Plp1", "Mog"],
        "Astrocyte": ["Gfap", "Aqp4", "Aldoc"],
    },
    "MOSTA_E9.5_E1S1": {
        "Neural progenitor": ["Sox2", "Pax6", "Nes"],
        "Neuron": ["Tubb3", "Map2", "Elavl3"],
        "Cardiac muscle": ["Nkx2-5", "Tnnt2", "Myh6"],
        "Skeletal muscle": ["Myod1", "Myog", "Des"],
        "Erythroid": ["Gata1", "Hba-a1", "Hbb-bt"],
        "Hepatic/endoderm": ["Afp", "Alb", "Foxa2", "Sox17"],
        "Endothelial": ["Pecam1", "Kdr", "Emcn"],
        "Mesenchymal": ["Col1a1", "Col1a2", "Pdgfra", "Vim"],
    },
    "Mouse_Brain_Anterior_K52": {
        "Excitatory upper-layer neuron": ["Cux1", "Cux2", "Calb1"],
        "Excitatory deep-layer neuron": ["Rorb", "Bcl11b", "Tle4", "Foxp2"],
        "Inhibitory neuron": ["Gad1", "Gad2", "Slc6a1"],
        "Oligodendrocyte": ["Mbp", "Plp1", "Mog", "Mag"],
        "Astrocyte": ["Gfap", "Aqp4", "Aldoc"],
        "Microglia": ["P2ry12", "Tmem119", "Cx3cr1"],
        "Ependymal": ["Foxj1", "Pifo", "Tppp3"],
        "Vascular": ["Pecam1", "Kdr", "Emcn", "Vwf"],
    },
}


@dataclass
class ExpressionDataset:
    name: str
    expression: Any
    genes: np.ndarray
    obs_names: np.ndarray
    spatial: np.ndarray
    truth_codes: np.ndarray
    truth_names: list[str]
    coarse_truth: np.ndarray | None = None


def _decode(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values]
    )


def _read_h5ad_dataset(name: str, specification: dict[str, Any]) -> ExpressionDataset:
    path = Path(specification["path"])
    label_key = str(specification["label_key"])
    with h5py.File(str(path), "r") as handle:
        expression = _read_encoded_array(handle["X"])
        if sparse.issparse(expression):
            expression = expression.tocsr().astype(np.float32)
        else:
            expression = np.asarray(expression, dtype=np.float32)
        var = handle["var"]
        index_key = str(var.attrs.get("_index", "_index"))
        genes = _decode_strings(var[index_key][:])
        obs = handle["obs"]
        obs_index = str(obs.attrs.get("_index", "_index"))
        obs_names = _decode_strings(obs[obs_index][:])
        codes, categories = _read_obs_column(obs, label_key)
        codes = np.asarray(codes, dtype=np.int64)
        if categories is None and "ground_truth" in obs and hasattr(obs["ground_truth"], "keys"):
            truth_node = obs["ground_truth"]
            reference_categories = _decode_strings(truth_node["categories"][:]).tolist()
            reference_codes = np.asarray(truth_node["codes"][:], dtype=np.int64)
            # Some DLPFC files store ``ground`` as 0=WM, 1=Layer1, ... while
            # the categorical ``ground_truth`` levels are ordered Layer1, ...,
            # WM.  Derive the display-name map by observed correspondence
            # instead of assuming that the two integer encodings coincide.
            categories = []
            for code in range(int(np.max(codes)) + 1):
                local = reference_codes[codes == code]
                if len(local) == 0:
                    categories.append(str(code))
                else:
                    counts = np.bincount(local, minlength=len(reference_categories))
                    categories.append(reference_categories[int(np.argmax(counts))])
        if categories is None:
            categories = [str(value) for value in np.unique(codes)]
        spatial_xy = np.asarray(handle["obsm/spatial"][:], dtype=np.float32)[:, :2]
    return ExpressionDataset(
        name=name,
        expression=expression,
        genes=np.asarray(genes).astype(str),
        obs_names=np.asarray(obs_names).astype(str),
        spatial=spatial_xy,
        truth_codes=codes,
        truth_names=[str(value) for value in categories],
    )


def _read_visium_dataset(name: str, specification: dict[str, Any]) -> ExpressionDataset:
    path = Path(specification["path"])
    matrix_path = sorted(path.glob("filtered_feature_bc_matrix*.h5"))[0]
    with h5py.File(str(matrix_path), "r") as handle:
        group = handle["matrix"]
        shape = tuple(int(value) for value in group["shape"][:])
        genes_by_spots = sparse.csc_matrix(
            (group["data"][:], group["indices"][:], group["indptr"][:]),
            shape=shape,
            dtype=np.float32,
        )
        expression = genes_by_spots.T.tocsr()
        obs_names = _decode(group["barcodes"][:])
        genes = _decode(group["features/name"][:])
    metadata = pd.read_csv(path / "metadata.tsv", sep="\t", index_col=0)
    metadata.index = metadata.index.astype(str)
    aligned = metadata.reindex(obs_names)
    truth_text = aligned[str(specification["label_key"])].astype(str).to_numpy()
    truth_names, truth_codes = np.unique(truth_text, return_inverse=True)
    if {"scaled_x", "scaled_y"}.issubset(aligned.columns):
        coordinate_columns = ["scaled_x", "scaled_y"]
    elif {"array_col", "array_row"}.issubset(aligned.columns):
        coordinate_columns = ["array_col", "array_row"]
    else:
        raise KeyError(
            "Visium metadata must contain scaled_x/scaled_y or array_col/array_row"
        )
    spatial_xy = aligned[coordinate_columns].to_numpy(dtype=np.float32)
    coarse = aligned["annot_type"].astype(str).to_numpy() if "annot_type" in aligned else None
    return ExpressionDataset(
        name=name,
        expression=expression,
        genes=genes,
        obs_names=obs_names,
        spatial=spatial_xy,
        truth_codes=truth_codes.astype(np.int64),
        truth_names=truth_names.tolist(),
        coarse_truth=coarse,
    )


def load_dataset(name: str) -> ExpressionDataset:
    specification = DATASETS[name]
    if specification["kind"] == "h5ad":
        return _read_h5ad_dataset(name, specification)
    return _read_visium_dataset(name, specification)


def _deduplicate_genes(data: ExpressionDataset) -> ExpressionDataset:
    _, first = np.unique(data.genes.astype(str), return_index=True)
    first = np.sort(first)
    if len(first) == len(data.genes):
        return data
    data.expression = data.expression[:, first]
    data.genes = data.genes[first]
    return data


def _normalize_log(expression: Any) -> Any:
    if sparse.issparse(expression):
        matrix = expression.tocsr().astype(np.float32)
        library = np.asarray(matrix.sum(axis=1)).reshape(-1)
        matrix = sparse.diags(1e4 / np.maximum(library, 1.0)) @ matrix
        matrix = matrix.tocsr().astype(np.float32)
        matrix.data = np.log1p(matrix.data)
        return matrix
    matrix = np.asarray(expression, dtype=np.float32)
    library = np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
    return np.log1p(matrix / library * 1e4).astype(np.float32)


def _load_predictions(data: ExpressionDataset, path: Path) -> np.ndarray:
    table = pd.read_csv(path, dtype={"spot": str})
    if not {"spot", "hgb_st_cluster"}.issubset(table.columns):
        raise ValueError(f"Unexpected prediction columns in {path}")
    aligned = table.set_index("spot").reindex(data.obs_names)
    if aligned["hgb_st_cluster"].isna().any():
        raise ValueError(f"Predictions in {path} do not cover every dataset spot")
    return aligned["hgb_st_cluster"].to_numpy(dtype=np.int64)


def _cluster_annotation_map(
    truth: np.ndarray, prediction: np.ndarray, truth_names: list[str]
) -> dict[int, str]:
    true_values = np.unique(truth)
    pred_values = np.unique(prediction)
    table = np.zeros((len(true_values), len(pred_values)), dtype=np.int64)
    for i, true_value in enumerate(true_values):
        for j, pred_value in enumerate(pred_values):
            table[i, j] = int(np.sum((truth == true_value) & (prediction == pred_value)))
    rows, columns = linear_sum_assignment(-table)
    result: dict[int, str] = {}
    for row, column in zip(rows, columns):
        true_code = int(true_values[row])
        name = truth_names[true_code] if true_code < len(truth_names) else str(true_code)
        result[int(pred_values[column])] = str(name)
    for value in pred_values:
        result.setdefault(int(value), f"unmatched_{value}")
    return result


def _mean_var_pct(matrix: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if sparse.issparse(matrix):
        mean = np.asarray(matrix.mean(axis=0)).reshape(-1)
        second = np.asarray(matrix.power(2).mean(axis=0)).reshape(-1)
        pct = np.asarray((matrix > 0).mean(axis=0)).reshape(-1)
    else:
        values = np.asarray(matrix, dtype=np.float64)
        mean = values.mean(axis=0)
        second = np.square(values).mean(axis=0)
        pct = np.mean(values > 0, axis=0)
    variance = np.maximum(second - mean * mean, 0.0)
    return mean, variance, pct


def differential_markers(
    expression: Any,
    genes: np.ndarray,
    prediction: np.ndarray,
    annotation_map: dict[int, str],
    keep_per_cluster: int = 200,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for cluster in sorted(np.unique(prediction)):
        inside = prediction == cluster
        outside = ~inside
        n_in = int(np.sum(inside))
        n_out = int(np.sum(outside))
        mean_in, var_in, pct_in = _mean_var_pct(expression[inside])
        mean_out, var_out, pct_out = _mean_var_pct(expression[outside])
        first = var_in / max(n_in, 1)
        second = var_out / max(n_out, 1)
        standard_error = np.sqrt(np.maximum(first + second, 1e-16))
        statistic = (mean_in - mean_out) / standard_error
        denominator = (
            np.square(first) / max(n_in - 1, 1)
            + np.square(second) / max(n_out - 1, 1)
        )
        degrees = np.square(first + second) / np.maximum(denominator, 1e-16)
        p_value = 2.0 * t.sf(np.abs(statistic), df=np.maximum(degrees, 1.0))
        p_value = np.nan_to_num(p_value, nan=1.0, posinf=1.0, neginf=1.0)
        padj = multipletests(p_value, method="fdr_bh")[1]
        frame = pd.DataFrame(
            {
                "cluster": int(cluster),
                "mapped_annotation": annotation_map[int(cluster)],
                "gene": genes,
                "n_in": n_in,
                "n_out": n_out,
                "mean_in": mean_in,
                "mean_out": mean_out,
                "avg_log2FC": (mean_in - mean_out) / np.log(2.0),
                "pct_in": pct_in,
                "pct_out": pct_out,
                "welch_t": statistic,
                "p_value": p_value,
                "p_adjust_bh": padj,
            }
        )
        frame["marker_pass"] = (
            (frame["p_adjust_bh"] < 0.05)
            & (frame["avg_log2FC"] > 0.25)
            & (frame["pct_in"] >= 0.10)
            & ((frame["pct_in"] - frame["pct_out"]) >= 0.05)
        )
        frame = frame.sort_values(
            ["marker_pass", "p_adjust_bh", "avg_log2FC"],
            ascending=[False, True, False],
        ).head(int(keep_per_cluster))
        frame.insert(2, "marker_rank", np.arange(1, len(frame) + 1))
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def _spatial_graph(spatial_xy: np.ndarray, n_neighbors: int) -> sparse.csr_matrix:
    k = max(1, min(int(n_neighbors), len(spatial_xy) - 1))
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(spatial_xy).kneighbors(
        spatial_xy, return_distance=False
    )[:, 1:]
    row = np.repeat(np.arange(len(spatial_xy)), k)
    col = neighbours.reshape(-1)
    graph = sparse.coo_matrix(
        (np.ones(len(row), dtype=np.float64), (row, col)),
        shape=(len(spatial_xy), len(spatial_xy)),
    ).tocsr()
    graph = graph.maximum(graph.T)
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data[:] = 1.0
    return graph


def moran_svg(
    expression: Any,
    genes: np.ndarray,
    spatial_xy: np.ndarray,
    n_neighbors: int,
    chunk_size: int = 256,
) -> pd.DataFrame:
    graph = _spatial_graph(spatial_xy, n_neighbors)
    n_spots = graph.shape[0]
    s0 = float(graph.sum())
    combined = graph + graph.T
    s1 = 0.5 * float(np.sum(np.square(combined.data)))
    row_sum = np.asarray(graph.sum(axis=1)).reshape(-1)
    col_sum = np.asarray(graph.sum(axis=0)).reshape(-1)
    s2 = float(np.sum(np.square(row_sum + col_sum)))
    expected = -1.0 / max(n_spots - 1, 1)
    variance = (
        (n_spots * n_spots * s1 - n_spots * s2 + 3.0 * s0 * s0)
        / max((n_spots * n_spots - 1.0) * s0 * s0, 1e-16)
        - expected * expected
    )
    variance = max(variance, 1e-16)

    values = np.full(len(genes), np.nan, dtype=np.float64)
    for start in range(0, len(genes), int(chunk_size)):
        stop = min(len(genes), start + int(chunk_size))
        block = expression[:, start:stop]
        if sparse.issparse(block):
            block = block.toarray()
        block = np.asarray(block, dtype=np.float64)
        centered = block - block.mean(axis=0, keepdims=True)
        denominator = np.sum(np.square(centered), axis=0)
        numerator = np.sum(centered * (graph @ centered), axis=0)
        valid = denominator > 1e-12
        local = np.full(stop - start, np.nan, dtype=np.float64)
        local[valid] = (n_spots / s0) * numerator[valid] / denominator[valid]
        values[start:stop] = local
    z_score = (values - expected) / math.sqrt(variance)
    p_value = norm.sf(z_score)
    p_value = np.where(np.isfinite(p_value), p_value, 1.0)
    padj = multipletests(p_value, method="fdr_bh")[1]
    frame = pd.DataFrame(
        {
            "gene": genes,
            "morans_I": values,
            "expected_I": expected,
            "normal_z": z_score,
            "p_value_upper": p_value,
            "p_adjust_bh": padj,
        }
    )
    frame["svg_pass"] = (
        np.isfinite(frame["morans_I"])
        & (frame["morans_I"] > 0.10)
        & (frame["p_adjust_bh"] < 0.05)
    )
    return frame.sort_values(["svg_pass", "morans_I"], ascending=[False, False])


def _cluster_means(
    expression: Any, prediction: np.ndarray, genes: np.ndarray, selected: list[str]
) -> tuple[np.ndarray, list[str], list[int]]:
    gene_lookup = {str(gene): index for index, gene in enumerate(genes)}
    retained = [gene for gene in selected if gene in gene_lookup]
    indices = [gene_lookup[gene] for gene in retained]
    clusters = sorted(int(value) for value in np.unique(prediction))
    result = np.zeros((len(retained), len(clusters)), dtype=np.float64)
    for column, cluster in enumerate(clusters):
        block = expression[prediction == cluster][:, indices]
        if sparse.issparse(block):
            result[:, column] = np.asarray(block.mean(axis=0)).reshape(-1)
        else:
            result[:, column] = np.asarray(block).mean(axis=0)
    return result, retained, clusters


def _zscore_rows(values: np.ndarray) -> np.ndarray:
    mean = values.mean(axis=1, keepdims=True)
    standard = values.std(axis=1, keepdims=True)
    return (values - mean) / np.maximum(standard, 1e-8)


def plot_marker_heatmap(
    dataset_name: str,
    expression: Any,
    genes: np.ndarray,
    prediction: np.ndarray,
    annotation_map: dict[int, str],
    markers: pd.DataFrame,
    output: Path,
) -> None:
    selected: list[str] = []
    for cluster in sorted(np.unique(prediction)):
        candidates = markers[
            (markers["cluster"] == cluster) & markers["marker_svg_pass"]
        ].sort_values(["p_adjust_bh_marker", "morans_I"])
        if len(candidates) < 2:
            candidates = markers[
                (markers["cluster"] == cluster) & markers["marker_pass"]
            ].sort_values(["p_adjust_bh_marker", "avg_log2FC"])
        selected.extend(candidates["gene"].head(2).astype(str).tolist())
    selected = list(dict.fromkeys(selected))
    if not selected:
        return
    values, retained, clusters = _cluster_means(
        expression, prediction, genes, selected
    )
    labels = [f"C{cluster}: {annotation_map[cluster]}" for cluster in clusters]
    height = max(4.5, 0.22 * len(retained) + 1.8)
    width = max(8.0, 0.58 * len(clusters) + 3.0)
    figure, axis = plt.subplots(figsize=(width, height))
    sns.heatmap(
        _zscore_rows(values),
        cmap="vlag",
        center=0,
        xticklabels=labels,
        yticklabels=retained,
        linewidths=0.2,
        linecolor="white",
        cbar_kws={"label": "cluster-mean expression z-score"},
        ax=axis,
    )
    axis.set_title(f"{dataset_name.replace('_', ' ')}: Moran-supported domain markers")
    axis.set_xlabel("HGB-ST cluster (annotation-aligned name for interpretation)")
    axis.set_ylabel("Gene")
    axis.tick_params(axis="x", rotation=60)
    figure.tight_layout()
    figure.savefig(output / "marker_svg_heatmap.png", dpi=300, bbox_inches="tight")
    figure.savefig(output / "marker_svg_heatmap.pdf", bbox_inches="tight")
    plt.close(figure)


def plot_curated_marker_heatmap(
    dataset_name: str,
    expression: Any,
    genes: np.ndarray,
    prediction: np.ndarray,
    annotation_map: dict[int, str],
    output: Path,
) -> pd.DataFrame:
    panels = CURATED_MARKERS[dataset_name]
    ordered_genes: list[str] = []
    programs: dict[str, str] = {}
    for program, marker_list in panels.items():
        for marker in marker_list:
            ordered_genes.append(marker)
            programs[marker] = program
    values, retained, clusters = _cluster_means(
        expression, prediction, genes, ordered_genes
    )
    if not retained:
        return pd.DataFrame()
    labels = [f"C{cluster}: {annotation_map[cluster]}" for cluster in clusters]
    records: list[dict[str, Any]] = []
    for row, gene in enumerate(retained):
        for column, cluster in enumerate(clusters):
            records.append(
                {
                    "program": programs[gene],
                    "gene": gene,
                    "cluster": cluster,
                    "mapped_annotation": annotation_map[cluster],
                    "mean_log_expression": float(values[row, column]),
                }
            )
    height = max(5.0, 0.22 * len(retained) + 2.0)
    width = max(8.0, 0.58 * len(clusters) + 3.0)
    figure, axis = plt.subplots(figsize=(width, height))
    sns.heatmap(
        _zscore_rows(values),
        cmap="rocket_r",
        xticklabels=labels,
        yticklabels=[f"{programs[gene]} | {gene}" for gene in retained],
        linewidths=0.15,
        linecolor="white",
        cbar_kws={"label": "cluster-mean expression z-score"},
        ax=axis,
    )
    axis.set_title(f"{dataset_name.replace('_', ' ')}: established marker programmes")
    axis.set_xlabel("HGB-ST cluster")
    axis.set_ylabel("Marker programme and gene")
    axis.tick_params(axis="x", rotation=60)
    figure.tight_layout()
    figure.savefig(output / "curated_marker_programs.png", dpi=300, bbox_inches="tight")
    figure.savefig(output / "curated_marker_programs.pdf", bbox_inches="tight")
    plt.close(figure)

    if len(clusters) > 20:
        z_values = _zscore_rows(values)
        program_order = list(panels)
        program_rows = []
        retained_array = np.asarray(retained).astype(str)
        for program in program_order:
            selected_rows = np.asarray(
                [programs[gene] == program for gene in retained_array], dtype=bool
            )
            if np.any(selected_rows):
                program_rows.append(np.mean(z_values[selected_rows], axis=0))
        compact = np.asarray(program_rows, dtype=float)
        compact_height = max(4.8, 0.48 * len(program_order) + 1.8)
        compact_width = max(12.0, 0.32 * len(clusters) + 3.0)
        compact_figure, compact_axis = plt.subplots(
            figsize=(compact_width, compact_height)
        )
        sns.heatmap(
            compact,
            cmap="vlag",
            center=0,
            xticklabels=labels,
            yticklabels=program_order,
            linewidths=0.12,
            linecolor="white",
            cbar_kws={"label": "mean marker-gene z-score"},
            ax=compact_axis,
        )
        compact_axis.set_title(
            f"{dataset_name.replace('_', ' ')}: marker-programme summary"
        )
        compact_axis.set_xlabel("HGB-ST cluster")
        compact_axis.set_ylabel("Established marker programme")
        compact_axis.tick_params(axis="x", rotation=70, labelsize=6)
        compact_figure.tight_layout()
        compact_figure.savefig(
            output / "curated_program_summary.png", dpi=300, bbox_inches="tight"
        )
        compact_figure.savefig(
            output / "curated_program_summary.pdf", bbox_inches="tight"
        )
        plt.close(compact_figure)
    return pd.DataFrame(records)


def plot_spatial_marker_examples(
    dataset_name: str,
    expression: Any,
    genes: np.ndarray,
    spatial_xy: np.ndarray,
    markers: pd.DataFrame,
    output: Path,
) -> None:
    candidates = (
        markers[markers["marker_svg_pass"]]
        .sort_values(["cluster", "p_adjust_bh_marker", "morans_I"], ascending=[True, True, False])
        .groupby("cluster", as_index=False)
        .head(1)
        .head(6)
    )
    if candidates.empty:
        return
    lookup = {str(gene): index for index, gene in enumerate(genes)}
    figure, axes = plt.subplots(2, 3, figsize=(11.5, 7.2))
    axes = axes.reshape(-1)
    is_hbc = dataset_name.replace("_", " ") == "Human Breast Cancer"
    for axis, (_, row) in zip(axes, candidates.iterrows()):
        gene = str(row["gene"])
        values = expression[:, lookup[gene]]
        if sparse.issparse(values):
            values = values.toarray().reshape(-1)
        else:
            values = np.asarray(values).reshape(-1)
        plot = axis.scatter(
            spatial_xy[:, 0],
            spatial_xy[:, 1],
            c=values,
            cmap="viridis" if is_hbc else "magma",
            s=6,
            linewidths=0,
            rasterized=True,
        )
        # Figure S1(c) shows gene-only panel titles; metrics remain in the tables.
        if is_hbc:
            axis.set_title(gene)
        else:
            axis.set_title(
                f"{gene} | C{int(row['cluster'])}\n"
                f"I={row['morans_I']:.2f}, log2FC={row['avg_log2FC']:.2f}"
            )
        axis.set_aspect("equal")
        axis.invert_yaxis()
        axis.axis("off")
        if is_hbc:
            colorbar = figure.colorbar(
                plot, ax=axis, fraction=0.030, pad=0.02, shrink=0.80, aspect=22
            )
            colorbar.ax.tick_params(labelsize=9, length=2, width=0.5, pad=2)
            ticks = np.linspace(float(np.min(values)), float(np.max(values)), 3)
            colorbar.set_ticks(ticks, labels=[f"{value:.1f}" for value in ticks])
            colorbar.outline.set_linewidth(0.5)
        else:
            figure.colorbar(plot, ax=axis, fraction=0.045, pad=0.02)
    for axis in axes[len(candidates) :]:
        axis.axis("off")
    figure.suptitle(f"{dataset_name.replace('_', ' ')}: spatial expression of validated markers")
    figure.tight_layout()
    figure.savefig(output / "spatial_marker_examples.png", dpi=300, bbox_inches="tight")
    figure.savefig(
        output / "spatial_marker_examples.pdf", bbox_inches="tight",
        dpi=300 if is_hbc else None,
    )
    plt.close(figure)


def query_gprofiler(
    organism: str,
    marker_table: pd.DataFrame,
    background: list[str],
    annotation_map: dict[int, str],
    output: Path,
) -> pd.DataFrame:
    queries: dict[str, list[str]] = {}
    for cluster in sorted(marker_table["cluster"].unique()):
        selected = marker_table[
            (marker_table["cluster"] == cluster) & marker_table["marker_pass"]
        ].sort_values(["p_adjust_bh_marker", "avg_log2FC"], ascending=[True, False])
        genes = selected["gene"].astype(str).head(100).tolist()
        if len(genes) >= 5:
            queries[f"C{int(cluster)}__{annotation_map[int(cluster)]}"] = genes
    if not queries:
        return pd.DataFrame()
    payload = {
        "organism": organism,
        "query": queries,
        "sources": ["GO:BP", "REAC", "KEGG"],
        "user_threshold": 0.05,
        "significance_threshold_method": "fdr",
        "domain_scope": "custom",
        "background": background,
        "no_evidences": True,
    }
    request_record = {
        "endpoint": "https://biit.cs.ut.ee/gprofiler/api/gost/profile/",
        "payload": payload,
        "requested_at_unix": time.time(),
    }
    (output / "gprofiler_request.json").write_text(
        json.dumps(request_record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    session = requests.Session()
    # The desktop environment may expose a non-routable shell proxy.  The
    # public g:Profiler endpoint is queried directly so connection failures are
    # bounded by the explicit connect timeout rather than hanging for minutes.
    session.trust_env = False
    response = session.post(
        request_record["endpoint"],
        json=payload,
        headers={"User-Agent": "HGB-ST-publication-validation/1.0"},
        timeout=(15, 180),
    )
    response.raise_for_status()
    body = response.json()
    (output / "gprofiler_response.json").write_text(
        json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    result = pd.DataFrame(body.get("result", []))
    if result.empty:
        return result
    if "query" in result.columns:
        result["query"] = result["query"].apply(
            lambda value: ";".join(value) if isinstance(value, list) else str(value)
        )
    return result


def plot_pathways(pathways: pd.DataFrame, output: Path, dataset_name: str) -> None:
    if pathways.empty:
        return
    selected = (
        pathways.sort_values(["query", "p_value"])
        .groupby("query", as_index=False)
        .head(2)
        .copy()
    )
    selected["minus_log10_fdr"] = -np.log10(
        np.maximum(selected["p_value"].astype(float), 1e-300)
    )
    selected["label"] = selected["query"].astype(str) + " | " + selected["name"].astype(str)
    selected = selected.sort_values("minus_log10_fdr", ascending=True)
    height = max(5.0, 0.32 * len(selected) + 1.8)
    figure, axis = plt.subplots(figsize=(11.0, height))
    source_palette = {"GO:BP": "#0072B2", "REAC": "#009E73", "KEGG": "#D55E00"}
    for source, frame in selected.groupby("source"):
        axis.scatter(
            frame["minus_log10_fdr"],
            frame["label"],
            s=25 + 12 * frame["intersection_size"].astype(float),
            color=source_palette.get(str(source), "#7A7A7A"),
            alpha=0.82,
            edgecolors="white",
            linewidths=0.4,
            label=source,
        )
    axis.set_xlabel("$-\\log_{10}$(g:Profiler FDR)")
    axis.set_ylabel("HGB-ST cluster and enriched term")
    axis.set_title(f"{dataset_name.replace('_', ' ')}: functional enrichment of domain markers")
    axis.legend(title="Source", frameon=False)
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "pathway_enrichment_dotplot.png", dpi=300, bbox_inches="tight")
    figure.savefig(output / "pathway_enrichment_dotplot.pdf", bbox_inches="tight")
    plt.close(figure)


def analyse_dataset(
    dataset_name: str, output: Path, skip_enrichment: bool
) -> dict[str, Any]:
    destination = output / dataset_name
    destination.mkdir(parents=True, exist_ok=True)
    data = _deduplicate_genes(load_dataset(dataset_name))
    prediction = _load_predictions(data, Path(DATASETS[dataset_name]["prediction"]))
    annotation_map = _cluster_annotation_map(
        data.truth_codes, prediction, data.truth_names
    )
    expression = _normalize_log(data.expression)
    marker_table = differential_markers(
        expression, data.genes, prediction, annotation_map
    )
    svg_table = moran_svg(
        expression,
        data.genes,
        data.spatial,
        int(DATASETS[dataset_name]["spatial_neighbors"]),
    )
    marker_table = marker_table.merge(
        svg_table.rename(columns={"p_adjust_bh": "p_adjust_bh_svg"}),
        on="gene",
        how="left",
    ).rename(columns={"p_adjust_bh_x": "p_adjust_bh_marker"})
    if "p_adjust_bh" in marker_table.columns:
        marker_table = marker_table.rename(columns={"p_adjust_bh": "p_adjust_bh_marker"})
    marker_table["marker_svg_pass"] = (
        marker_table["marker_pass"] & marker_table["svg_pass"].fillna(False)
    )
    marker_table.to_csv(destination / "domain_markers_top200.csv", index=False)
    svg_table.to_csv(destination / "spatially_variable_genes_morans_i.csv", index=False)
    pd.DataFrame(
        [
            {
                "cluster": cluster,
                "mapped_annotation": annotation,
                "mapping_role": "post-inference interpretation only",
            }
            for cluster, annotation in sorted(annotation_map.items())
        ]
    ).to_csv(destination / "cluster_annotation_mapping.csv", index=False)

    plot_marker_heatmap(
        dataset_name,
        expression,
        data.genes,
        prediction,
        annotation_map,
        marker_table,
        destination,
    )
    curated = plot_curated_marker_heatmap(
        dataset_name,
        expression,
        data.genes,
        prediction,
        annotation_map,
        destination,
    )
    curated.to_csv(destination / "curated_marker_program_scores.csv", index=False)
    plot_spatial_marker_examples(
        dataset_name,
        expression,
        data.genes,
        data.spatial,
        marker_table,
        destination,
    )

    pathways = pd.DataFrame()
    enrichment_error = ""
    if not skip_enrichment:
        try:
            pathways = query_gprofiler(
                str(DATASETS[dataset_name]["organism"]),
                marker_table,
                data.genes.astype(str).tolist(),
                annotation_map,
                destination,
            )
            pathways.to_csv(destination / "pathway_enrichment_gprofiler.csv", index=False)
            plot_pathways(pathways, destination, dataset_name)
        except Exception as error:  # network failures are recorded, never hidden
            enrichment_error = f"{type(error).__name__}: {error}"
            (destination / "gprofiler_error.txt").write_text(
                enrichment_error + "\n", encoding="utf-8"
            )

    marker_pass = marker_table[marker_table["marker_pass"]]
    marker_svg = marker_table[marker_table["marker_svg_pass"]]
    summary = {
        "dataset": dataset_name,
        "n_spots": int(len(data.obs_names)),
        "n_assayed_genes": int(len(data.genes)),
        "n_predicted_domains": int(len(np.unique(prediction))),
        "n_marker_rows_passing": int(len(marker_pass)),
        "n_unique_marker_genes_passing": int(marker_pass["gene"].nunique()),
        "n_svg_genes_passing": int(svg_table["svg_pass"].sum()),
        "n_marker_svg_rows": int(len(marker_svg)),
        "n_unique_marker_svg_genes": int(marker_svg["gene"].nunique()),
        "marker_rows_with_svg_support_fraction": float(
            len(marker_svg) / max(len(marker_pass), 1)
        ),
        "n_significant_pathway_terms": int(len(pathways)),
        "n_domains_with_pathway_terms": int(pathways["query"].nunique())
        if not pathways.empty and "query" in pathways
        else 0,
        "gprofiler_error": enrichment_error,
        "marker_definition": (
            "Welch BH<0.05, avg_log2FC>0.25, pct_in>=0.10, "
            "pct_in-pct_out>=0.05"
        ),
        "svg_definition": "Moran I>0.10 and normal-approximation BH<0.05",
    }
    (destination / "biological_validation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        dataset_name,
        f"markers={summary['n_unique_marker_genes_passing']}",
        f"SVGs={summary['n_svg_genes_passing']}",
        f"marker-SVG={summary['n_unique_marker_svg_genes']}",
        f"pathways={summary['n_significant_pathway_terms']}",
        flush=True,
    )
    return summary


def write_report(summaries: pd.DataFrame, output: Path) -> None:
    lines = [
        "# HGB-ST marker, SVG and pathway validation",
        "",
        "This analysis uses the saved GWEP-before-round-1 HGB-ST domains. "
        "Cluster names are assigned after inference by Hungarian overlap with the "
        "reference annotation and are used only for readable interpretation.",
        "",
        "Differential markers were computed with Welch tests on library-size "
        "normalized log expression, followed by Benjamini--Hochberg correction. "
        "SVGs were evaluated by Moran's I on a symmetric spatial KNN graph with "
        "a normal-approximation upper-tail test and genome-wide BH correction.",
        "",
        "| Dataset | Spots | Genes | Domains | Marker genes | SVGs | Marker-SVG genes | Pathway terms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, row in summaries.iterrows():
        lines.append(
            f"| {row['dataset']} | {int(row['n_spots'])} | "
            f"{int(row['n_assayed_genes'])} | {int(row['n_predicted_domains'])} | "
            f"{int(row['n_unique_marker_genes_passing'])} | "
            f"{int(row['n_svg_genes_passing'])} | "
            f"{int(row['n_unique_marker_svg_genes'])} | "
            f"{int(row['n_significant_pathway_terms'])} |"
        )
    lines.extend(
        [
            "",
            "## Interpretation limits",
            "",
            "Marker and pathway analyses characterize the predicted domains but do "
            "not constitute an independent clinical validation. Spatial-domain "
            "annotations are used for post-hoc naming only. The custom-background "
            "g:Profiler request and complete response are retained per dataset.",
        ]
    )
    (output / "BIOLOGICAL_VALIDATION_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def enrich_existing_dataset(dataset_name: str, output: Path) -> dict[str, Any]:
    """Run g:Profiler without recomputing marker and Moran statistics."""
    destination = output / dataset_name
    marker_path = destination / "domain_markers_top200.csv"
    mapping_path = destination / "cluster_annotation_mapping.csv"
    summary_path = destination / "biological_validation_summary.json"
    for required in (marker_path, mapping_path, summary_path):
        if not required.exists():
            raise FileNotFoundError(
                f"Run biological_validation.py locally before --enrichment-only: {required}"
            )
    data = _deduplicate_genes(load_dataset(dataset_name))
    markers = pd.read_csv(marker_path)
    mapping_frame = pd.read_csv(mapping_path)
    annotation_map = {
        int(row.cluster): str(row.mapped_annotation)
        for row in mapping_frame.itertuples(index=False)
    }
    pathways = query_gprofiler(
        str(DATASETS[dataset_name]["organism"]),
        markers,
        data.genes.astype(str).tolist(),
        annotation_map,
        destination,
    )
    pathways.to_csv(destination / "pathway_enrichment_gprofiler.csv", index=False)
    plot_pathways(pathways, destination, dataset_name)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["n_significant_pathway_terms"] = int(len(pathways))
    summary["n_domains_with_pathway_terms"] = (
        int(pathways["query"].nunique())
        if not pathways.empty and "query" in pathways
        else 0
    )
    summary["gprofiler_error"] = ""
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        dataset_name,
        f"pathways={summary['n_significant_pathway_terms']}",
        f"domains={summary['n_domains_with_pathway_terms']}",
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", choices=sorted(DATASETS), default=list(DATASETS)
    )
    parser.add_argument(
        "--output", type=Path, default=OUTPUT_ROOT / "biological_validation"
    )
    parser.add_argument("--skip-enrichment", action="store_true")
    parser.add_argument(
        "--enrichment-only",
        action="store_true",
        help="reuse existing marker/SVG tables and only query g:Profiler",
    )
    return parser.parse_args()


def main() -> None:
    _style()
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.enrichment_only:
        summaries = [
            enrich_existing_dataset(name, args.output) for name in args.datasets
        ]
    else:
        summaries = [
            analyse_dataset(name, args.output, args.skip_enrichment)
            for name in args.datasets
        ]
    frame = pd.DataFrame(summaries)
    frame.to_csv(args.output / "biological_validation_summary.csv", index=False)
    write_report(frame, args.output)


if __name__ == "__main__":
    main()

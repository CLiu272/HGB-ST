"""Shared data, metric, and output helpers for the DLPFC benchmark."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import NearestNeighbors

from HGB_ST.preprocessing import load_spatial_data, preprocess_data


DLPFC_SLICES = (
    "151507",
    "151508",
    "151509",
    "151510",
    "151669",
    "151670",
    "151671",
    "151672",
    "151673",
    "151674",
    "151675",
    "151676",
)

DEFAULT_DATA_ROOT = Path(
    "E:/研究数据/单细胞-空转源码/Spatial-MGCN-master/"
    "Spatial-MGCN-master/generate_data/DLPFC"
)


@dataclass
class BenchmarkData:
    slice_id: str
    expression: np.ndarray
    pca: np.ndarray
    spatial: np.ndarray
    spatial_scaled: np.ndarray
    truth: np.ndarray
    obs_names: np.ndarray
    n_clusters: int


def load_dlpfc(slice_id: str, data_root: Path = DEFAULT_DATA_ROOT) -> BenchmarkData:
    path = data_root / slice_id / "Spatial_MGCN.h5ad"
    raw = load_spatial_data(path, label_key="ground")
    processed = preprocess_data(
        raw,
        n_components=50,
        spatial_neighbors=6,
        diffusion_steps=0,
        normalize_counts="auto",
        max_input_genes=3000,
        spatial_gene_fraction=0.0,
        pca_whiten_power=1.0,
        seed=0,
    )
    if processed.labels is None:
        raise ValueError(f"No ground labels found for DLPFC {slice_id}")
    truth = np.asarray(processed.labels, dtype=np.int64)
    if np.any(truth < 0):
        raise ValueError(f"Missing ground labels found for DLPFC {slice_id}")
    return BenchmarkData(
        slice_id=slice_id,
        expression=np.asarray(processed.expression, dtype=np.float32),
        pca=np.asarray(processed.pca_features, dtype=np.float32),
        spatial=np.asarray(processed.spatial, dtype=np.float32),
        spatial_scaled=np.asarray(processed.spatial_scaled, dtype=np.float32),
        truth=truth,
        obs_names=np.asarray(processed.obs_names).astype(str),
        n_clusters=int(np.unique(truth).size),
    )


def spatial_coherence(labels: np.ndarray, spatial: np.ndarray, n_neighbors: int = 6) -> float:
    n_neighbors = min(max(1, int(n_neighbors)), len(labels) - 1)
    indices = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(spatial).kneighbors(
        return_distance=False
    )[:, 1:]
    return float(np.mean(labels[:, None] == labels[indices]))


def metric_row(
    method: str,
    data: BenchmarkData,
    prediction: np.ndarray,
    runtime_seconds: float,
    seed: int,
    **metadata: object,
) -> dict[str, object]:
    prediction = np.asarray(prediction).reshape(-1)
    if len(prediction) != len(data.truth):
        raise ValueError(
            f"{method}/{data.slice_id}: {len(prediction)} predictions for "
            f"{len(data.truth)} spots"
        )
    row: dict[str, object] = {
        "method": method,
        "dataset": data.slice_id,
        "seed": int(seed),
        "n_spots": int(len(prediction)),
        "target_k": int(data.n_clusters),
        "predicted_k": int(np.unique(prediction).size),
        "ARI": float(adjusted_rand_score(data.truth, prediction)),
        "NMI": float(normalized_mutual_info_score(data.truth, prediction)),
        "AMI": float(adjusted_mutual_info_score(data.truth, prediction)),
        "spatial_coherence": spatial_coherence(prediction, data.spatial_scaled),
        "runtime_seconds": float(runtime_seconds),
    }
    row.update(metadata)
    return row


def save_run(
    output_dir: Path,
    method: str,
    data: BenchmarkData,
    prediction: np.ndarray,
    row: dict[str, object],
) -> None:
    run_dir = output_dir / "predictions" / method
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "spot": data.obs_names,
            "ground": data.truth,
            "prediction": np.asarray(prediction).reshape(-1),
        }
    ).to_csv(run_dir / f"{data.slice_id}.csv", index=False)
    with (run_dir / f"{data.slice_id}.json").open("w", encoding="utf-8") as handle:
        json.dump(row, handle, ensure_ascii=False, indent=2)


def run_method(
    method: str,
    data: BenchmarkData,
    seed: int,
    output_dir: Path,
    function: Callable[[BenchmarkData, int], tuple[np.ndarray, dict[str, object]]],
) -> dict[str, object]:
    started = time.perf_counter()
    prediction, metadata = function(data, seed)
    elapsed = time.perf_counter() - started
    row = metric_row(method, data, prediction, elapsed, seed, **metadata)
    save_run(output_dir, method, data, prediction, row)
    return row


def write_summary(output_dir: Path, rows: Iterable[dict[str, object]], name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(list(rows))
    table.to_csv(output_dir / f"{name}_runs.csv", index=False)
    if table.empty:
        return
    numeric = ["ARI", "NMI", "AMI", "spatial_coherence", "runtime_seconds"]
    summary = (
        table.groupby("method", sort=False)[numeric]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    summary.columns = [
        column if isinstance(column, str) else "_".join(part for part in column if part)
        for column in summary.columns
    ]
    summary.to_csv(output_dir / f"{name}_summary.csv", index=False)


"""Shared loading, metrics, and output helpers for external ST datasets."""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[2]
FROZEN_ROOT = ROOT / "reproductions" / "HGB-ST_GWEP_before_round1_20260809_110100"
DEFAULT_MANIFEST = Path(__file__).with_name("manifest.yaml")
DATASET_NAMES = (
    "Human_Breast_Cancer",
    "MOSTA_E9.5_E1S1",
    "STARmap_visual_cortex",
    "Mouse_Brain_Anterior",
)


def _load_frozen_preprocessing():
    source = FROZEN_ROOT / "HGB_ST" / "preprocessing" / "preprocess.py"
    spec = importlib.util.spec_from_file_location("hgb_st_frozen_preprocess", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load frozen preprocessing from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_PREPROCESSING = _load_frozen_preprocessing()


@dataclass
class ExternalBenchmarkData:
    slice_id: str
    expression: np.ndarray
    pca: np.ndarray
    spatial: np.ndarray
    spatial_scaled: np.ndarray
    truth: np.ndarray
    label_names: tuple[str, ...]
    obs_names: np.ndarray
    n_clusters: int
    platform: str
    graphst_datatype: str
    source_path: Path


def load_manifest(path: Path = DEFAULT_MANIFEST) -> dict[str, dict[str, Any]]:
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {str(item["name"]): dict(item) for item in content["datasets"]}


def load_external(
    dataset: str,
    manifest_path: Path = DEFAULT_MANIFEST,
) -> ExternalBenchmarkData:
    manifest = load_manifest(manifest_path)
    if dataset not in manifest:
        raise KeyError(f"Unknown external dataset {dataset!r}")
    entry = manifest[dataset]
    source = Path(entry["path"])
    raw = _PREPROCESSING.load_spatial_data(source, label_key=str(entry["label_key"]))
    processed = _PREPROCESSING.preprocess_data(
        raw,
        n_components=50,
        spatial_neighbors=6,
        diffusion_steps=0,
        normalize_counts="auto",
        max_input_genes=3000,
        seed=0,
    )
    if processed.labels is None:
        raise ValueError(f"No labels found for {dataset}")
    truth = np.asarray(processed.labels, dtype=np.int64)
    if np.any(truth < 0):
        raise ValueError(f"Missing labels found for {dataset}")
    if np.unique(truth).size < 2:
        raise ValueError(f"Only one truth class found for {dataset}")
    label_names = tuple(str(value) for value in (raw.label_names or ()))
    if len(label_names) != int(np.unique(truth).size):
        label_names = tuple(f"Class {value}" for value in np.unique(truth))
    return ExternalBenchmarkData(
        slice_id=dataset,
        expression=np.asarray(processed.expression, dtype=np.float32),
        pca=np.asarray(processed.pca_features, dtype=np.float32),
        spatial=np.asarray(processed.spatial, dtype=np.float32),
        spatial_scaled=np.asarray(processed.spatial_scaled, dtype=np.float32),
        truth=truth,
        label_names=label_names,
        obs_names=np.asarray(processed.obs_names).astype(str),
        n_clusters=int(np.unique(truth).size),
        platform=str(entry["platform"]),
        graphst_datatype=str(entry["graphst_datatype"]),
        source_path=source,
    )


def spatial_coherence(labels: np.ndarray, spatial: np.ndarray, n_neighbors: int = 6) -> float:
    n_neighbors = min(max(1, int(n_neighbors)), len(labels) - 1)
    indices = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(spatial).kneighbors(
        return_distance=False
    )[:, 1:]
    return float(np.mean(labels[:, None] == labels[indices]))


def metric_row(
    method: str,
    data: ExternalBenchmarkData,
    prediction: np.ndarray,
    runtime_seconds: float,
    seed: int,
    **metadata: object,
) -> dict[str, object]:
    prediction = np.asarray(prediction).reshape(-1)
    if len(prediction) != len(data.truth):
        raise ValueError(
            f"{method}/{data.slice_id}: {len(prediction)} predictions for "
            f"{len(data.truth)} observations"
        )
    row: dict[str, object] = {
        "method": method,
        "dataset": data.slice_id,
        "platform": data.platform,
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
    data: ExternalBenchmarkData,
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
    (run_dir / f"{data.slice_id}.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def write_summary(output_dir: Path, rows: list[dict[str, object]], name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(output_dir / f"{name}_runs.csv", index=False)
    if table.empty:
        return
    numeric = ["ARI", "NMI", "AMI", "spatial_coherence", "runtime_seconds"]
    summary = table.groupby("method", sort=False)[numeric].agg(
        ["mean", "std", "min", "max"]
    ).reset_index()
    summary.columns = [
        column if isinstance(column, str) else "_".join(x for x in column if x)
        for column in summary.columns
    ]
    summary.to_csv(output_dir / f"{name}_summary.csv", index=False)

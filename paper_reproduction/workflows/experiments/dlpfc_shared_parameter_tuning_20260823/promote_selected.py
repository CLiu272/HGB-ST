"""Run and save the selected shared DLPFC configuration on all 12 sections."""

from __future__ import annotations

import contextlib
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
SOURCE_CONFIG = ROOT / "HGB-ST Bioinformatics/paper/latex/source_config.yaml"
OUTPUT = ROOT / "results/dlpfc_shared_parameter_tuning_20260823/final_shared_config"
DATA_ROOT = Path(
    "E:/研究数据/单细胞-空转源码/Spatial-MGCN-master/Spatial-MGCN-master/"
    "generate_data/DLPFC"
)
SLICES = (
    "151507", "151508", "151509", "151510",
    "151669", "151670", "151671", "151672",
    "151673", "151674", "151675", "151676",
)


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(value, handle, sort_keys=False, allow_unicode=True)


def selected_config() -> dict[str, Any]:
    config = read_yaml(SOURCE_CONFIG)
    config.setdefault("pipeline", {})["mode"] = "hierarchical_expression"
    config.setdefault("ball_representation", {}).update(
        {"mode": "mean", "input": "features"}
    )
    config.setdefault("preprocessing", {}).update(
        {"n_components": 40, "diffusion_steps": 2}
    )
    config.setdefault("clustering", {}).update(
        {
            "n_clusters": "auto",
            "seed": 0,
            "spatial_feature_weight": 0.0,
            "dec_iterations": 0,
            "potts_iterations": 0,
        }
    )
    config.setdefault("hierarchical_consensus", {}).update(
        {"enabled": True, "hierarchy_weight": 0.025}
    )
    config.setdefault("propagation", {})["diffusion_mode"] = "isotropic"
    config.setdefault("boundary", {})["mode"] = "entropy"
    config["seed"] = 42
    config["torch_num_threads"] = 1
    config.setdefault("visualization", {})["enabled"] = False
    return config


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    sys.path.insert(0, str(ROOT))
    from HGB_ST.train import run_pipeline

    config = selected_config()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_yaml(OUTPUT / "recommended_shared_config.yaml", config)
    rows: list[dict[str, Any]] = []
    for slice_id in SLICES:
        run_dir = OUTPUT / slice_id
        metrics_path = run_dir / "metrics.json"
        run_config = copy.deepcopy(config)
        run_config["data"] = {
            "path": str(DATA_ROOT / slice_id / "Spatial_MGCN.h5ad"),
            "label_key": "ground",
            "max_spots": None,
        }
        run_config["output_dir"] = str(run_dir)
        write_yaml(run_dir / "run_config.yaml", run_config)
        with (run_dir / "run.log").open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
            metrics = run_pipeline(run_config, save_outputs=True)
        row = {
            "method": "HGB-ST",
            "cohort": "DLPFC",
            "dataset": slice_id,
            "ARI": float(metrics["ARI"]),
            "NMI": float(metrics["NMI"]),
            "AMI": float(metrics["AMI"]),
            "macro_F1": float(metrics["macro_F1"]),
            "spatial_coherence": float(metrics["spatial_coherence"]),
            "runtime_seconds": float(metrics["runtime_seconds"]),
            "n_components": 40,
            "preprocessing_diffusion_steps": 2,
            "hierarchy_weight": float(metrics["hierarchy_weight"]),
            "spatial_feature_weight": float(metrics["spatial_feature_weight"]),
        }
        rows.append(row)
        write_csv(OUTPUT / "per_slice.csv", rows)
        print(
            f"{slice_id}: ARI={row['ARI']:.4f}, NMI={row['NMI']:.4f}",
            flush=True,
        )

    ari = np.asarray([row["ARI"] for row in rows], dtype=float)
    nmi = np.asarray([row["NMI"] for row in rows], dtype=float)
    summary = {
        "selection_protocol": {
            "development_slices": ["151507", "151509", "151669", "151671", "151673", "151675"],
            "heldout_validation_slices": ["151508", "151510", "151670", "151672", "151674", "151676"],
            "objective": "equal-weight macro mean of ARI and NMI",
            "shared_across_all_sections": True,
            "selected_parameters": {
                "preprocessing.n_components": 40,
                "preprocessing.diffusion_steps": 2,
            },
        },
        "n_sections": len(rows),
        "ARI_mean": float(ari.mean()),
        "ARI_std": float(ari.std(ddof=0)),
        "NMI_mean": float(nmi.mean()),
        "NMI_std": float(nmi.std(ddof=0)),
        "objective": float(0.5 * (ari.mean() + nmi.mean())),
    }
    with (OUTPUT / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

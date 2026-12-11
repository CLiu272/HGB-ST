"""Tune one shared HGB-ST configuration on the DLPFC development split.

The sweep keeps the current method definition fixed: direct granular-ball
means, expression-only clustering (no coordinate concatenation), and a single
closed-form hierarchical posterior fusion.  Ground-truth labels are used only
to determine the known number of domains and to score development trials.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
SOURCE_CONFIG = ROOT / "HGB-ST Bioinformatics/paper/latex/source_config.yaml"
OUTPUT = ROOT / "results/dlpfc_shared_parameter_tuning_20260823"
DATA_ROOT = Path(
    "E:/研究数据/单细胞-空转源码/Spatial-MGCN-master/Spatial-MGCN-master/"
    "generate_data/DLPFC"
)

# Alternating sections within each donor block give a balanced, fixed split.
DEVELOPMENT_SLICES = (
    "151507",
    "151509",
    "151669",
    "151671",
    "151673",
    "151675",
)
VALIDATION_SLICES = (
    "151508",
    "151510",
    "151670",
    "151672",
    "151674",
    "151676",
)


SCREEN_TRIALS: dict[str, dict[str, Any]] = {
    "baseline": {},
    # Expression representation.
    "whiten_075": {"preprocessing.pca_whiten_power": 0.75},
    "whiten_050": {"preprocessing.pca_whiten_power": 0.50},
    "pca_30": {"preprocessing.n_components": 30},
    "pca_40": {"preprocessing.n_components": 40},
    "pca_75": {"preprocessing.n_components": 75},
    "genes_2000": {"preprocessing.max_input_genes": 2000},
    "genes_4000": {"preprocessing.max_input_genes": 4000},
    # Spatial denoising before the expression-only representation is formed.
    "pre_diff_0": {"preprocessing.diffusion_steps": 0},
    "pre_diff_2": {"preprocessing.diffusion_steps": 2},
    "pre_diff_3": {"preprocessing.diffusion_steps": 3},
    "spatial_knn_4": {"preprocessing.spatial_neighbors": 4},
    "spatial_knn_8": {"preprocessing.spatial_neighbors": 8},
    "spatial_knn_10": {"preprocessing.spatial_neighbors": 10},
    # Granular hierarchy and fixed-weight hierarchical fusion.
    "balls_250_125_60": {"hierarchy.target_counts": [250, 125, 60]},
    "balls_400_200_100": {"hierarchy.target_counts": [400, 200, 100]},
    "ball_expr_000": {"hierarchy.expression_weight": 0.00},
    "ball_expr_060": {"hierarchy.expression_weight": 0.06},
    "lambda_000": {"hierarchical_consensus.hierarchy_weight": 0.00},
    "lambda_050": {"hierarchical_consensus.hierarchy_weight": 0.05},
    "lambda_100": {"hierarchical_consensus.hierarchy_weight": 0.10},
    # Spot posterior assignment and isotropic spatial diffusion.
    "prop_hard": {
        "propagation.n_candidates": 1,
        "propagation.diffusion_iterations": 0,
    },
    "prop_no_diffusion": {"propagation.diffusion_iterations": 0},
    "prop_diffusion_2": {"propagation.diffusion_iterations": 2},
    "prop_sharp": {
        "propagation.n_candidates": 3,
        "propagation.temperature": 0.15,
        "propagation.diffusion_iterations": 4,
        "propagation.restart_probability": 0.30,
    },
    "prop_smooth": {
        "propagation.n_candidates": 7,
        "propagation.temperature": 0.30,
        "propagation.diffusion_iterations": 8,
        "propagation.restart_probability": 0.40,
    },
}


REFINEMENT_TRIALS: dict[str, dict[str, Any]] = {
    "pca_35": {"preprocessing.n_components": 35},
    "pca_40": {"preprocessing.n_components": 40},
    "pca_45": {"preprocessing.n_components": 45},
    "pca40_diff2": {
        "preprocessing.n_components": 40,
        "preprocessing.diffusion_steps": 2,
    },
    "pca40_diff3": {
        "preprocessing.n_components": 40,
        "preprocessing.diffusion_steps": 3,
    },
    "pca40_ball_expr0": {
        "preprocessing.n_components": 40,
        "hierarchy.expression_weight": 0.0,
    },
    "pca40_knn8": {
        "preprocessing.n_components": 40,
        "preprocessing.spatial_neighbors": 8,
    },
    "pca40_diff3_ball_expr0": {
        "preprocessing.n_components": 40,
        "preprocessing.diffusion_steps": 3,
        "hierarchy.expression_weight": 0.0,
    },
    "pca40_diff3_knn8": {
        "preprocessing.n_components": 40,
        "preprocessing.diffusion_steps": 3,
        "preprocessing.spatial_neighbors": 8,
    },
    "pca40_ball_expr0_knn8": {
        "preprocessing.n_components": 40,
        "hierarchy.expression_weight": 0.0,
        "preprocessing.spatial_neighbors": 8,
    },
    "pca40_diff3_ball_expr0_knn8": {
        "preprocessing.n_components": 40,
        "preprocessing.diffusion_steps": 3,
        "hierarchy.expression_weight": 0.0,
        "preprocessing.spatial_neighbors": 8,
    },
    "pca40_no_spot_diffusion": {
        "preprocessing.n_components": 40,
        "propagation.diffusion_iterations": 0,
    },
    "pca40_diff3_lambda0": {
        "preprocessing.n_components": 40,
        "preprocessing.diffusion_steps": 3,
        "hierarchical_consensus.hierarchy_weight": 0.0,
    },
}


VALIDATION_TRIALS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "pca_40": {"preprocessing.n_components": 40},
    "pca40_diff2": {
        "preprocessing.n_components": 40,
        "preprocessing.diffusion_steps": 2,
    },
    "pca40_no_spot_diffusion": {
        "preprocessing.n_components": 40,
        "propagation.diffusion_iterations": 0,
    },
}


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(value, handle, sort_keys=False, allow_unicode=True)


def set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    target = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = copy.deepcopy(value)


def current_base_config() -> dict[str, Any]:
    config = read_yaml(SOURCE_CONFIG)
    config.setdefault("pipeline", {})["mode"] = "hierarchical_expression"
    config.setdefault("ball_representation", {}).update(
        {"mode": "mean", "input": "features"}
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
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_trial(
    run_pipeline: Any,
    name: str,
    overrides: dict[str, Any],
    slices: tuple[str, ...],
    split: str,
) -> list[dict[str, Any]]:
    config = current_base_config()
    for key, value in overrides.items():
        set_nested(config, key, value)
    trial_dir = OUTPUT / split / name
    write_yaml(trial_dir / "shared_config.yaml", config)
    rows: list[dict[str, Any]] = []
    for slice_id in slices:
        metrics_path = trial_dir / slice_id / "metrics.json"
        if metrics_path.exists():
            with metrics_path.open("r", encoding="utf-8") as handle:
                metrics = json.load(handle)
            source = "cache"
        else:
            run_config = copy.deepcopy(config)
            run_config["data"] = {
                "path": str(DATA_ROOT / slice_id / "Spatial_MGCN.h5ad"),
                "label_key": "ground",
                "max_spots": None,
            }
            run_config["output_dir"] = str(trial_dir / slice_id)
            started = time.perf_counter()
            log_path = metrics_path.with_name("run.log")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
                metrics = run_pipeline(run_config, save_outputs=False)
            metrics["wall_seconds"] = time.perf_counter() - started
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            with metrics_path.open("w", encoding="utf-8") as handle:
                json.dump(metrics, handle, indent=2, ensure_ascii=False)
            source = "new"
        row = {
            "split": split,
            "trial": name,
            "slice": slice_id,
            "ARI": float(metrics["ARI"]),
            "NMI": float(metrics["NMI"]),
            "objective": 0.5 * (float(metrics["ARI"]) + float(metrics["NMI"])),
            "runtime_seconds": float(metrics.get("runtime_seconds", np.nan)),
            "source": source,
            **overrides,
        }
        rows.append(row)
        print(
            f"{split}/{name}/{slice_id}: ARI={row['ARI']:.4f} "
            f"NMI={row['NMI']:.4f} ({source})",
            flush=True,
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for trial in dict.fromkeys(str(row["trial"]) for row in rows):
        selected = [row for row in rows if row["trial"] == trial]
        first = selected[0]
        summaries.append(
            {
                "split": first["split"],
                "trial": trial,
                "n_slices": len(selected),
                "ARI_mean": float(np.mean([row["ARI"] for row in selected])),
                "ARI_std": float(np.std([row["ARI"] for row in selected], ddof=0)),
                "NMI_mean": float(np.mean([row["NMI"] for row in selected])),
                "NMI_std": float(np.std([row["NMI"] for row in selected], ddof=0)),
                "objective": float(np.mean([row["objective"] for row in selected])),
                **{
                    key: value
                    for key, value in first.items()
                    if "." in key
                },
            }
        )
    return sorted(summaries, key=lambda row: float(row["objective"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("screen", "refine", "validate"), default="screen"
    )
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))
    from HGB_ST.train import run_pipeline

    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "screen":
        trials = SCREEN_TRIALS
        split = "development_screen"
        slices = DEVELOPMENT_SLICES
    elif args.stage == "refine":
        trials = REFINEMENT_TRIALS
        split = "development_refine"
        slices = DEVELOPMENT_SLICES
    else:
        trials = VALIDATION_TRIALS
        split = "heldout_validation"
        slices = VALIDATION_SLICES
    rows: list[dict[str, Any]] = []
    for name, overrides in trials.items():
        rows.extend(
            run_trial(
                run_pipeline,
                name,
                overrides,
                slices,
                split,
            )
        )
        write_csv(OUTPUT / f"{split}_per_slice.csv", rows)
        write_csv(OUTPUT / f"{split}_summary.csv", summarize(rows))
    ranked = summarize(rows)
    print("\nTOP DEVELOPMENT CONFIGURATIONS", flush=True)
    for row in ranked[:8]:
        print(
            f"{row['trial']}: objective={row['objective']:.4f}, "
            f"ARI={row['ARI_mean']:.4f}, NMI={row['NMI_mean']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

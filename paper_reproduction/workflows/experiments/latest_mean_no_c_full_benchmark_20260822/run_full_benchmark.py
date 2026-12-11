"""Evaluate the simplified hierarchical posterior-fusion HGB-ST revision.

The benchmark deliberately preserves each dataset's previously frozen
non-representation hyperparameters.  The only global method changes are:

1. direct granular-ball means (``ball_representation.mode = mean``), and
2. expression-only clustering (``spatial_feature_weight = 0``), matching
   Equation (5) after removing the coordinate term C, and
3. one closed-form hierarchical posterior fusion with global lambda=0.025.

MOSTA, HBC, and MBA use annotation-guided development configurations selected
under the current revision.  The remaining datasets are not retuned here.
Preprocessing randomness stays fixed at seed 42; only the KMeans seed varies
in the low-plex stability experiment.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results" / "simple_hierarchical_fusion_full_benchmark_20260822"
DLPFC_ROOT = Path(
    "E:/研究数据/单细胞-空转源码/Spatial-MGCN-master/Spatial-MGCN-master/"
    "generate_data/DLPFC"
)


def deep_update(target: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = copy.deepcopy(value)


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def write_yaml(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(value, handle, sort_keys=False, allow_unicode=True)


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def force_current_revision(config: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(config)
    config.setdefault("pipeline", {})["mode"] = "hierarchical_expression"
    config.setdefault("ball_representation", {}).update(
        {"mode": "mean", "input": "features"}
    )
    config.setdefault("clustering", {}).update(
        {
            "spatial_feature_weight": 0.0,
            "dec_iterations": 0,
            "potts_iterations": 0,
        }
    )
    config.setdefault("propagation", {})["diffusion_mode"] = "isotropic"
    config.setdefault("boundary", {})["mode"] = "entropy"
    config["hierarchical_consensus"] = {
        "enabled": True,
        "hierarchy_weight": 0.025,
    }
    config.setdefault("preprocessing", {}).setdefault("pca_whiten_power", 1.0)
    config["seed"] = 42
    config["torch_num_threads"] = 1
    config.setdefault("visualization", {})["enabled"] = False
    return config


def metric_record(
    dataset: str,
    cohort: str,
    seed: int,
    metrics: dict[str, Any],
    source: str,
) -> dict[str, Any]:
    keys = [
        "ARI",
        "NMI",
        "AMI",
        "macro_F1",
        "spatial_coherence",
        "boundary_AUROC",
        "n_spots",
        "n_fine_balls",
        "compression_ratio",
        "runtime_seconds",
        "pipeline_mode",
        "ball_representation_mode",
        "predicted_spot_k",
        "predicted_ball_k",
        "spatial_feature_weight",
        "pca_whiten_power",
        "hierarchy_weight",
    ]
    return {
        "dataset": dataset,
        "cohort": cohort,
        "clustering_seed": seed,
        "status": "completed",
        "label_usage": "evaluation_and_known_K_only",
        "source": source,
        **{key: metrics.get(key) for key in keys},
    }


def run_one(
    run_pipeline: Any,
    dataset: str,
    cohort: str,
    config: dict[str, Any],
    seed: int,
    save_outputs: bool,
    resume: bool,
) -> dict[str, Any]:
    run_dir = OUTPUT / ("seed0" if seed == 0 else "seed_stability") / cohort / dataset
    if seed != 0:
        run_dir = run_dir / f"seed_{seed}"
    metrics_path = run_dir / "metrics.json"
    config = copy.deepcopy(config)
    config.setdefault("clustering", {})["seed"] = seed
    config["output_dir"] = str(run_dir)
    write_yaml(run_dir / "run_config.yaml", config)
    if resume and metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        row = metric_record(dataset, cohort, seed, metrics, "resumed")
        print(
            f"REUSE {cohort}/{dataset} seed={seed}: "
            f"ARI={float(metrics['ARI']):.4f} NMI={float(metrics['NMI']):.4f}",
            flush=True,
        )
        return row

    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "run.log"
    try:
        with log_path.open("w", encoding="utf-8") as log, contextlib.redirect_stdout(log):
            metrics = run_pipeline(config, save_outputs=save_outputs)
        if not save_outputs:
            with metrics_path.open("w", encoding="utf-8") as handle:
                json.dump(metrics, handle, indent=2, ensure_ascii=False)
        row = metric_record(dataset, cohort, seed, metrics, "new_run")
        print(
            f"DONE  {cohort}/{dataset} seed={seed}: "
            f"ARI={float(metrics['ARI']):.4f} NMI={float(metrics['NMI']):.4f}",
            flush=True,
        )
        return row
    except Exception as error:  # retain failures for an auditable batch
        with log_path.open("a", encoding="utf-8") as log:
            log.write("\n" + traceback.format_exc())
        row = {
            "dataset": dataset,
            "cohort": cohort,
            "clustering_seed": seed,
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        }
        print(f"FAIL  {cohort}/{dataset} seed={seed}: {row['error']}", flush=True)
        return row


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    successful = [row for row in rows if row.get("status") == "completed"]
    result: dict[str, Any] = {
        "protocol": {
            "revision": (
                "direct granular-ball means; Equation (5) without C; "
                "closed-form hierarchical posterior fusion"
            ),
            "spatial_feature_weight": 0.0,
            "hierarchy_weight": 0.025,
            "preprocessing_seed": 42,
            "lowplex_clustering_seeds": [0, 1, 2, 3, 4],
            "label_usage": (
                "labels never enter model features; MOSTA/HBC/MBA additionally "
                "use same-sample labels for development parameter selection"
            ),
            "tuning_note": (
                "MOSTA, HBC, and MBA are annotation-guided development "
                "configurations; all other datasets retain frozen "
                "non-representation parameters."
            ),
        },
        "completed_runs": len(successful),
        "failed_runs": len(rows) - len(successful),
    }

    def summarize(subset: list[dict[str, Any]]) -> dict[str, float]:
        summary: dict[str, float] = {"n": float(len(subset))}
        for metric in ("ARI", "NMI", "macro_F1", "spatial_coherence", "boundary_AUROC"):
            values = np.asarray([float(row[metric]) for row in subset], dtype=float)
            summary[f"{metric}_mean"] = float(values.mean())
            summary[f"{metric}_std"] = float(values.std(ddof=0))
        return summary

    dlpfc = [row for row in successful if row["cohort"] == "DLPFC" and row["clustering_seed"] == 0]
    result["DLPFC_12_slice_seed0"] = summarize(dlpfc)
    for cohort in ("mPFC", "HPR"):
        cohort_seed0 = [
            row for row in successful if row["cohort"] == cohort and row["clustering_seed"] == 0
        ]
        cohort_all = [row for row in successful if row["cohort"] == cohort]
        result[f"{cohort}_slice_macro_seed0"] = summarize(cohort_seed0)
        result[f"{cohort}_all_slice_seed_runs"] = summarize(cohort_all)
    return result


def build_summary_tables(rows: list[dict[str, Any]]) -> None:
    successful = [row for row in rows if row.get("status") == "completed"]
    primary: list[dict[str, Any]] = []
    dlpfc = [row for row in successful if row["cohort"] == "DLPFC" and row["clustering_seed"] == 0]
    for metric in ("ARI", "NMI", "macro_F1", "spatial_coherence", "boundary_AUROC"):
        values = np.asarray([float(row[metric]) for row in dlpfc])
        if not primary:
            primary.append({"dataset": "DLPFC (12-slice macro)", "cohort": "DLPFC", "n": len(dlpfc)})
        primary[0][metric] = float(values.mean())
        primary[0][f"{metric}_std"] = float(values.std(ddof=0))

    for cohort in ("MOSTA", "HBC", "MBA", "STARmap"):
        selected = [
            row for row in successful if row["cohort"] == cohort and row["clustering_seed"] == 0
        ]
        primary.extend(selected)
    for cohort in ("mPFC", "HPR"):
        selected = [
            row for row in successful if row["cohort"] == cohort and row["clustering_seed"] == 0
        ]
        summary: dict[str, Any] = {
            "dataset": f"{cohort} (section macro)",
            "cohort": cohort,
            "n": len(selected),
        }
        for metric in ("ARI", "NMI", "macro_F1", "spatial_coherence", "boundary_AUROC"):
            values = np.asarray([float(row[metric]) for row in selected])
            summary[metric] = float(values.mean())
            summary[f"{metric}_std"] = float(values.std(ddof=0))
        primary.append(summary)
    write_rows(OUTPUT / "primary_summary.csv", primary)

    section_rows: list[dict[str, Any]] = []
    for cohort in ("mPFC", "HPR"):
        datasets = sorted({row["dataset"] for row in successful if row["cohort"] == cohort})
        for dataset in datasets:
            selected = [
                row
                for row in successful
                if row["cohort"] == cohort and row["dataset"] == dataset
            ]
            item: dict[str, Any] = {"cohort": cohort, "dataset": dataset, "n_seeds": len(selected)}
            for metric in ("ARI", "NMI", "macro_F1", "spatial_coherence", "boundary_AUROC"):
                values = np.asarray([float(row[metric]) for row in selected])
                item[f"{metric}_mean"] = float(values.mean())
                item[f"{metric}_std"] = float(values.std(ddof=0))
                seed0 = [row for row in selected if row["clustering_seed"] == 0]
                item[f"{metric}_seed0"] = float(seed0[0][metric]) if seed0 else np.nan
            section_rows.append(item)
    write_rows(OUTPUT / "lowplex_per_section_summary.csv", section_rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--skip-lowplex-stability",
        action="store_true",
        help="Run only seed 0 for mPFC/HPR.",
    )
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT))
    from HGB_ST.train import run_pipeline

    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    # Rerun the development configurations under the simplified global fusion.
    recommendation_configs = {
        "MOSTA": (
            "MOSTA_E9.5_E1S1",
            ROOT / "results/latest_mean_no_c_tuning_20260822/best_configs/"
            "MOSTA_E9.5_E1S1.yaml",
        ),
        "HBC": (
            "Human_Breast_Cancer",
            ROOT / "results/latest_mean_no_c_tuning_20260822/best_configs/"
            "Human_Breast_Cancer.yaml",
        ),
        "MBA": (
            "Mouse_Brain_Anterior_K52",
            ROOT / "results/latest_mean_no_c_mba_tuning_20260822/"
            "recommended_configs/Mouse_Brain_Anterior_K52.yaml",
        ),
    }
    for cohort, (dataset, path) in recommendation_configs.items():
        config = force_current_revision(read_yaml(path))
        row = run_one(run_pipeline, dataset, cohort, config, 0, True, args.resume)
        row["label_usage"] = "same_sample_annotation_guided_development"
        rows.append(row)
        write_rows(OUTPUT / "per_run.csv", rows)

    source_config = read_yaml(ROOT / "HGB-ST Bioinformatics/paper/latex/source_config.yaml")
    dlpfc_base = force_current_revision(source_config)
    dlpfc_base.setdefault("clustering", {})["n_clusters"] = "auto"
    for dataset_dir in sorted(DLPFC_ROOT.iterdir()):
        data_path = dataset_dir / "Spatial_MGCN.h5ad"
        if not data_path.exists():
            continue
        config = copy.deepcopy(dlpfc_base)
        config["data"] = {"path": str(data_path), "label_key": "ground", "max_spots": None}
        rows.append(run_one(run_pipeline, dataset_dir.name, "DLPFC", config, 0, True, args.resume))
        write_rows(OUTPUT / "per_run.csv", rows)

    for cohort, dataset, config_path in (
        (
            "STARmap",
            "STARmap_visual_cortex",
            ROOT / "HGB_ST/configs/STARmap_visual_cortex.yaml",
        ),
    ):
        config = force_current_revision(read_yaml(config_path))
        rows.append(run_one(run_pipeline, dataset, cohort, config, 0, True, args.resume))
        write_rows(OUTPUT / "per_run.csv", rows)

    manifest = read_yaml(ROOT / "benchmarks/stransfer_external_20260816/manifest.yaml")
    lowplex_seeds = [0] if args.skip_lowplex_stability else [0, 1, 2, 3, 4]
    for item in manifest["datasets"]:
        if item["cohort"] not in {"mPFC", "HPR"}:
            continue
        config = copy.deepcopy(source_config)
        deep_update(config, manifest["profiles"][item["profile"]])
        deep_update(config, item.get("overrides", {}))
        config = force_current_revision(config)
        config["data"] = {
            "path": str((ROOT / item["path"]).resolve()),
            "label_key": item["label_key"],
            "max_spots": None,
        }
        for seed in lowplex_seeds:
            rows.append(
                run_one(
                    run_pipeline,
                    str(item["name"]),
                    str(item["cohort"]),
                    config,
                    seed,
                    save_outputs=(seed == 0),
                    resume=args.resume,
                )
            )
            write_rows(OUTPUT / "per_run.csv", rows)

    build_summary_tables(rows)
    summary = aggregate(rows)
    with (OUTPUT / "aggregate.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    failed = [row for row in rows if row.get("status") != "completed"]
    print(
        f"COMPLETE runs={len(rows) - len(failed)} failed={len(failed)} "
        f"summary={OUTPUT / 'primary_summary.csv'}",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Run matched component ablations on five representative ST datasets.

The experiment evaluates the current direct-mean/no-C HGB-ST revision with
five matched K-means seeds.  Each ablation removes exactly one component:

* ``without_hierarchy`` retains the identical L1 granular balls but skips all
  coarser levels and hierarchical posterior fusion;
* ``without_spot_diffusion`` keeps the initial spot posterior and disables
  only the final spot-graph diffusion;
* ``without_granular_balls`` clusters the same preprocessed spot features
  directly and then applies the unchanged final spot diffusion.

MOSTA's frozen profile already uses zero spot-diffusion iterations, so that
dataset/variant pair is recorded as not applicable rather than as a duplicate
zero-loss result.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import json
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from HGB_ST.models.clustering import cluster_embeddings  # noqa: E402
from HGB_ST.preprocessing import load_spatial_data, preprocess_data  # noqa: E402
from HGB_ST.propagation import (  # noqa: E402
    boundary_probability,
    spatial_probability_diffusion,
)
from HGB_ST.train import evaluate_result, run_pipeline, set_seed  # noqa: E402


OUTPUT = ROOT / "results" / "multidataset_component_ablation_20260825"
SEEDS = tuple(range(5))
METRICS = (
    "ARI",
    "NMI",
    "AMI",
    "macro_F1",
    "spatial_coherence",
    "boundary_AUROC",
    "predicted_spot_k",
)

DATASETS: OrderedDict[str, tuple[str, Path]] = OrderedDict(
    (
        (
            "DLPFC_151673",
            (
                "DLPFC",
                ROOT / "HGB-ST Bioinformatics" / "paper" / "latex" / "source_config.yaml",
            ),
        ),
        (
            "Human_Breast_Cancer",
            (
                "HBC",
                ROOT
                / "results"
                / "simple_hierarchical_fusion_full_benchmark_20260822"
                / "seed0"
                / "HBC"
                / "Human_Breast_Cancer"
                / "run_config.yaml",
            ),
        ),
        (
            "MOSTA_E9.5_E1S1",
            (
                "MOSTA",
                ROOT
                / "results"
                / "simple_hierarchical_fusion_full_benchmark_20260822"
                / "seed0"
                / "MOSTA"
                / "MOSTA_E9.5_E1S1"
                / "run_config.yaml",
            ),
        ),
        (
            "Mouse_Brain_Anterior_K52",
            (
                "MBA",
                ROOT
                / "results"
                / "simple_hierarchical_fusion_full_benchmark_20260822"
                / "seed0"
                / "MBA"
                / "Mouse_Brain_Anterior_K52"
                / "run_config.yaml",
            ),
        ),
        (
            "STARmap_visual_cortex",
            (
                "STARmap",
                ROOT
                / "results"
                / "simple_hierarchical_fusion_full_benchmark_20260822"
                / "seed0"
                / "STARmap"
                / "STARmap_visual_cortex"
                / "run_config.yaml",
            ),
        ),
    )
)

VARIANTS = (
    "full",
    "without_hierarchy",
    "without_spot_diffusion",
    "without_granular_balls",
)


def read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def force_current_revision(config: dict[str, Any]) -> dict[str, Any]:
    current = copy.deepcopy(config)
    current.setdefault("pipeline", {})["mode"] = "hierarchical_expression"
    current.setdefault("ball_representation", {}).update(
        {"mode": "mean", "input": "features"}
    )
    current["hierarchical_consensus"] = {
        "enabled": True,
        "hierarchy_weight": 0.025,
    }
    current.setdefault("clustering", {}).update(
        {
            "spatial_feature_weight": 0.0,
            "dec_iterations": 0,
            "potts_iterations": 0,
        }
    )
    current.setdefault("propagation", {})["diffusion_mode"] = "isotropic"
    current.setdefault("boundary", {})["mode"] = "entropy"
    current.setdefault("preprocessing", {}).setdefault("pca_whiten_power", 1.0)
    current.setdefault("visualization", {})["enabled"] = False
    current["seed"] = 42
    current["torch_num_threads"] = 1
    return current


def configure_variant(
    base: dict[str, Any], variant: str, clustering_seed: int
) -> tuple[dict[str, Any], bool, str]:
    config = copy.deepcopy(base)
    config.setdefault("clustering", {})["seed"] = int(clustering_seed)
    if variant == "without_hierarchy":
        target_counts = list(config["hierarchy"]["target_counts"])
        if not target_counts:
            raise ValueError("Hierarchy target_counts cannot be empty")
        config["hierarchy"]["target_counts"] = [int(target_counts[0])]
        config["hierarchical_consensus"] = {
            "enabled": False,
            "hierarchy_weight": 0.0,
        }
    elif variant == "without_spot_diffusion":
        original_steps = int(config.get("propagation", {}).get("diffusion_iterations", 0))
        if original_steps == 0:
            return config, False, "frozen full profile already uses zero spot diffusion"
        config.setdefault("propagation", {})["diffusion_iterations"] = 0
    elif variant not in {"full", "without_granular_balls"}:
        raise ValueError(f"Unknown variant: {variant}")
    return config, True, ""


def load_configured_data(config: dict[str, Any]):
    data_config = config["data"]
    return load_spatial_data(
        data_config["path"],
        label_key=data_config.get("label_key"),
        max_spots=data_config.get("max_spots"),
        seed=int(config.get("seed", 42)),
    )


def run_without_granular_balls(config: dict[str, Any]) -> dict[str, Any]:
    """Matched spot-level route with no ball construction or propagation."""
    started = time.time()
    seed = int(config.get("seed", 42))
    clustering_seed = int(config.get("clustering", {}).get("seed", seed))
    set_seed(seed)
    torch.set_num_threads(max(1, int(config.get("torch_num_threads", 1))))
    device = str(config.get("device", "auto"))
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    data = load_configured_data(config)
    processed = preprocess_data(data, seed=seed, **config["preprocessing"])
    requested_clusters = config["clustering"]["n_clusters"]
    if isinstance(requested_clusters, str) and requested_clusters.lower() == "auto":
        if processed.labels is None:
            raise ValueError("n_clusters='auto' requires evaluation labels")
        n_clusters = int(len(np.unique(processed.labels)))
    else:
        n_clusters = int(requested_clusters)

    representation = np.asarray(processed.features, dtype=np.float32)
    spatial_weight = float(
        config.get("clustering", {}).get("spatial_feature_weight", 0.0)
    )
    if spatial_weight > 0:
        representation = np.concatenate(
            [representation, spatial_weight * processed.spatial_scaled], axis=1
        )
    clustering = config["clustering"]
    result = cluster_embeddings(
        representation,
        processed.spot_edge_index,
        n_clusters=n_clusters,
        edge_weight=processed.spot_edge_weight,
        ball_sizes=None,
        use_ball_size_weights=False,
        dec_iterations=int(clustering.get("dec_iterations", 0)),
        dec_learning_rate=float(clustering.get("dec_learning_rate", 0.01)),
        dec_spatial_weight=float(clustering.get("dec_spatial_weight", 0.05)),
        potts_iterations=int(clustering.get("potts_iterations", 0)),
        potts_strength=float(clustering.get("potts_strength", 0.50)),
        potts_temperature=float(clustering.get("potts_temperature", 1.0)),
        seed=clustering_seed,
        device=device,
        representation_name="direct_spot_expression",
    )
    propagation = config.get("propagation", {})
    spot_labels, spot_probabilities = spatial_probability_diffusion(
        result.probabilities,
        processed.spot_edge_index,
        processed.spot_edge_weight,
        iterations=int(propagation.get("diffusion_iterations", 0)),
        restart_probability=float(propagation.get("restart_probability", 0.25)),
    )
    boundary = boundary_probability(spot_probabilities)
    metrics = evaluate_result(
        processed.labels,
        spot_labels,
        representation,
        result.labels,
        processed.spot_edge_index,
        boundary,
        len(processed.features),
        len(processed.features),
    )
    metrics.update(
        {
            "pipeline_mode": "direct_spot_expression",
            "representation": "direct_spot_expression",
            "granular_balls_used": False,
            "hierarchical_consensus": False,
            "hierarchy_levels_used": [],
            "label_diffusion_iterations": int(
                propagation.get("diffusion_iterations", 0)
            ),
            "predicted_spot_k": int(np.unique(spot_labels).size),
            "predicted_ball_k": None,
            "runtime_seconds": float(time.time() - started),
        }
    )
    return metrics


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiments() -> pd.DataFrame:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for dataset, (short_name, config_path) in DATASETS.items():
        base = force_current_revision(read_yaml(config_path))
        for clustering_seed in SEEDS:
            for variant in VARIANTS:
                config, applicable, reason = configure_variant(
                    base, variant, clustering_seed
                )
                run_dir = OUTPUT / "runs" / dataset / variant / f"seed_{clustering_seed}"
                metrics_path = run_dir / "metrics.json"
                config_path_out = run_dir / "run_config.yaml"
                run_dir.mkdir(parents=True, exist_ok=True)
                config["output_dir"] = str(run_dir)
                with config_path_out.open("w", encoding="utf-8") as handle:
                    yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)

                status = "not_applicable" if not applicable else "completed"
                source = "definition" if not applicable else "cached"
                error = ""
                metrics: dict[str, Any] = {}
                if applicable:
                    try:
                        if metrics_path.exists():
                            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                        else:
                            source = "new_run"
                            with (run_dir / "pipeline.log").open(
                                "w", encoding="utf-8"
                            ) as log, contextlib.redirect_stdout(log):
                                if variant == "without_granular_balls":
                                    metrics = run_without_granular_balls(config)
                                else:
                                    metrics = run_pipeline(config, save_outputs=False)
                            metrics_path.write_text(
                                json.dumps(metrics, indent=2, ensure_ascii=False),
                                encoding="utf-8",
                            )
                    except Exception as exc:  # pragma: no cover - audit path
                        status = "failed"
                        error = f"{type(exc).__name__}: {exc}"
                        (run_dir / "error.log").write_text(
                            traceback.format_exc(), encoding="utf-8"
                        )

                row: dict[str, Any] = {
                    "dataset": dataset,
                    "dataset_label": short_name,
                    "variant": variant,
                    "clustering_seed": int(clustering_seed),
                    "applicable": bool(applicable),
                    "status": status,
                    "source": source,
                    "reason": reason,
                    "error": error,
                }
                for metric in (*METRICS, "runtime_seconds"):
                    row[metric] = metrics.get(metric)
                rows.append(row)
                write_rows(OUTPUT / "per_run.csv", rows)
                if applicable:
                    print(
                        f"{source.upper():7s} {short_name:7s} {variant:25s} "
                        f"seed={clustering_seed} ARI={float(metrics.get('ARI', np.nan)):.4f} "
                        f"NMI={float(metrics.get('NMI', np.nan)):.4f}",
                        flush=True,
                    )
                else:
                    print(
                        f"N/A     {short_name:7s} {variant:25s} "
                        f"seed={clustering_seed}: {reason}",
                        flush=True,
                    )
                if status == "failed":
                    raise RuntimeError(error)
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame) -> None:
    completed = frame.loc[frame["status"].eq("completed")].copy()
    summary = (
        completed.groupby(
            ["dataset", "dataset_label", "variant"], as_index=False
        )
        .agg(
            n_seeds=("clustering_seed", "nunique"),
            ARI_mean=("ARI", "mean"),
            ARI_std=("ARI", "std"),
            NMI_mean=("NMI", "mean"),
            NMI_std=("NMI", "std"),
            macro_F1_mean=("macro_F1", "mean"),
            macro_F1_std=("macro_F1", "std"),
            spatial_coherence_mean=("spatial_coherence", "mean"),
            predicted_K_mean=("predicted_spot_k", "mean"),
        )
        .sort_values(["dataset", "variant"])
    )
    summary.to_csv(OUTPUT / "variant_summary.csv", index=False)

    full = completed.loc[completed["variant"].eq("full")][
        ["dataset", "clustering_seed", *METRICS]
    ].rename(columns={metric: f"full_{metric}" for metric in METRICS})
    paired = completed.loc[~completed["variant"].eq("full")].merge(
        full, on=["dataset", "clustering_seed"], how="left", validate="many_to_one"
    )
    for metric in ("ARI", "NMI", "AMI", "macro_F1", "spatial_coherence"):
        paired[f"{metric}_loss"] = paired[f"full_{metric}"] - paired[metric]
    paired.to_csv(OUTPUT / "paired_losses_vs_full.csv", index=False)

    paired_summary = (
        paired.groupby(
            ["dataset", "dataset_label", "variant"], as_index=False
        )
        .agg(
            n_seeds=("clustering_seed", "nunique"),
            ARI_loss_mean=("ARI_loss", "mean"),
            ARI_loss_std=("ARI_loss", "std"),
            NMI_loss_mean=("NMI_loss", "mean"),
            NMI_loss_std=("NMI_loss", "std"),
            macro_F1_loss_mean=("macro_F1_loss", "mean"),
            macro_F1_loss_std=("macro_F1_loss", "std"),
        )
        .sort_values(["dataset", "variant"])
    )
    paired_summary.to_csv(OUTPUT / "paired_loss_summary.csv", index=False)

    metadata = {
        "revision": "current direct-mean, no-C HGB-ST",
        "datasets": list(DATASETS),
        "clustering_seeds": list(SEEDS),
        "variants": list(VARIANTS),
        "without_hierarchy": (
            "retain identical L1 granular balls; skip L2/L3 and hierarchical fusion"
        ),
        "without_spot_diffusion": (
            "set final propagation.diffusion_iterations to zero; MOSTA is N/A because full already uses zero"
        ),
        "without_granular_balls": (
            "directly cluster identical preprocessed spot features with the same KMeans/Student-t settings, target K, seed, and final spot diffusion"
        ),
    }
    (OUTPUT / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nPaired full-minus-ablation losses", flush=True)
    print(paired_summary.to_string(index=False), flush=True)


def main() -> None:
    frame = run_experiments()
    summarize(frame)
    print(f"\nResults: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()

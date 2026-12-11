"""Independent paired validation of the current HGB-ST component ablations.

This audit keeps preprocessing, hierarchy construction, cluster count, and
K-means seeds matched.  It separates cross-level fusion from hierarchy
construction and adds controls for soft spot-to-ball transfer, soft ball
posteriors, expression-guided ball construction, final posterior diffusion,
and direct spot clustering.
"""

from __future__ import annotations

import contextlib
import copy
import itertools
import json
import math
import sys
import time
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import HGB_ST.train as train_module  # noqa: E402
from HGB_ST.models.clustering import ClusterResult  # noqa: E402
from experiments.model_analysis_current_20260824.run_multidataset_component_ablation import (  # noqa: E402
    DATASETS,
    force_current_revision,
    read_yaml,
    run_without_granular_balls,
)


OUTPUT = ROOT / "results" / "ablation_validation_20260831_py314"
SEEDS = tuple(range(10))
METRICS = ("ARI", "NMI", "AMI", "macro_F1", "spatial_coherence")
VARIANTS: OrderedDict[str, str] = OrderedDict(
    (
        ("full", "Current full model"),
        (
            "fine_only_fusion_off",
            "Identical hierarchy and all level clusterings; cross-level fusion disabled",
        ),
        (
            "hard_spot_ball_M1",
            "Identical balls and ball posteriors; one-hot L1 membership (M=1)",
        ),
        (
            "hard_ball_posterior",
            "Identical balls and soft spot-ball relation; one-hot ball posterior",
        ),
        (
            "spatial_only_balls",
            "Identical target counts; expression weight in ball construction set to zero",
        ),
        (
            "final_posterior_diffusion_off",
            "Only final spot-posterior diffusion disabled; preprocessing unchanged",
        ),
        (
            "direct_spot_clustering",
            "Granular-ball construction and spot-ball transfer removed",
        ),
    )
)


ORIGINAL_CLUSTER = train_module.cluster_embeddings


def hard_posterior_cluster(*args: Any, **kwargs: Any) -> ClusterResult:
    result = ORIGINAL_CLUSTER(*args, **kwargs)
    probabilities = np.zeros_like(result.probabilities, dtype=np.float32)
    probabilities[np.arange(len(result.labels)), result.labels] = 1.0
    return ClusterResult(
        labels=result.labels.copy(),
        probabilities=probabilities,
        centers=result.centers,
        representation_name=f"{result.representation_name}_hard_posterior",
        selection_scores=result.selection_scores,
        candidate_labels=result.candidate_labels,
    )


def configure_variant(
    base: dict[str, Any], variant: str, clustering_seed: int
) -> tuple[dict[str, Any], bool, str]:
    config = copy.deepcopy(base)
    config.setdefault("clustering", {})["seed"] = int(clustering_seed)
    config.setdefault("visualization", {})["enabled"] = False
    if variant == "fine_only_fusion_off":
        config["hierarchical_consensus"] = {
            "enabled": False,
            "hierarchy_weight": 0.0,
        }
    elif variant == "hard_spot_ball_M1":
        config.setdefault("propagation", {})["n_candidates"] = 1
    elif variant == "spatial_only_balls":
        config.setdefault("hierarchy", {})["expression_weight"] = 0.0
    elif variant == "final_posterior_diffusion_off":
        original = int(config.get("propagation", {}).get("diffusion_iterations", 0))
        if original == 0:
            return config, False, "full profile already uses zero final diffusion"
        config.setdefault("propagation", {})["diffusion_iterations"] = 0
    elif variant not in {
        "full",
        "hard_ball_posterior",
        "direct_spot_clustering",
    }:
        raise ValueError(f"Unknown variant: {variant}")
    return config, True, ""


def run_one(config: dict[str, Any], variant: str) -> dict[str, Any]:
    if variant == "direct_spot_clustering":
        return run_without_granular_balls(config)
    if variant == "hard_ball_posterior":
        train_module.cluster_embeddings = hard_posterior_cluster
        try:
            return train_module.run_pipeline(config, save_outputs=False)
        finally:
            train_module.cluster_embeddings = ORIGINAL_CLUSTER
    return train_module.run_pipeline(config, save_outputs=False)


def config_audit_row(
    dataset: str,
    dataset_label: str,
    variant: str,
    seed: int,
    config: dict[str, Any],
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "dataset_label": dataset_label,
        "variant": variant,
        "clustering_seed": int(seed),
        "preprocessing_seed": int(config.get("seed", -1)),
        "target_counts": json.dumps(config["hierarchy"]["target_counts"]),
        "hierarchy_expression_weight": float(config["hierarchy"]["expression_weight"]),
        "hierarchy_enabled": bool(config["hierarchical_consensus"]["enabled"]),
        "hierarchy_weight": float(config["hierarchical_consensus"]["hierarchy_weight"]),
        "spot_ball_candidates": int(config["propagation"]["n_candidates"]),
        "final_diffusion_iterations": int(config["propagation"]["diffusion_iterations"]),
        "preprocessing_diffusion_steps": int(
            config.get("preprocessing", {}).get("diffusion_steps", 0)
        ),
        "n_clusters": str(config["clustering"]["n_clusters"]),
        "ball_representation": str(config["ball_representation"]["mode"]),
    }


def run_experiments() -> pd.DataFrame:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for dataset, (dataset_label, source_config) in DATASETS.items():
        base = force_current_revision(read_yaml(source_config))
        for seed in SEEDS:
            for variant, definition in VARIANTS.items():
                config, applicable, reason = configure_variant(base, variant, seed)
                run_dir = OUTPUT / "runs" / dataset / variant / f"seed_{seed}"
                metrics_path = run_dir / "metrics.json"
                config_path = run_dir / "run_config.yaml"
                run_dir.mkdir(parents=True, exist_ok=True)
                config["output_dir"] = str(run_dir)
                with config_path.open("w", encoding="utf-8") as handle:
                    yaml.safe_dump(config, handle, sort_keys=False, allow_unicode=True)
                audit_rows.append(
                    config_audit_row(dataset, dataset_label, variant, seed, config)
                )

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
                            started = time.perf_counter()
                            with (run_dir / "pipeline.log").open(
                                "w", encoding="utf-8"
                            ) as log, contextlib.redirect_stdout(log):
                                metrics = run_one(config, variant)
                            metrics["audit_wall_seconds"] = float(
                                time.perf_counter() - started
                            )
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
                    "dataset_label": dataset_label,
                    "variant": variant,
                    "definition": definition,
                    "clustering_seed": int(seed),
                    "applicable": bool(applicable),
                    "status": status,
                    "source": source,
                    "reason": reason,
                    "error": error,
                }
                for key in (
                    *METRICS,
                    "runtime_seconds",
                    "audit_wall_seconds",
                    "hierarchy_changed_fraction",
                    "mean_hierarchy_probability_shift",
                    "predicted_spot_k",
                    "n_spots",
                    "n_fine_balls",
                ):
                    row[key] = metrics.get(key)
                rows.append(row)
                pd.DataFrame(rows).to_csv(OUTPUT / "per_run.csv", index=False)
                pd.DataFrame(audit_rows).to_csv(OUTPUT / "config_audit.csv", index=False)
                if applicable:
                    print(
                        f"{source.upper():7s} {dataset_label:7s} {variant:31s} "
                        f"seed={seed} ARI={float(metrics.get('ARI', np.nan)):.4f} "
                        f"NMI={float(metrics.get('NMI', np.nan)):.4f}",
                        flush=True,
                    )
                else:
                    print(
                        f"N/A     {dataset_label:7s} {variant:31s} "
                        f"seed={seed}: {reason}",
                        flush=True,
                    )
                if status == "failed":
                    raise RuntimeError(error)
    return pd.DataFrame(rows)


def exact_sign_flip_pvalue(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return float("nan")
    observed = abs(float(values.mean()))
    means = []
    for signs in itertools.product((-1.0, 1.0), repeat=len(values)):
        means.append(abs(float(np.mean(values * np.asarray(signs)))))
    return float(np.mean(np.asarray(means) >= observed - 1e-15))


def paired_ci(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return float("nan"), float("nan")
    sem = float(stats.sem(values))
    if sem == 0.0:
        mean = float(values.mean())
        return mean, mean
    low, high = stats.t.interval(
        0.95, df=len(values) - 1, loc=float(values.mean()), scale=sem
    )
    return float(low), float(high)


def summarize(frame: pd.DataFrame) -> None:
    completed = frame.loc[frame["status"].eq("completed")].copy()
    summary = (
        completed.groupby(["dataset", "dataset_label", "variant"], as_index=False)
        .agg(
            n_seeds=("clustering_seed", "nunique"),
            ARI_mean=("ARI", "mean"),
            ARI_std=("ARI", "std"),
            NMI_mean=("NMI", "mean"),
            NMI_std=("NMI", "std"),
            macro_F1_mean=("macro_F1", "mean"),
            spatial_coherence_mean=("spatial_coherence", "mean"),
            runtime_mean=("runtime_seconds", "mean"),
            hierarchy_changed_fraction_mean=("hierarchy_changed_fraction", "mean"),
            hierarchy_probability_shift_mean=("mean_hierarchy_probability_shift", "mean"),
        )
        .sort_values(["dataset", "variant"])
    )
    summary.to_csv(OUTPUT / "variant_summary.csv", index=False)

    paired_rows: list[dict[str, Any]] = []
    for dataset, subset in completed.groupby("dataset"):
        full = subset.loc[subset["variant"].eq("full")].set_index("clustering_seed")
        for variant in VARIANTS:
            if variant == "full":
                continue
            current = subset.loc[subset["variant"].eq(variant)].set_index(
                "clustering_seed"
            )
            for seed in sorted(set(full.index) & set(current.index)):
                row: dict[str, Any] = {
                    "dataset": dataset,
                    "dataset_label": str(full.loc[seed, "dataset_label"]),
                    "variant": variant,
                    "clustering_seed": int(seed),
                }
                for metric in METRICS:
                    row[f"{metric}_loss"] = float(
                        full.loc[seed, metric] - current.loc[seed, metric]
                    )
                paired_rows.append(row)
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(OUTPUT / "paired_losses_vs_full.csv", index=False)

    statistical_rows: list[dict[str, Any]] = []
    for (dataset, dataset_label, variant), subset in paired.groupby(
        ["dataset", "dataset_label", "variant"]
    ):
        row = {
            "dataset": dataset,
            "dataset_label": dataset_label,
            "variant": variant,
            "n_pairs": int(len(subset)),
        }
        for metric in ("ARI", "NMI"):
            values = subset[f"{metric}_loss"].to_numpy(dtype=float)
            low, high = paired_ci(values)
            row[f"{metric}_loss_mean"] = float(np.mean(values))
            row[f"{metric}_loss_std"] = float(np.std(values, ddof=1))
            row[f"{metric}_loss_ci95_low"] = low
            row[f"{metric}_loss_ci95_high"] = high
            row[f"{metric}_full_win_count"] = int(np.sum(values > 0))
            row[f"{metric}_exact_sign_flip_p"] = exact_sign_flip_pvalue(values)
        statistical_rows.append(row)
    statistical = pd.DataFrame(statistical_rows).sort_values(
        ["dataset", "variant"]
    )
    statistical.to_csv(OUTPUT / "paired_statistical_summary.csv", index=False)

    metadata = {
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "seeds": list(SEEDS),
        "paired_design": True,
        "preprocessing_seed_fixed": 42,
        "interpretation": (
            "Seed repetitions measure clustering-initialization uncertainty; "
            "they are not independent biological replicates."
        ),
    }
    (OUTPUT / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n" + statistical.to_string(index=False), flush=True)


if __name__ == "__main__":
    summarize(run_experiments())

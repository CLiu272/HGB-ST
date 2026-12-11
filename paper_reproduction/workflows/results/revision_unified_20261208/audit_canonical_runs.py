"""Freeze an inventory and rescore saved predictions; never rerun inference.

Original results/configurations are read only. This script writes only beside
itself, including verbatim configuration copies and derived audit summaries.
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import statistics
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PRIMARY = ROOT / "results/simple_hierarchical_fusion_full_benchmark_20260822/seed0"
DLPFC = ROOT / "results/dlpfc_shared_parameter_tuning_20260823/final_shared_config"
ABLATION = ROOT / "results/ablation_validation_20260831_py314"
VARIANTS = ("direct_spot_clustering", "spatial_only_balls", "full")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def decode(values) -> np.ndarray:
    return np.asarray([v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in values])


def truth_for(config: dict, spots: np.ndarray) -> tuple[np.ndarray, dict]:
    path = Path(config["data"]["path"])
    key = config["data"]["label_key"]
    if path.is_dir():
        source = path / "metadata.tsv"
        frame = pd.read_csv(source, sep="\t", index_col=0)
        frame.index = frame.index.astype(str)
        assert frame.index.is_unique
        series = frame.reindex(spots)[key]
        assert not series.isna().any(), (path, "missing labels")
        truth = series.astype(str).to_numpy()
    else:
        source = path
        with h5py.File(path, "r") as handle:
            obs = handle["obs"]
            index_key = obs.attrs.get("_index", "_index")
            if isinstance(index_key, bytes):
                index_key = index_key.decode("utf-8")
            names = decode(obs[index_key][:])
            assert len(set(names)) == len(names)
            node = obs[key]
            # Match the inference loader: a categorical group supplies codes;
            # its category names do not change ARI or NMI under relabeling.
            labels = node["codes"][:] if isinstance(node, h5py.Group) else node[:]
            position = pd.Index(names).get_indexer(spots)
            assert np.all(position >= 0), (path, "prediction contains unknown spots")
            truth = labels[position]
            if truth.dtype.kind in {"S", "O", "U"}:
                truth = decode(truth)
    truth = np.asarray(truth)
    alignment = "\n".join(f"{spot}\t{label}" for spot, label in zip(spots, truth))
    return truth, {"path": str(source), "label_key": key,
                   "aligned_labels_sha256": hashlib.sha256(alignment.encode("utf-8")).hexdigest()}


def model_summary(config: dict, known_k: int) -> dict:
    return {
        "preprocessing_seed": config["seed"],
        "clustering_seed": config["clustering"]["seed"],
        "known_K": known_k,
        "n_clusters_config_value": config["clustering"]["n_clusters"],
        "pipeline_mode": config["pipeline"]["mode"],
        "representation": {"mode": config["ball_representation"]["mode"],
                           "input": config["ball_representation"]["input"]},
        "preprocessing": config["preprocessing"],
        "hierarchy": {k: config["hierarchy"][k] for k in
                      ("target_counts", "spatial_neighbors", "expression_weight")},
        "clustering": config["clustering"],
        "hierarchical_consensus": config["hierarchical_consensus"],
        "propagation": config["propagation"],
    }


def flattened(config: dict, prefix="") -> dict:
    result = {}
    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(flattened(value, name))
        else:
            result[name] = value
    return result


def write_csv(path: Path, rows: list[dict], fieldnames=None) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    (OUT / "configs").mkdir(exist_ok=True)
    items = [("DLPFC", p.parent.name, p.parent) for p in sorted(DLPFC.glob("*/run_config.yaml"))]
    for cohort in ("HBC", "MBA", "MOSTA", "STARmap", "mPFC", "HPR"):
        items.extend((cohort, p.parent.name, p.parent) for p in sorted((PRIMARY / cohort).glob("*/run_config.yaml")))
    assert len(items) == 24
    runs, configs, flat_rows = [], {}, []
    for cohort, dataset, directory in items:
        paths = {"config": directory / "run_config.yaml", "prediction": directory / "spot_clusters.csv",
                 "metrics": directory / "metrics.json"}
        config = yaml.safe_load(paths["config"].read_text(encoding="utf-8"))
        metrics = json.loads(paths["metrics"].read_text(encoding="utf-8"))
        prediction = pd.read_csv(paths["prediction"], dtype={"spot": str})
        assert prediction.spot.is_unique
        spots = prediction.spot.to_numpy()
        labels = prediction.hgb_st_cluster.to_numpy(int)
        truth, truth_source = truth_for(config, spots)
        ari = float(adjusted_rand_score(truth, labels))
        nmi = float(normalized_mutual_info_score(truth, labels, average_method="arithmetic"))
        assert abs(ari - metrics["ARI"]) < 1e-12, (cohort, dataset, "ARI", ari, metrics["ARI"])
        assert abs(nmi - metrics["NMI"]) < 1e-12, (cohort, dataset, "NMI", nmi, metrics["NMI"])
        assert int(config["seed"]) == 42 and int(config["clustering"]["seed"]) == 0
        known_k = len(np.unique(truth))
        canonical_id = f"{cohort}/{dataset}"
        frozen = OUT / "configs" / f"{cohort}__{dataset}__seed0.yaml"
        shutil.copyfile(paths["config"], frozen)
        assert sha(frozen) == sha(paths["config"])
        entry = {"canonical_id": canonical_id, "cohort": cohort, "dataset": dataset,
                 "seed": 0, "n_spots": len(spots), "target_k": known_k,
                 "predicted_k": len(np.unique(labels)), "ARI": ari, "NMI": nmi,
                 "source_run_dir": rel(directory),
                 "config_path": rel(paths["config"]), "prediction_path": rel(paths["prediction"]),
                 "metrics_path": rel(paths["metrics"]), "frozen_config_path": rel(frozen),
                 "sha256": {key: sha(path) for key, path in paths.items()},
                 "truth_source": truth_source,
                 "metrics_recomputed_from_saved_prediction": True,
                 "model": model_summary(config, known_k)}
        entry["saved_array_paths"] = {name: rel(directory / name) for name in
                                      ("level_1_ball_representation.npy", "level_1_clusters.npy",
                                       "spot_probabilities.npy", "hierarchy.json")
                                      if (directory / name).exists()}
        runs.append(entry)
        configs[canonical_id] = config
        flat_rows.append({key: entry[key] for key in
                          ("canonical_id", "cohort", "dataset", "seed", "n_spots", "target_k",
                           "predicted_k", "ARI", "NMI", "config_path", "prediction_path", "metrics_path")})
        print(canonical_id, f"ARI={ari:.12f}", f"NMI={nmi:.12f}", flush=True)
    cohort_checks = []
    for cohort in ("DLPFC", "mPFC", "HPR"):
        values = [flattened(configs[r["canonical_id"]]) for r in runs if r["cohort"] == cohort]
        varying = sorted(key for key in set().union(*(set(value) for value in values))
                         if len({json.dumps(value.get(key), sort_keys=True) for value in values}) > 1)
        assert set(varying) <= {"data.path", "output_dir"}, (cohort, varying)
        cohort_checks.append({"cohort": cohort, "n_sections": len(values), "varying_config_fields": varying,
                              "all_model_hyperparameters_identical": True})

    source_files = {"per_run": ABLATION / "per_run.csv", "config_audit": ABLATION / "config_audit.csv",
                    "variant_summary": ABLATION / "variant_summary.csv", "metadata": ABLATION / "metadata.json"}
    with source_files["per_run"].open(newline="", encoding="utf-8-sig") as handle:
        all_records = list(csv.DictReader(handle))
    with source_files["config_audit"].open(newline="", encoding="utf-8-sig") as handle:
        audit = list(csv.DictReader(handle))
    with source_files["variant_summary"].open(newline="", encoding="utf-8-sig") as handle:
        old_summary = {(x["dataset"], x["variant"]): x for x in csv.DictReader(handle)}
    mapping = {"DLPFC_151673": "DLPFC/151673", "Human_Breast_Cancer": "HBC/Human_Breast_Cancer",
               "Mouse_Brain_Anterior_K52": "MBA/Mouse_Brain_Anterior_K52",
               "MOSTA_E9.5_E1S1": "MOSTA/MOSTA_E9.5_E1S1", "STARmap_visual_cortex": "STARmap/STARmap_visual_cortex"}
    by_id = {r["canonical_id"]: r for r in runs}
    summaries, selected_records, checks = [], [], []
    for dataset, canonical_id in mapping.items():
        base_config = configs[canonical_id]
        full0 = next(x for x in all_records if x["dataset"] == dataset and x["variant"] == "full"
                     and x["clustering_seed"] == "0")
        for metric in ("ARI", "NMI"):
            assert abs(float(full0[metric]) - by_id[canonical_id][metric]) < 1e-12
        expected_audit = {
            "preprocessing_seed": str(base_config["seed"]),
            "target_counts": json.dumps(base_config["hierarchy"]["target_counts"]),
            "hierarchy_expression_weight": str(float(base_config["hierarchy"]["expression_weight"])),
            "hierarchy_enabled": str(bool(base_config["hierarchical_consensus"]["enabled"])),
            "hierarchy_weight": str(float(base_config["hierarchical_consensus"]["hierarchy_weight"])),
            "spot_ball_candidates": str(base_config["propagation"]["n_candidates"]),
            "final_diffusion_iterations": str(base_config["propagation"]["diffusion_iterations"]),
            "preprocessing_diffusion_steps": str(base_config["preprocessing"]["diffusion_steps"]),
            "ball_representation": base_config["ball_representation"]["mode"],
        }
        for variant in VARIANTS:
            records = sorted((x for x in all_records if x["dataset"] == dataset and x["variant"] == variant),
                             key=lambda x: int(x["clustering_seed"]))
            cfg_records = [x for x in audit if x["dataset"] == dataset and x["variant"] == variant]
            assert len(records) == len(cfg_records) == 10
            assert [int(x["clustering_seed"]) for x in records] == list(range(10))
            assert all(x["status"] == "completed" for x in records)
            varying = [key for key in cfg_records[0] if len({row[key] for row in cfg_records}) > 1]
            assert varying == ["clustering_seed"], (dataset, variant, varying)
            expected = dict(expected_audit)
            if variant == "spatial_only_balls":
                expected["hierarchy_expression_weight"] = "0.0"
            for row in cfg_records:
                for key, value in expected.items():
                    assert row[key] == value, (dataset, variant, key, row[key], value)
                configured_k = row["n_clusters"]
                assert configured_k == "auto" or int(configured_k) == by_id[canonical_id]["target_k"]
            summary = {"dataset": dataset, "dataset_label": records[0]["dataset_label"],
                       "canonical_id": canonical_id, "variant": variant,
                       "n_seeds": 10, "seeds": "0,1,2,3,4,5,6,7,8,9"}
            for metric in ("ARI", "NMI"):
                values = [float(x[metric]) for x in records]
                summary[metric + "_mean"] = statistics.mean(values)
                summary[metric + "_std"] = statistics.stdev(values)
                for suffix in ("mean", "std"):
                    field = metric + "_" + suffix
                    assert abs(summary[field] - float(old_summary[dataset, variant][field])) < 1e-12
            summaries.append(summary)
            selected_records.extend(records)
            checks.append({"dataset": dataset, "variant": variant, "n_seeds": 10,
                           "varying_config_audit_fields": varying,
                           "audit_fields_match_canonical_source_configuration": True,
                           "full_seed0_metrics_equal_canonical_saved_prediction": True,
                           "individual_seed_predictions_retained": False})
    assert len(selected_records) == 150 and len(summaries) == 15
    inventory = {
        "created": "2026-12-08", "workspace_root": str(ROOT),
        "purpose": "One fixed direct-mean/lambda=0.025 configuration per dataset; saved seed-0 maps and ten-seed statistics share that configuration.",
        "inference_rerun": False,
        "reporting": {"display_predictions": "Prespecified clustering seed 0; preprocessing seed 42.",
                      "ablation_summary": "Arithmetic mean and sample standard deviation (ddof=1), seeds 0--9.",
                      "uncertainty_unit": "Clustering initialization, not biological replicates.",
                      "ARI_NMI_scale": "Original, unmultiplied scale; retain full precision until display."},
        "cohort_configuration_checks": cohort_checks,
        "runs": runs,
        "ablation": {"source_paths": {k: rel(v) for k, v in source_files.items()},
                     "source_sha256": {k: sha(v) for k, v in source_files.items()},
                     "selected_variants": list(VARIANTS), "selected_run_count": 150,
                     "summary_path": rel(OUT / "authoritative_ablation_10seed.csv"),
                     "selected_per_run_path": rel(OUT / "ablation_selected_150_runs.csv"),
                     "checks": checks,
                     "limitations": ["Original ablation run folders and individual spot predictions are not retained.",
                                     "Configuration agreement is supported by the generation code and retained config_audit fields, not a bytewise comparison of 150 missing YAML files.",
                                     "Equality of seed-0 ARI/NMI does not prove labelwise identity to missing ablation predictions."]},
        "source_script_sha256": {rel(ROOT / p): sha(ROOT / p) for p in
                                 ("experiments/model_analysis_current_20260824/run_ablation_validation_20260831.py",
                                  "experiments/model_analysis_current_20260824/run_multidataset_component_ablation.py")},
    }
    write_csv(OUT / "canonical_seed0_metrics.csv", flat_rows)
    write_csv(OUT / "authoritative_ablation_10seed.csv", summaries)
    write_csv(OUT / "ablation_selected_150_runs.csv", selected_records)
    (OUT / "canonical_runs.json").write_text(json.dumps(inventory, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PASS: 24 seed-0 predictions rescored, 15 ten-seed summaries independently reconstructed; source files untouched.", flush=True)


if __name__ == "__main__":
    main()

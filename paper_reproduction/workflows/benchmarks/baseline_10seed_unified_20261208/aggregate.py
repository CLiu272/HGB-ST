"""Aggregate real frozen-profile repeats; never publish an incomplete n=10 cell."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/baseline_10seed_unified_20261208"
DATASETS = ["Human_Breast_Cancer", "Mouse_Brain_Anterior_K52", "MOSTA_E9.5_E1S1", "STARmap_visual_cortex"]
METHODS = ["Leiden", "UTAG", "BANKSY", "BayesSpace", "SpaGCN", "STAGATE", "GraphST", "MENDER", "BASS", "DR-SC", "HGB-ST"]


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def atomic_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def normalized_record(r, group):
    status = str(r.get("status", "")).lower()
    if status not in {"success", "completed"}:
        return None
    dataset = r["dataset"].replace("Mouse_Brain_Anterior", "Mouse_Brain_Anterior_K52")
    dataset = dataset.replace("_K52_K52", "_K52")
    method, seed = r["method"], int(r["seed"])
    assert dataset in DATASETS and method in METHODS and seed in range(10)
    ari, nmi = float(r["ARI"]), float(r["NMI"])
    assert math.isfinite(ari) and math.isfinite(nmi) and -1 <= ari <= 1 and -1e-12 <= nmi <= 1 + 1e-12
    pred = r.get("prediction_path") or r.get("prediction_file")
    config = r.get("config_path") or r.get("configuration_path")
    assert pred and config
    config_digest = hashlib.sha256((ROOT / config).read_bytes()).hexdigest()
    recorded_config_digest = r.get("configuration_sha256") or r.get("config_sha256")
    if recorded_config_digest:
        assert config_digest == recorded_config_digest, (dataset, method, seed, "config hash changed")
    return {
        "dataset": dataset, "method": method, "seed": seed, "status": "completed", "ARI": ari, "NMI": nmi,
        "n_spots": int(float(r["n_spots"])), "target_k": int(float(r["target_k"])),
        "predicted_k": int(float(r["predicted_k"])), "runtime_seconds": float(r.get("runtime_seconds") or 0),
        "prediction_path": pred, "config_path": config, "source_group": group,
        "prediction_sha256": r.get("prediction_sha256") or r.get("predictions_sha256") or "",
        "config_sha256": config_digest,
        "warnings": r.get("warnings", ""), "reused_legacy_seed0": str(r.get("reused_legacy_seed0", "False")),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--verify-predictions", action="store_true")
    args = parser.parse_args()
    selected, invalid, overridden = {}, [], []
    groups = ["shared", "neural", "r_methods", "r_seed0_fresh", "r_recovery"]
    counts = {}
    for group in groups:
        group_path = OUT / ({"r_seed0_fresh": "r_methods/r_seed0_fresh", "r_recovery": "r_methods/recovery"}.get(group, group))
        records = read_csv(group_path / "runs.csv")
        counts[group] = len(records)
        for raw in records:
            r = normalized_record(raw, group)
            if r is None:
                invalid.append({"group": group, **{k: raw.get(k) for k in ["dataset", "method", "seed", "status"]}})
                continue
            key = r["dataset"], r["method"], r["seed"]
            if key in selected:
                if group == "r_recovery":
                    # A dispatcher may already expose the exact same recovered
                    # artifact.  Never choose between different valid scores.
                    old = selected[key]
                    assert old["prediction_path"] == r["prediction_path"]
                    assert abs(old["ARI"] - r["ARI"]) < 1e-12 and abs(old["NMI"] - r["NMI"]) < 1e-12
                else:
                    assert group == "r_seed0_fresh" and r["seed"] == 0, (key, group)
                overridden.append({"dataset": r["dataset"], "method": r["method"], "old_source": selected[key]["source_group"], "new_source": group})
            selected[key] = r
    baseline_keys = {(d, m, s) for d in DATASETS for m in METHODS if m != "HGB-ST" for s in range(10)}
    missing = sorted(baseline_keys - set(selected))
    fresh_keys = {(d, m, 0) for d in DATASETS for m in ["BayesSpace", "BASS", "DR-SC"]}
    missing_fresh = sorted(k for k in fresh_keys if selected.get(k, {}).get("source_group") != "r_seed0_fresh")
    unresolved_invalid = [r for r in invalid if (r["dataset"], r["method"], int(r["seed"])) not in selected]
    if args.require_complete:
        assert not missing, f"Missing baseline seed runs: {missing}"
        assert not missing_fresh, f"Missing fresh R seed0 checks: {missing_fresh}"
        assert not unresolved_invalid, f"Unresolved failed attempts: {unresolved_invalid}"
        assert len(selected) == 400
    # HGB-ST repeats are the existing independently-audited full-model records.
    canonical = json.loads((ROOT / "results/revision_unified_20261208/canonical_runs.json").read_text(encoding="utf-8"))
    canon = {r["dataset"]: r for r in canonical["runs"] if r["dataset"] in DATASETS}
    hgb_rows = [r for r in read_csv(ROOT / "results/ablation_validation_20260831_py314/per_run.csv")
                if r["dataset"] in DATASETS and r["variant"] == "full" and r["status"] == "completed"]
    assert len(hgb_rows) == 40
    for r in hgb_rows:
        d, seed = r["dataset"], int(r["clustering_seed"])
        selected[d, "HGB-ST", seed] = {
            "dataset": d, "method": "HGB-ST", "seed": seed, "status": "completed", "ARI": float(r["ARI"]), "NMI": float(r["NMI"]),
            "n_spots": int(float(r["n_spots"])), "target_k": canon[d]["target_k"], "predicted_k": int(float(r["predicted_spot_k"])),
            "runtime_seconds": float(r["runtime_seconds"]), "prediction_path": canon[d]["prediction_path"] if seed == 0 else "",
            "config_path": canon[d]["frozen_config_path"], "source_group": "existing_HGB_ST_10seed_audit",
            "prediction_sha256": canon[d]["sha256"]["prediction"] if seed == 0 else "", "config_sha256": canon[d]["sha256"]["config"],
            "warnings": "Original HGB-ST nonzero-seed predictions were not retained; metrics and frozen-profile audits are retained.", "reused_legacy_seed0": "True",
        }
    all_rows = [selected[k] for k in sorted(selected)]
    verified_predictions = 0
    if args.verify_predictions:
        import pandas as pd
        from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
        references = {
            "Human_Breast_Cancer": "results/external_official_benchmark_20260811/predictions/Leiden/Human_Breast_Cancer.csv",
            "Mouse_Brain_Anterior_K52": "results/mouse_brain_anterior_52_20260812/predictions/Leiden/Mouse_Brain_Anterior.csv",
            "MOSTA_E9.5_E1S1": "results/external_official_benchmark_20260811/predictions/Leiden/MOSTA_E9.5_E1S1.csv",
            "STARmap_visual_cortex": "results/external_official_benchmark_20260811/predictions/Leiden/STARmap_visual_cortex.csv",
        }
        refs = {d: pd.read_csv(ROOT / path, dtype={"spot": str}).set_index("spot")["ground"] for d, path in references.items()}
        truth_hashes = {d: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for d, path in references.items()}
        cache_path = OUT / "independent_score_cache.json"
        cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        for r in all_rows:
            if not r["prediction_path"]:
                continue
            path = ROOT / r["prediction_path"]
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            cache_key = r["prediction_path"] + "|" + digest + "|" + truth_hashes[r["dataset"]]
            if r["prediction_sha256"]:
                assert digest == r["prediction_sha256"]
            r["prediction_sha256"] = digest
            if cache_key in cache:
                saved = cache[cache_key]
                assert abs(saved["ARI"] - r["ARI"]) < 1e-12 and abs(saved["NMI"] - r["NMI"]) < 1e-12
                verified_predictions += 1
                continue
            data = pd.read_csv(path, dtype={"spot": str})
            assert not data.spot.duplicated().any() and set(data.spot) == set(refs[r["dataset"]].index)
            truth = refs[r["dataset"]].reindex(data.spot)
            column = "prediction" if "prediction" in data else "hgb_st_cluster"
            ar = adjusted_rand_score(truth, data[column])
            nm = normalized_mutual_info_score(truth, data[column], average_method="arithmetic")
            assert abs(ar - r["ARI"]) < 1e-12 and abs(nm - r["NMI"]) < 1e-12, (r, ar, nm)
            cache[cache_key] = {"ARI": float(ar), "NMI": float(nm), "n_spots": len(data)}
            verified_predictions += 1
        atomic_json(cache_path, cache)
    grouped = defaultdict(list)
    for r in all_rows:
        grouped[r["dataset"], r["method"]].append(r)
    summary = []
    for (dataset, method), rows in sorted(grouped.items()):
        seeds = sorted(r["seed"] for r in rows)
        assert len(seeds) == len(set(seeds))
        entry = {"dataset": dataset, "method": method, "n_seeds": len(rows), "seeds": ",".join(map(str, seeds)), "complete_10_seeds": seeds == list(range(10))}
        for metric in ["ARI", "NMI"]:
            values = [r[metric] for r in rows]
            entry[metric + "_mean"] = statistics.fmean(values)
            entry[metric + "_std"] = statistics.stdev(values) if len(values) > 1 else ""
        summary.append(entry)
    seed0 = [r for r in all_rows if r["seed"] == 0]
    progress = {"group_rows": counts, "baseline_seed_runs": 400 - len(missing), "baseline_seed_runs_required": 400,
                "baseline_complete_10seed_groups": sum(x["complete_10_seeds"] for x in summary if x["method"] != "HGB-ST"),
                "fresh_R_seed0_complete": 12 - len(missing_fresh), "all_complete": not missing and not missing_fresh and not unresolved_invalid,
                "missing_baseline_runs": missing, "missing_fresh_R_seed0": missing_fresh, "invalid_status_rows": invalid,
                "unresolved_invalid_status_rows": unresolved_invalid,
                "verified_saved_predictions": verified_predictions, "R_seed0_overrides": overridden}
    atomic_csv(OUT / "all_runs.csv", all_rows)
    atomic_csv(OUT / "all_summary.csv", summary)
    atomic_json(OUT / "all_seed0_manifest.json", {"complete_44_seed0_runs": len(seed0) == 44 and not missing_fresh,
                                                "runs": seed0, "note": "Seed-0 maps are individual runs; tables report ten-seed means and sample SD."})
    atomic_json(OUT / "aggregation_progress.json", progress)
    print(json.dumps({k: v for k, v in progress.items() if k not in ["missing_baseline_runs", "missing_fresh_R_seed0", "invalid_status_rows", "R_seed0_overrides"]}, indent=2))


if __name__ == "__main__":
    main()

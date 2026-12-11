"""Freeze, execute, and score the 120 R baseline repetitions (seeds 0--9).

Historical seed zero is reused only after input identifiers, K, method profile,
and independently recomputed metrics agree. All other runs use unchanged native
models; no original results, inputs, figures, or manuscript files are edited.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CODE = Path(__file__).resolve().parent
OUT = ROOT / "results/baseline_10seed_unified_20261208/r_methods"
R_PREFIX = ROOT / ".venvs/dlpfc_r44"
R_SCRIPT = R_PREFIX / "Scripts/Rscript.exe"
EXT = ROOT / "results/external_official_benchmark_20260811"
MBA = ROOT / "results/mouse_brain_anterior_52_20260812"
NONVIS = ROOT / "results/bayesspace_nonvisium_20261204"
DATASETS = ["Human_Breast_Cancer", "Mouse_Brain_Anterior_K52", "MOSTA_E9.5_E1S1", "STARmap_visual_cortex"]
METHODS = ["BayesSpace", "BASS", "DR-SC"]


def relative(p: Path) -> str:
    return p.resolve().relative_to(ROOT).as_posix()


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def r_env() -> dict:
    env = os.environ.copy()
    env.update({"R_HOME": (R_PREFIX / "lib/R").as_posix(),
                "R_LIBS": (R_PREFIX / "lib/R/library").as_posix(),
                "LANG": "English_United States.utf8", "LC_ALL": "English_United States.utf8",
                "LC_CTYPE": "English_United States.utf8", "R_ENABLE_JIT": "0",
                "R_DEFAULT_PACKAGES": "NULL", "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    bins = [R_PREFIX / p for p in ["Library/bin", "Library/mingw-w64/bin", "lib/R/bin/x64", "Scripts", "."]]
    env["PATH"] = os.pathsep.join(map(str, bins)) + os.pathsep + env.get("PATH", "")
    return env


def probe() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "environment.log").open("w", encoding="utf-8") as log:
        result = subprocess.run([str(R_SCRIPT), "--vanilla", relative(CODE / "r_environment.R")],
                                cwd=ROOT, env=r_env(), stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    if result.returncode:
        raise RuntimeError("R environment check failed; see " + relative(OUT / "environment.log"))
    print((OUT / "environment.log").read_text(encoding="utf-8", errors="replace"), flush=True)


def definitions() -> list[dict]:
    jobs = []
    hash_cache = {}
    for dataset in DATASETS:
        is_mba = dataset == "Mouse_Brain_Anterior_K52"
        key = "Mouse_Brain_Anterior" if is_mba else dataset
        origin = MBA if is_mba else EXT
        for method in METHODS:
            nonvis_bayes = method == "BayesSpace" and dataset in ["MOSTA_E9.5_E1S1", "STARmap_visual_cortex"]
            input_dir = NONVIS / "inputs" / dataset if nonvis_bayes else origin / "r_inputs" / key
            files = ["metadata.csv", "pca50.csv.gz"]
            if method == "DR-SC":
                files.append("expression_genes_by_spots.mtx.gz")
            if nonvis_bayes:
                files += ["neighbors_zero_based.csv", "protocol.json"]
            file_proof = {}
            for name in files:
                p = input_dir / name
                assert p.exists(), p
                if p not in hash_cache:
                    hash_cache[p] = sha(p)
                file_proof[name] = {"path": relative(p), "sha256": hash_cache[p]}
            if method == "BayesSpace":
                profile = {"dimensions": 15, "model": "t", "precision": "equal",
                           "nrep": 2000, "burn_in": 400, "thin": 100, "initialization": "mclust EEE",
                           "mode": "native_Visium", "platform_selector": "Visium", "gamma": 3,
                           "save_chain": False}
                if nonvis_bayes:
                    approved = read_json(input_dir / "protocol.json")
                    profile.update({"mode": approved["mode"], "platform_selector": "ST",
                                    "gamma": 2, "save_chain": True, "graph": approved["adjacency_rule"]})
                    pca_original = EXT / "r_inputs" / dataset / "pca50.csv.gz"
                    assert sha(pca_original) == sha(input_dir / "pca50.csv.gz")
                    for name in ["metadata.csv", "pca50.csv.gz"]:
                        # Approved protocol hashes refer to the original frozen
                        # metadata/PCA, before native-ST coordinate normalization.
                        original = EXT / "r_inputs" / dataset / name
                        assert sha(original) == approved["source_sha256"][name]
                original_script = ROOT / ("benchmarks/bayesspace_nonvisium_20261204/run.R" if nonvis_bayes else
                                           "benchmarks/mouse_brain_52_20260812/run_r_method_k52.R" if is_mba else
                                           "benchmarks/external_official_20260811/run_r_method.R")
            elif method == "BASS":
                profile = {"dimensions": 20, "k": 6, "burn_in": 2000, "nsample": 5000,
                           "beta_method": "SW", "initialization": "mclust",
                           "adjustLS": False, "mba_mclust_fallback": is_mba,
                           "fallback_rule": "probe mclust EEE; use kmeans only if classification unavailable" if is_mba else None}
                original_script = ROOT / ("benchmarks/mouse_brain_52_20260812/run_r_method_k52.R" if is_mba else
                                           "benchmarks/external_official_20260811/run_r_method.R")
            else:
                profile = {"n_features": 500, "gene_selection": "largest variance in fixed shared expression",
                           "dimensions": 15, "approxPCA": True, "coreNum": 1,
                           "adjacency": "getAdj_reg(Visium)" if dataset in DATASETS[:2] else "getAdj_auto(physical coordinates)"}
                original_script = ROOT / ("benchmarks/mouse_brain_52_20260812/run_r_method_k52.R" if is_mba else
                                           "benchmarks/external_official_20260811/run_r_method.R")
            legacy = NONVIS / "runs/seed0" / (dataset + ".csv") if nonvis_bayes else origin / "r_native" / method / (key + ".csv")
            legacy_details = NONVIS / "runs/seed0" / (dataset + ".json") if nonvis_bayes else origin / "r_native_results/predictions" / method / (key + ".json")
            for seed in range(10):
                folder = OUT / dataset / method / f"seed{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                job = {"method": method, "dataset": dataset, "seed": seed,
                       "input_dir": relative(input_dir), "input_files": file_proof,
                       "profile": profile, "output_dir": relative(folder),
                       "shared_preprocessing": "Frozen original external-benchmark PCA/expression; not recomputed per seed or selected by labels",
                       "seed_position": "immediately before sampler" if nonvis_bayes else "before method package loading, as original script",
                       "original_profile_script": {"path": relative(original_script), "sha256": sha(original_script)},
                       "runner": {"path": relative(CODE / "r_run.R"), "sha256": sha(CODE / "r_run.R")},
                       "legacy_seed0": {"prediction": relative(legacy), "details": relative(legacy_details)} if seed == 0 else None,
                       "threads_per_process": 1, "requested_repetitions": 10}
                existing = folder / "config.json"
                if existing.exists():
                    assert read_json(existing) == job, "Frozen job configuration changed: " + str(folder)
                else:
                    write_json(existing, job)
                jobs.append(job)
    write_json(OUT / "protocol.json", {"seeds": list(range(10)), "methods": METHODS, "datasets": DATASETS,
                                     "n_planned_runs": 120, "configuration_frozen": True,
                                     "aggregation": "arithmetic mean and sample standard deviation ddof=1 over ten successful seed runs",
                                     "reference_use": "known K, post-run ARI/NMI only; no parameter or seed selection",
                                     "failures": "explicitly recorded; never replaced by zero or fabricated repeats",
                                     "BayesSpace_caveat": "finite compute-bounded chains; no convergence claim; STARmap is explicitly spatial-graph adaptation"})
    return jobs


def evaluate(job: dict, result: dict) -> dict:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    folder = ROOT / job["output_dir"]
    pred = pd.read_csv(folder / "predictions.csv", dtype={"spot": str})
    meta = pd.read_csv(ROOT / job["input_dir"] / "metadata.csv", dtype={"spot": str})
    assert not pred.spot.duplicated().any() and set(pred.spot) == set(meta.spot)
    aligned = pred.set_index("spot").reindex(meta.spot)
    labels = aligned.prediction.to_numpy()
    assert np.isfinite(labels).all() and len(labels) == len(meta)
    ari = float(adjusted_rand_score(meta.ground, labels))
    nmi = float(normalized_mutual_info_score(meta.ground, labels, average_method="arithmetic"))
    row = {"dataset": job["dataset"], "method": job["method"], "seed": job["seed"],
           "status": "success", "ARI": ari, "NMI": nmi, "n_spots": len(meta),
           "target_k": int(meta.target_k.iloc[0]), "predicted_k": int(np.unique(labels).size),
           "runtime_seconds": result["runtime_seconds"], "reused_legacy_seed0": bool(result.get("reused_legacy_seed0", False)),
           "warnings": result.get("warnings"), "predictions_sha256": sha(folder / "predictions.csv"),
           "config_sha256": sha(folder / "config.json"), "config_path": relative(folder / "config.json"),
           "prediction_path": relative(folder / "predictions.csv"), "run_result_path": relative(folder / "run_result.json")}
    write_json(folder / "metrics.json", row)
    return row


def reuse_zero(job: dict) -> None:
    import numpy as np
    import pandas as pd
    folder = ROOT / job["output_dir"]
    if (folder / "metrics.json").exists():
        return
    source = ROOT / job["legacy_seed0"]["prediction"]
    details_source = ROOT / job["legacy_seed0"]["details"]
    details = read_json(details_source)
    pred = pd.read_csv(source, dtype={"spot": str})
    meta = pd.read_csv(ROOT / job["input_dir"] / "metadata.csv", dtype={"spot": str})
    assert not pred.spot.duplicated().any() and set(pred.spot) == set(meta.spot)
    k = int(meta.target_k.iloc[0])
    assert int(details["seed"]) == 0 and int(details["target_k"]) == k
    if "target_k" in pred:
        assert set(pred.target_k) == {k}
    p = job["profile"]
    check = {"dimensions": p["dimensions"]}
    if job["method"] == "BayesSpace":
        check.update({"nrep": 2000, "burn_in": 400})
        if p["mode"] != "native_Visium":
            check.update({"thin": 100, "gamma": 2})
            assert details["mode"] == p["mode"] and details["package_namespace_unchanged"]
    elif job["method"] == "BASS":
        check.update({"burn_in": 2000, "nsample": 5000})
        if p["mba_mclust_fallback"]:
            assert set(pred.initialization) == {"kmeans"}
    else:
        check.update({"n_features": 500})
    for name, value in check.items():
        assert details[name] == value, (job["method"], name, details.get(name), value)
        if name in pred:
            assert np.all(pred[name].to_numpy() == value)
    shutil.copy2(source, folder / "predictions.csv")
    result = {"status": "success", "method": job["method"], "dataset": job["dataset"], "seed": 0,
              "runtime_seconds": float(details["runtime_seconds"]), "reused_legacy_seed0": True,
              "legacy_prediction_source": relative(source), "legacy_prediction_sha256": sha(source),
              "legacy_details_source": relative(details_source), "legacy_details_sha256": sha(details_source),
              "verified_input_files": job["input_files"], "verified_profile": p,
              "warnings": None, "warning_capture": "historical per-run warnings not available; no warning-free claim",
              "legacy_details": details}
    write_json(folder / "run_result.json", result)
    row = evaluate(job, result)
    for metric in ["ARI", "NMI"]:
        if metric in details:
            assert abs(row[metric] - details[metric]) < 1e-12
    (folder / "run.log").write_text("Reused verified historical seed 0.\nPrediction source: " + relative(source) +
                                    "\nWarnings from the historical run are not available in this archive.\n", encoding="utf-8")
    print("REUSED", job["dataset"], job["method"], "ARI", row["ARI"], "NMI", row["NMI"], flush=True)


def execute(job: dict) -> dict:
    folder = ROOT / job["output_dir"]
    for entry in job["input_files"].values():
        assert sha(ROOT / entry["path"]) == entry["sha256"], "Frozen input changed"
    print("START", job["dataset"], job["method"], "seed", job["seed"], flush=True)
    started = time.time()
    with (folder / "run.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen([str(R_SCRIPT), "--vanilla", relative(CODE / "r_run.R"), relative(folder / "config.json")],
                                   cwd=ROOT, env=r_env(), stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        write_json(folder / "process.json", {"pid": process.pid, "started_utc": datetime.now(timezone.utc).isoformat()})
        returncode = process.wait()
    path = folder / "run_result.json"
    result = read_json(path) if path.exists() else {"status": "failed", "error": "R exited without result JSON", "runtime_seconds": time.time()-started}
    result["exit_code"] = returncode
    if returncode or result["status"] != "success":
        result["status"] = "failed"
        write_json(path, result)
        print("FAILED", job["dataset"], job["method"], job["seed"], result.get("error"), flush=True)
        return {"dataset": job["dataset"], "method": job["method"], "seed": job["seed"], **result}
    row = evaluate(job, result)
    print("DONE", job["dataset"], job["method"], "seed", job["seed"],
          "ARI", f"{row['ARI']:.9f}", "NMI", f"{row['NMI']:.9f}",
          "seconds", round(time.time()-started, 1), "warnings", len(result.get("warnings", [])), flush=True)
    return row


def summarize(jobs: list[dict]) -> None:
    import pandas as pd
    rows = []
    failures = []
    pending = []
    for job in jobs:
        folder = ROOT / job["output_dir"]
        if (folder / "metrics.json").exists():
            rows.append(read_json(folder / "metrics.json"))
        elif (folder / "run_result.json").exists():
            failures.append({"dataset": job["dataset"], "method": job["method"], "seed": job["seed"],
                             **read_json(folder / "run_result.json")})
        else:
            pending.append({"dataset": job["dataset"], "method": job["method"], "seed": job["seed"]})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame.to_csv(OUT / "runs.csv", index=False)
        summary = frame.groupby(["dataset", "method"]).agg(
            n_success=("seed", "count"), ARI_mean=("ARI", "mean"), ARI_sd=("ARI", "std"),
            NMI_mean=("NMI", "mean"), NMI_sd=("NMI", "std"), runtime_mean=("runtime_seconds", "mean")).reset_index()
        summary["complete_10_seeds"] = summary.n_success == 10
        summary.to_csv(OUT / "summary.csv", index=False)
    write_json(OUT / "failures.json", {"failures": failures})
    write_json(OUT / "progress.json", {"updated_utc": datetime.now(timezone.utc).isoformat(),
               "n_planned": len(jobs), "n_success": len(rows), "n_failed": len(failures),
               "n_pending_or_running": len(pending), "complete": len(rows) == 120,
               "pending_or_running": pending})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    probe()
    if args.probe_only:
        return
    jobs = definitions()
    for job in jobs:
        if job["seed"] == 0:
            reuse_zero(job)
    summarize(jobs)
    if args.summary_only:
        return
    pending = [j for j in jobs if not (ROOT / j["output_dir"] / "metrics.json").exists()]
    if args.smoke_only:
        pending = [j for j in pending if j["dataset"] == "STARmap_visual_cortex" and j["method"] == "DR-SC" and j["seed"] == 1]
    # Longest expected jobs first improves eight-worker load balance.
    cost = {"BayesSpace": {"MOSTA_E9.5_E1S1":528, "Human_Breast_Cancer":438, "Mouse_Brain_Anterior_K52":253, "STARmap_visual_cortex":70},
            "BASS": {"MOSTA_E9.5_E1S1":376, "Human_Breast_Cancer":171, "Mouse_Brain_Anterior_K52":170, "STARmap_visual_cortex":33},
            "DR-SC": {"Mouse_Brain_Anterior_K52":107, "Human_Breast_Cancer":50, "MOSTA_E9.5_E1S1":22, "STARmap_visual_cortex":3}}
    pending.sort(key=lambda j: (-cost[j["method"]][j["dataset"]], j["seed"]))
    print("Running", len(pending), "new seed jobs with", args.workers, "workers and one BLAS/OMP thread each", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(execute, job): job for job in pending}
        for future in as_completed(tasks):
            job = tasks[future]
            try:
                future.result()
            except Exception as error:
                write_json(ROOT / job["output_dir"] / "run_result.json",
                           {"status":"failed", "dataset":job["dataset"], "method":job["method"], "seed":job["seed"],
                            "error":str(error), "runtime_seconds":None})
                print("DISPATCH FAILURE", job["dataset"], job["method"], job["seed"], repr(error), flush=True)
            summarize(jobs)
    summarize(jobs)
    print(read_json(OUT / "progress.json"), flush=True)


if __name__ == "__main__":
    main()

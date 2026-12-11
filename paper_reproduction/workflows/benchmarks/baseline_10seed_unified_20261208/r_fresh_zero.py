"""Disjoint fresh seed-zero branch; never changes the live ten-seed queue.

The final aggregation should replace legacy seed-zero rows by these twelve
current-environment repetitions, retaining the old rows as historical evidence.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r_dispatch as core

OUT = core.OUT / "r_seed0_fresh"


def summarize(jobs: list[dict]) -> None:
    import pandas as pd
    rows = []
    failures = []
    comparisons = []
    for job in jobs:
        folder = core.ROOT / job["output_dir"]
        if (folder / "metrics.json").exists():
            row = core.read_json(folder / "metrics.json")
            rows.append(row)
            old_path = core.OUT / job["dataset"] / job["method"] / "seed0/metrics.json"
            old = core.read_json(old_path)
            a = pd.read_csv(core.ROOT / row["prediction_path"], dtype={"spot": str}).set_index("spot").prediction
            b = pd.read_csv(core.ROOT / old["prediction_path"], dtype={"spot": str}).set_index("spot").prediction.reindex(a.index)
            from sklearn.metrics import adjusted_rand_score
            comparisons.append({"dataset": job["dataset"], "method": job["method"], "seed": 0,
                                "fresh_ARI": row["ARI"], "legacy_ARI": old["ARI"],
                                "ARI_difference": row["ARI"]-old["ARI"],
                                "fresh_NMI": row["NMI"], "legacy_NMI": old["NMI"],
                                "NMI_difference": row["NMI"]-old["NMI"],
                                "raw_label_agreement": float((a == b).mean()),
                                "partition_ARI_fresh_vs_legacy": float(adjusted_rand_score(a,b)),
                                "fresh_prediction_path": row["prediction_path"], "legacy_prediction_path":old["prediction_path"]})
        elif (folder / "run_result.json").exists():
            failures.append({"dataset":job["dataset"], "method":job["method"], **core.read_json(folder / "run_result.json")})
    if rows:
        pd.DataFrame(rows).to_csv(OUT / "runs.csv", index=False)
        pd.DataFrame(comparisons).to_csv(OUT / "comparison_to_legacy_seed0.csv", index=False)
    core.write_json(OUT / "progress.json", {"n_planned":12, "n_success":len(rows), "n_failed":len(failures),
                                          "complete":len(rows)==12, "failures":failures})


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    for dataset in core.DATASETS:
        for method in core.METHODS:
            source = core.OUT / dataset / method / "seed0/config.json"
            job = core.read_json(source)
            folder = OUT / dataset / method / "seed0"
            folder.mkdir(parents=True, exist_ok=True)
            job["output_dir"] = core.relative(folder)
            job["fresh_environment_seed0"] = True
            job["legacy_config_reference"] = core.relative(source)
            path = folder / "config.json"
            if path.exists():
                assert core.read_json(path) == job
            else:
                core.write_json(path, job)
            jobs.append(job)
    core.write_json(OUT / "protocol.json", {"purpose":"fresh current-environment seed0 override for all12R baseline cells",
                      "main_queue_unchanged":True, "seed":0, "workers":4, "threads_per_worker":1,
                      "configurations":"exact copied main-queue seed0 profiles/input hashes; only output path differs",
                      "aggregation_rule":"replace legacy0, do not add an eleventh repetition"})
    summarize(jobs)
    pending = [j for j in jobs if not (core.ROOT / j["output_dir"] / "metrics.json").exists()]
    cost = {"BayesSpace":530, "BASS":375, "DR-SC":100}
    pending.sort(key=lambda j: (-cost[j["method"]], 0 if j["dataset"]=="MOSTA_E9.5_E1S1" else 1))
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(core.execute, j):j for j in pending}
        for future in as_completed(futures):
            job = futures[future]
            try:
                future.result()
            except Exception as e:
                core.write_json(core.ROOT / job["output_dir"] / "run_result.json",
                                {"status":"failed", "dataset":job["dataset"], "method":job["method"], "seed":0,
                                 "error":str(e), "runtime_seconds":None})
                print("FRESH0 DISPATCH FAILURE", job["dataset"],job["method"],repr(e),flush=True)
            summarize(jobs)
    summarize(jobs)
    print(core.read_json(OUT / "progress.json"),flush=True)


if __name__ == "__main__":
    main()

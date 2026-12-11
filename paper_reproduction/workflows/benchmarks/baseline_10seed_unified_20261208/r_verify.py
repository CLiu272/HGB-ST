"""Independently verify all current-environment R runs after both queues finish."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r_dispatch as core


def printed_warning_audit(log_path: Path) -> dict:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    convergence = re.compile(r"converg", re.IGNORECASE)
    negative = re.compile(r"\b(?:not|no|never|cannot|unable|fail\w*)\b|n['’]t|non[-\s]?convergen", re.IGNORECASE)
    warning = re.compile(r"\bwarning\b", re.IGNORECASE)
    conv = [(i+1, line.strip()) for i,line in enumerate(lines) if convergence.search(line)]
    nconv = [(i,line) for i,line in conv if negative.search(line)]
    printed = [(i+1, line.strip()) for i,line in enumerate(lines) if warning.search(line)]
    return {"log_path":core.relative(log_path), "log_sha256":core.sha(log_path),
            "all_convergence_mention_count":len(conv),
            "all_convergence_mentions":[{"line":i,"text":line,
                "polarity":"negative" if negative.search(line) else "positive-or-informational"} for i,line in conv],
            "printed_nonconvergence_count":len(nconv),
            "printed_nonconvergence_examples":[{"line":i,"text":line,
                 "classification":"BASS Potts beta parameter burn-in diagnostic" if "beta" in line.lower() and "burnin" in line.lower()
                                  else "printed non-convergence diagnostic; phase not inferred"} for i,line in nconv[:20]],
            "printed_warning_count":len(printed),
            "printed_warning_examples":[{"line":i,"text":line} for i,line in printed[:20]]}


def fingerprint() -> dict:
    paths = []
    for name in ["BayesSpace", "BASS", "mclust", "Rcpp", "irlba"]:
        root = core.R_PREFIX / "lib/R/library" / name
        paths += list(root.glob("libs/**/*.dll"))
        paths += list((root / "R").glob("*.rdb"))
        paths += list((root / "R").glob("*.rdx"))
        paths += [root / "DESCRIPTION"]
    paths += [core.ROOT / "third_party/dlpfc_benchmarks/DR.SC" / p
              for p in ["src/DR.SC.dll", "R/main.R", "R/RcppExports.R"]]
    paths += [HERE / "r_run.R"]
    return {core.relative(p): {"sha256": core.sha(p), "bytes": p.stat().st_size,
                              "mtime_utc": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()}
            for p in sorted(set(paths))}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-only", action="store_true")
    args = parser.parse_args()
    checkpoint = core.OUT / "library_fingerprint_checkpoint.json"
    current = fingerprint()
    if not checkpoint.exists():
        core.write_json(checkpoint, {"observed_utc":datetime.now(timezone.utc).isoformat(), "files":current,
                                    "note":"Read-only native-library/code snapshot during the experiment; per-run sessionInfo separately records loaded versions."})
    previous = core.read_json(checkpoint)["files"]
    assert current == previous, "A native library or frozen model runner changed during repetitions"
    if args.snapshot_only:
        print("Native-library/code checkpoint verified:", len(current), "files", flush=True)
        return
    import numpy as np
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    fresh = core.OUT / "r_seed0_fresh"
    main_progress = core.read_json(core.OUT / "progress.json")
    assert main_progress["n_pending_or_running"] == 0
    assert core.read_json(fresh / "progress.json")["complete"]
    main_rows = pd.read_csv(core.OUT / "runs.csv")
    zero_rows = pd.read_csv(fresh / "runs.csv")
    recovery = core.OUT / "recovery"
    recovered = pd.read_csv(recovery / "runs.csv") if (recovery / "runs.csv").exists() else pd.DataFrame()
    assert len(main_rows) == main_progress["n_success"] and len(zero_rows) == 12
    assert len(main_rows) + main_progress["n_failed"] == 120
    if main_progress["n_failed"]:
        failure_rows = core.read_json(core.OUT / "failures.json")["failures"]
        failed_keys = {(x["dataset"],x["method"],x["seed"]) for x in failure_rows}
        recovered_keys = set(zip(recovered.dataset,recovered.method,recovered.seed))
        assert failed_keys == recovered_keys
        assert core.read_json(recovery / "audit.json")["all_nine_accepted_paths_and_RNG_exactly_identical"]
        assert core.read_json(recovery / "drsc_audit.json")["all39accepted_graphs_and_RNG_exactly_identical"]
    assert (zero_rows.seed == 0).all() and not zero_rows.reused_legacy_seed0.any()
    rows = pd.concat([zero_rows, main_rows[main_rows.seed != 0], recovered], ignore_index=True)
    assert len(rows) == 120 and not rows.duplicated(["dataset","method","seed"]).any()
    summaries, warnings, all_log_audits = [], [], []
    hash_cache = {}
    for (dataset, method), group in rows.groupby(["dataset","method"]):
        assert set(group.seed) == set(range(10)) and len(group) == 10
        common_profile = None
        common_inputs = None
        y0 = None
        partition_agreements = []
        for row in group.sort_values("seed").itertuples():
            config_path = core.ROOT / row.config_path
            config = core.read_json(config_path)
            assert config["seed"] == row.seed and config["method"] == method and config["dataset"] == dataset
            assert core.sha(config_path) == row.config_sha256
            assert config["runner"]["sha256"] == core.sha(core.ROOT / config["runner"]["path"])
            if "recovery_runner" in config:
                assert config["recovery_runner"]["sha256"] == core.sha(core.ROOT / config["recovery_runner"]["path"])
                assert config["recovery_policy"]["sha256"] == core.sha(core.ROOT / config["recovery_policy"]["path"])
                policy = core.read_json(core.ROOT / config["recovery_policy"]["path"])
                assert policy["guard_source"]["sha256"] == core.sha(core.ROOT / policy["guard_source"]["path"])
            if common_profile is None:
                common_profile, common_inputs = config["profile"], config["input_files"]
            else:
                assert config["profile"] == common_profile and config["input_files"] == common_inputs
            for value in config["input_files"].values():
                path = core.ROOT / value["path"]
                if path not in hash_cache:
                    hash_cache[path] = core.sha(path)
                assert hash_cache[path] == value["sha256"]
            pred_path = core.ROOT / row.prediction_path
            assert core.sha(pred_path) == row.predictions_sha256
            pred = pd.read_csv(pred_path, dtype={"spot":str}).set_index("spot")
            meta = pd.read_csv(core.ROOT / config["input_dir"] / "metadata.csv", dtype={"spot":str})
            assert set(pred.index) == set(meta.spot) and not pred.index.duplicated().any()
            y = pred.reindex(meta.spot).prediction.to_numpy()
            assert abs(adjusted_rand_score(meta.ground, y)-row.ARI) < 1e-12
            assert abs(normalized_mutual_info_score(meta.ground, y, average_method="arithmetic")-row.NMI) < 1e-12
            result = core.read_json(core.ROOT / row.run_result_path)
            assert result["status"] == "success" and result["seed"] == row.seed
            assert result["R_version"] == core.read_json(core.OUT / "environment.json")["R"]
            assert result["thread_budget"] == {"OMP":"1", "BLAS":"1"}
            if method in ["BayesSpace", "BASS"]:
                assert result["effective_profile"]["package_version"] == core.read_json(core.OUT / "environment.json")["packages"][method]
            if y0 is None:
                y0 = y
            partition_agreements.append(float(adjusted_rand_score(y0,y)))
            w = result.get("warnings", [])
            w = [w] if isinstance(w, str) else w
            log_audit = printed_warning_audit((core.ROOT / row.run_result_path).parent / "run.log")
            entry = {"dataset":dataset,"method":method,"seed":row.seed,
                     "R_warning_conditions":w,"run_result_path":row.run_result_path,**log_audit,
                     "score_retained":True,"run_status":"success"}
            all_log_audits.append(entry)
            if w or log_audit["printed_warning_count"] or log_audit["printed_nonconvergence_count"]:
                warnings.append(entry)
        summaries.append({"dataset":dataset,"method":method,"n_success":10,
                          "ARI_mean":float(np.mean(group.ARI)), "ARI_sd":float(np.std(group.ARI,ddof=1)),
                          "NMI_mean":float(np.mean(group.NMI)), "NMI_sd":float(np.std(group.NMI,ddof=1)),
                          "complete_10_seeds":True,"all_predictions_same_partition_as_seed0":all(x==1 for x in partition_agreements),
                          "min_partition_ARI_vs_seed0":min(partition_agreements),
                          "fresh_seed0_override":True})
    rows.sort_values(["dataset","method","seed"]).to_csv(core.OUT / "runs_current_environment.csv",index=False)
    pd.DataFrame(summaries).to_csv(core.OUT / "summary_current_environment.csv",index=False)
    core.write_json(core.OUT / "warnings_current_environment.json", {
        "runs_with_warnings_or_nonconvergence_messages":warnings,
        "all_120_log_audits":all_log_audits,
        "policy":"R warning conditions and printed stdout/stderr messages are recorded separately. Valid finite native outputs remain scored; no model/iteration changes or exclusions are made because of these messages. Ten repetitions are not evidence of MCMC convergence."})
    core.write_json(core.OUT / "audit_current_environment.json", {"n_success":120,"n_cells":12,"seeds":list(range(10)),
                   "fresh_current_environment_seed0":True,"legacy_seed0_retained_but_excluded_from_current_statistics":True,
                   "raw_native_failed_attempts_retained":main_progress["n_failed"],
                   "same_seed_numerical_validity_recovery_rows":len(recovered),
                   "declared_uniform_recovery_policies":[core.relative(recovery/"uniform_policy.json"),core.relative(recovery/"drsc_uniform_policy.json")],
                   "all_predictions_metrics_hashes_recomputed":True,"within_cell_profiles_and_inputs_equal":True,
                   "R_versions_and_native_package_versions_equal":True,"native_library_and_runner_files_unchanged":True,
                   "standard_deviation_ddof":1,"n_runs_with_warnings":len(warnings),
                   "n_runs_with_R_warning_conditions":sum(bool(x["R_warning_conditions"]) for x in all_log_audits),
                   "n_runs_with_printed_warning_text":sum(x["printed_warning_count"]>0 for x in all_log_audits),
                   "n_runs_with_printed_nonconvergence_text":sum(x["printed_nonconvergence_count"]>0 for x in all_log_audits),
                   "all_120_stdout_stderr_logs_scanned":True,
                   "warning_outputs_retained":True,"library_fingerprint":core.relative(checkpoint)})
    print(pd.DataFrame(summaries).to_string(index=False),flush=True)
    print("AUDIT PASS: 120 current-environment R baseline runs, 12 complete 10-seed cells.",flush=True)


if __name__ == "__main__":
    main()

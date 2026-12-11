"""Preserve the real failed BASS8 attempt; recover its invalid native initializer.

Four disjoint processes: one native recovery sampler plus three initializer-only
equivalence workers. No live/frozen model code, package, or accepted run changes.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r_dispatch as core
from r_verify import fingerprint

OUT = core.OUT / "recovery"
DATASET = "Mouse_Brain_Anterior_K52"


def init_check(seed):
    source = core.OUT / DATASET / "BASS" / f"seed{seed}/config.json"
    dest = OUT / "initialization_checks" / f"seed{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "run.log").open("w",encoding="utf-8") as log:
        p = subprocess.run([str(core.R_SCRIPT),"--vanilla",core.relative(HERE / "r_bass_init_check.R"),
                            core.relative(source),core.relative(dest)],cwd=core.ROOT,env=core.r_env(),
                            stdout=log,stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=="win32" else 0)
    if p.returncode:
        raise RuntimeError(f"Initializer equivalence failed for seed{seed}; see {core.relative(dest/'run.log')}")
    result = core.read_json(dest / "result.json")
    result["input_config_sha256"] = core.sha(source)
    result["native_initialization_sha256"] = core.sha(dest / "native_initialization.rds")
    result["guarded_initialization_sha256"] = core.sha(dest / "guarded_initialization.rds")
    core.write_json(dest / "result.json",result)
    print("INIT EQUIVALENCE",seed,result,flush=True)
    return result


def recover(job):
    folder = core.ROOT / job["output_dir"]
    started = time.time()
    with (folder / "run.log").open("w",encoding="utf-8") as log:
        p = subprocess.run([str(core.R_SCRIPT),"--vanilla",core.relative(HERE / "r_bass_recover.R"),
                            core.relative(folder / "config.json")],cwd=core.ROOT,env=core.r_env(),
                            stdout=log,stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=="win32" else 0)
    result = core.read_json(folder / "run_result.json")
    result["exit_code"] = p.returncode
    if p.returncode or result["status"] != "success":
        result["status"]="failed"
        core.write_json(folder / "run_result.json",result)
        raise RuntimeError("BASS8 recovery did not finish successfully; failed recovery output retained")
    core.write_json(folder / "run_result.json",result)
    row = core.evaluate(job,result)
    row["recovery_of"] = job["recovery_of"]
    row["numerical_validity_policy"] = core.relative(OUT / "uniform_policy.json")
    core.write_json(folder / "metrics.json",row)
    import pandas as pd
    pd.DataFrame([row]).to_csv(OUT / "runs.csv",index=False)
    print("RECOVERY SUCCESS",row,"wall_seconds",round(time.time()-started,1),flush=True)
    return row


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    failed = core.OUT / DATASET / "BASS/seed8"
    assert core.read_json(failed / "run_result.json")["status"] == "failed"
    original = core.read_json(failed / "config.json")
    policy = {"scope":{"dataset":DATASET,"method":"BASS","seeds":list(range(10)),"fresh_seed0_included":True},
              "intent":"extend the existing unavailable-mclust numerical fallback to the actual native returned initializers",
              "validity":"init_c and init_z each contain N finite in-range labels; init_mu is finite J by C",
              "valid_paths":"native expressions and original initializer/sampler RNG stream unchanged",
              "invalid_mclust":"restore pre-BASS.run RNG, use the unchanged native kmeans initializer and sampler",
              "model_parameters":"C=R=52,k=6,20 frozen PCs,burnin=2000,nsample=5000,beta_method=SW,adjustLS=FALSE; no reference scoring in fallback",
              "failure_retention":{"directory":core.relative(failed),"log_sha256":core.sha(failed/'run.log'),
                                    "run_result_sha256":core.sha(failed/'run_result.json')},
              "evidence":"actual domain initializer was NULL before the first C++update_c; no burn-in/sampling iteration began",
              "native_package_modified":False,"frozen_runner_modified":False,
              "guard_source":{"path":core.relative(HERE/'r_bass_guard.R'),"sha256":core.sha(HERE/'r_bass_guard.R')}}
    core.write_json(OUT / "uniform_policy.json",policy)
    folder = OUT / DATASET / "BASS/seed8"
    folder.mkdir(parents=True,exist_ok=True)
    job = dict(original)
    job["output_dir"] = core.relative(folder)
    job["recovery_of"] = core.relative(failed)
    job["recovery_policy"] = {"path":core.relative(OUT/'uniform_policy.json'),"sha256":core.sha(OUT/'uniform_policy.json')}
    job["recovery_runner"] = {"path":core.relative(HERE/'r_bass_recover.R'),"sha256":core.sha(HERE/'r_bass_recover.R')}
    core.write_json(folder / "config.json",job)
    results=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks={pool.submit(recover,job):"sampler"}
        for seed in range(10):tasks[pool.submit(init_check,seed)]=seed
        for future in as_completed(tasks):
            result=future.result()
            if tasks[future]!="sampler":results.append(result)
    assert len(results)==10
    assert all(x["valid_path_initializer_and_rng_exactly_identical"] for x in results if x["native_initialization_valid"])
    invalid=[x for x in results if not x["native_initialization_valid"]]
    assert len(invalid)==1 and invalid[0]["seed"]==8 and invalid[0]["native_n_init_z"]==0
    assert fingerprint()==core.read_json(core.OUT/'library_fingerprint_checkpoint.json')["files"]
    core.write_json(OUT/'audit.json',{"n_initializer_equivalence_checks":10,
              "all_nine_accepted_paths_and_RNG_exactly_identical":True,
              "seed8_actual_initializer_failure_reproduced":True,"seed8_missing_initializer":"init_z length0",
              "pre_BASS_run_RNG_restored_before_native_kmeans":True,
              "native_sampler_and_hyperparameters_unchanged":True,"native_library_and_frozen_runner_fingerprints_unchanged":True,
              "failed_original_attempt_preserved":True,"successful_recovery_rows":1,
              "checks":sorted(results,key=lambda x:x['seed'])})
    print("RECOVERY AUDIT PASS: seed8 valid native result; all10initializer checks complete.",flush=True)


if __name__=="__main__":main()

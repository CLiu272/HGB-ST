"""Verify saved manuscript results without running models.

The default root is paper_reproduction, containing workflows and manuscript.
A report is written only when --report is supplied.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

DATASETS = ("Human_Breast_Cancer", "Mouse_Brain_Anterior_K52", "MOSTA_E9.5_E1S1", "STARmap_visual_cortex")
METHODS = ("Leiden", "UTAG", "BANKSY", "BayesSpace", "SpaGCN", "STAGATE", "GraphST", "MENDER", "BASS", "DR-SC", "HGB-ST")
ABLATION_DATASETS = ("DLPFC_151673", "Human_Breast_Cancer", "MOSTA_E9.5_E1S1", "Mouse_Brain_Anterior_K52", "STARmap_visual_cortex")
VARIANTS = ("direct_spot_clustering", "spatial_only_balls", "full")
NUMBER = re.compile(r"(?<![\d.])-?\d+\.\d{3}(?!\d)")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(snapshot: Path, raw: str) -> Path:
    path = (snapshot / raw).resolve()
    require(path.is_relative_to(snapshot.resolve()), f"Path escapes snapshot: {raw}")
    require(path.is_file(), f"Missing frozen file: {raw}")
    return path


def find_table(source: str, label: str, environment: str) -> str:
    pattern = re.escape("\\begin{" + environment + "}") + r".*?" + re.escape("\\end{" + environment + "}")
    matches = [m.group() for m in re.finditer(pattern, source, re.S) if "\\label{" + label + "}" in m.group()]
    require(len(matches) == 1, f"Expected exactly one table {label}; got {len(matches)}")
    return matches[0]


def compare_numbers(part: str, row: dict[str, str], metric: str, context: str) -> None:
    observed = NUMBER.findall(part)
    expected = [f"{float(row[metric + '_' + suffix]):.3f}" for suffix in ("mean", "std")]
    require(observed == expected, f"{context}: observed {observed}, expected {expected}")


def clustering_scores(truth: list[str], prediction: list[str]) -> tuple[float, float]:
    """Adjusted Rand index and arithmetic-mean NMI from a contingency table."""
    require(len(truth) == len(prediction) and bool(truth), "Empty or unequal label vectors")
    pairs = collections.Counter(zip(truth, prediction))
    rows = collections.Counter(truth)
    cols = collections.Counter(prediction)
    choose2 = lambda n: n * (n - 1) // 2
    index = sum(choose2(n) for n in pairs.values())
    row_sum = sum(choose2(n) for n in rows.values())
    col_sum = sum(choose2(n) for n in cols.values())
    total_pairs = choose2(len(truth))
    if total_pairs == 0:
        ari = 1.0
    else:
        expected = row_sum * col_sum / total_pairs
        denominator = (row_sum + col_sum) / 2.0 - expected
        ari = 1.0 if denominator == 0 else (index - expected) / denominator
    n = len(truth)
    h_truth = -sum((v / n) * math.log(v / n) for v in rows.values())
    h_pred = -sum((v / n) * math.log(v / n) for v in cols.values())
    if h_truth + h_pred == 0:
        nmi = 1.0
    else:
        mutual = sum((v / n) * math.log((v * n) / (rows[a] * cols[b]))
                     for (a, b), v in pairs.items())
        nmi = mutual / ((h_truth + h_pred) / 2.0)
    return ari, nmi


def prediction_rows(path: Path, column: str) -> dict[str, dict[str, str]]:
    data = read_csv(path)
    require(bool(data), f"Empty prediction: {path}")
    require("spot" in data[0] and column in data[0], f"Missing spot/{column} columns: {path}")
    require(all(r["spot"] and r[column] for r in data), f"Empty spot or label: {path}")
    keyed = {r["spot"]: r for r in data}
    require(len(keyed) == len(data), f"Duplicate spot identifier: {path}")
    return keyed


def verify_predictions(snapshot: Path, runs: list[dict[str, str]]) -> dict:
    """Validate 440 configs and independently score all 404 retained predictions."""
    references = {}
    for dataset in DATASETS:
        found = [r for r in runs if r["dataset"] == dataset and r["method"] == "Leiden" and int(r["seed"]) == 0]
        require(len(found) == 1, f"Missing unique Leiden seed-zero reference for {dataset}")
        reference_path = safe_path(snapshot, found[0]["prediction_path"])
        data = prediction_rows(reference_path, "ground")
        references[dataset] = {spot: row["ground"] for spot, row in data.items()}

    prediction_count = baseline_count = hgb_count = missing_count = 0
    digest_cache: dict[str, str] = {}
    for row in runs:
        context = f"{row['dataset']}/{row['method']}/seed{row['seed']}"
        config = row["config_path"]
        require(bool(config) and bool(row["config_sha256"]), f"Missing config/hash: {context}")
        path = safe_path(snapshot, config)
        if config not in digest_cache:
            digest_cache[config] = sha256(path)
        require(digest_cache[config] == row["config_sha256"], f"Config hash mismatch: {context}")
        prediction = row["prediction_path"]
        if not prediction:
            require(row["method"] == "HGB-ST" and int(row["seed"]) != 0 and not row["prediction_sha256"],
                    f"Unexpected missing prediction: {context}")
            missing_count += 1
            continue
        require(bool(row["prediction_sha256"]), f"Missing prediction hash: {context}")
        path = safe_path(snapshot, prediction)
        if prediction not in digest_cache:
            digest_cache[prediction] = sha256(path)
        require(digest_cache[prediction] == row["prediction_sha256"], f"Prediction hash mismatch: {context}")
        is_hgb = row["method"] == "HGB-ST"
        data = prediction_rows(path, "hgb_st_cluster" if is_hgb else "prediction")
        reference = references[row["dataset"]]
        require(set(data) == set(reference), f"Prediction/reference spot mismatch: {context}")
        require(len(data) == int(float(row["n_spots"])), f"Spot count mismatch: {context}")
        if "ground" in next(iter(data.values())):
            require(all(data[spot]["ground"] == reference[spot] for spot in data),
                    f"Prediction/reference ground labels differ: {context}")
        spots = sorted(data)
        ari, nmi = clustering_scores([reference[s] for s in spots],
                                     [data[s]["hgb_st_cluster" if is_hgb else "prediction"] for s in spots])
        for metric, score in (("ARI", ari), ("NMI", nmi)):
            require(abs(score - float(row[metric])) <= 1e-10,
                    f"Score mismatch: {context}/{metric}: {score} vs {row[metric]}")
        prediction_count += 1
        hgb_count += int(is_hgb)
        baseline_count += int(not is_hgb)
    require((prediction_count, baseline_count, hgb_count, missing_count) == (404, 400, 4, 36),
            "Unexpected saved/missing prediction counts")
    return {"config_hash_checks": len(runs), "prediction_hash_checks": prediction_count,
            "rescored_baseline_predictions": baseline_count, "rescored_hgb_seed0_predictions": hgb_count,
            "unavailable_hgb_nonzero_seed_predictions": missing_count,
            "ground_reference": "Archived Leiden seed-0 ground per dataset, matched by unique spot ID"}


def verify_summary(groups: dict, summary: dict, seed_field: str, description: str) -> None:
    require(set(groups) == set(summary), f"{description}: group keys differ from summary")
    for key, records in groups.items():
        require(len(records) == 10 and sorted(int(r[seed_field]) for r in records) == list(range(10)),
                f"{description}: expected one record for seeds 0-9: {key}")
        require(all(r["status"] == "completed" for r in records), f"{description}: incomplete run: {key}")
        for metric in ("ARI", "NMI"):
            values = [float(r[metric]) for r in records]
            for suffix, value in (("mean", statistics.mean(values)), ("std", statistics.stdev(values))):
                stored = float(summary[key][metric + "_" + suffix])
                require(abs(value - stored) <= 1e-12, f"{description}: {key} {metric}_{suffix} differs")


def verify(root: Path) -> dict:
    snapshot = root / "workflows"
    source = (root / "manuscript" / "main_revised.tex").read_text(encoding="utf-8-sig")
    baseline = snapshot / "results/baseline_10seed_unified_20261208"
    revision = snapshot / "results/revision_unified_20261208"
    runs = read_csv(baseline / "all_runs.csv")
    sums = read_csv(baseline / "all_summary.csv")
    require(len(runs) == 440 and len(sums) == 44, "Expected 440 runs and 44 summaries")
    groups: dict = collections.defaultdict(list)
    for row in runs:
        groups[(row["dataset"], row["method"])].append(row)
    summary = {(r["dataset"], r["method"]): r for r in sums}
    expected_groups = {(d, m) for d in DATASETS for m in METHODS}
    require(set(summary) == expected_groups and len(summary) == len(sums), "Baseline summary group keys invalid")
    verify_summary(groups, summary, "seed", "Main comparison")
    prediction_checks = verify_predictions(snapshot, runs)

    main_numbers = 0
    for label, datasets in (("tab:hbc_mba_summary", DATASETS[:2]), ("tab:mosta_starmap_summary", DATASETS[2:])):
        table = find_table(source, label, "table*")
        lines = [line for line in table.splitlines() if re.search(r"&\s*(NMI|ARI)\s*&", line)]
        require(len(lines) == 4, f"{label}: expected four metric rows")
        for line, (dataset, metric) in zip(lines, ((d, m) for d in datasets for m in ("NMI", "ARI"))):
            parts = line.split("&")[2:]
            require(len(parts) == 11, f"{label}: expected 11 method cells")
            for method, part in zip(METHODS, parts):
                compare_numbers(part, summary[dataset, method], metric, f"{label}/{dataset}/{method}/{metric}")
                main_numbers += 2
    require(main_numbers == 176, f"Expected 176 main-table numbers, got {main_numbers}")

    aruns = read_csv(revision / "ablation_selected_150_runs.csv")
    asums = read_csv(revision / "authoritative_ablation_10seed.csv")
    require(len(aruns) == 150 and len(asums) == 15, "Expected 150 selected ablation runs and 15 summaries")
    agroups: dict = collections.defaultdict(list)
    for row in aruns:
        agroups[(row["dataset"], row["variant"])].append(row)
    ablation = {(r["dataset"], r["variant"]): r for r in asums}
    require(len(ablation) == len(asums) and set(ablation) == {(d, v) for d in ABLATION_DATASETS for v in VARIANTS},
            "Ablation summary group keys invalid")
    verify_summary(agroups, ablation, "clustering_seed", "Ablation")
    table = find_table(source, "tab:supp_ablation", "table")
    lines = [line for line in table.splitlines() if re.search(r"&\s*(ARI|NMI)\s*&", line)]
    require(len(lines) == 10, "S2: expected ten metric rows")
    s2_numbers = 0
    for line, (dataset, metric) in zip(lines, ((d, m) for d in ABLATION_DATASETS for m in ("ARI", "NMI"))):
        parts = line.split("&")[2:]
        require(len(parts) == 3, "S2: expected three variant cells")
        for variant, part in zip(VARIANTS, parts):
            compare_numbers(part, ablation[dataset, variant], metric, f"S2/{dataset}/{variant}/{metric}")
            s2_numbers += 2
    require(s2_numbers == 60, f"Expected 60 S2 numbers, got {s2_numbers}")
    for dataset in DATASETS:
        for metric in ("ARI", "NMI"):
            for suffix in ("mean", "std"):
                a = float(ablation[dataset, "full"][metric + "_" + suffix])
                b = float(summary[dataset, "HGB-ST"][metric + "_" + suffix])
                require(abs(a - b) <= 1e-12, f"HGB-ST main/S2 mismatch: {dataset}/{metric}/{suffix}")

    inventory = json.loads((revision / "canonical_runs.json").read_text(encoding="utf-8"))
    canonical = inventory["runs"]
    require(len(canonical) == 24 and len({r["canonical_id"] for r in canonical}) == 24,
            "Expected 24 distinct canonical runs")
    canonical_hashes = 0
    for row in canonical:
        for path_key, digest_key in (("config_path", "config"), ("frozen_config_path", "config"),
                                     ("prediction_path", "prediction"), ("metrics_path", "metrics")):
            file = safe_path(snapshot, row[path_key])
            require(sha256(file) == row["sha256"][digest_key], f"Hash mismatch: {row['canonical_id']}/{path_key}")
            canonical_hashes += 1
    return {
        "status": "pass", "training_performed": False,
        "main_run_records": len(runs), "main_groups": len(groups), "main_table_numbers": main_numbers,
        "ablation_run_records": len(aruns), "ablation_groups": len(agroups), "s2_numbers": s2_numbers,
        "canonical_runs": len(canonical), "canonical_file_hash_checks": canonical_hashes,
        "prediction_checks": prediction_checks,
        "scope": ["Records, seed coverage, means/sample SD and TeX table numbers", "All retained comparison prediction/config hashes and saved-prediction rescoring", "Canonical config, prediction and metrics file hashes"],
        "limitations": ["Does not retrain models", "Ground truth is taken from archived baseline predictions; original raw annotations were not independently checked", "Does not verify PDF rendering, figures, S1, or original data provenance", "Nonzero-seed HGB-ST predictions were not retained"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    try:
        report = verify(args.root.resolve())
    except (OSError, ValueError, KeyError, TypeError, csv.Error, json.JSONDecodeError) as exc:
        report = {"status": "fail", "training_performed": False, "error": f"{type(exc).__name__}: {exc}"}
    output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.write_text(output, encoding="utf-8")
    print(output, end="")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())

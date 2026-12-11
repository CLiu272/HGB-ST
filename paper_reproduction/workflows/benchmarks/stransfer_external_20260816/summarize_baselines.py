"""Audit and summarize the fixed-seed mPFC/HPR baseline benchmark.

The script combines outputs from the Python benchmark track, native mclust,
and native R methods.  It never selects a run by ARI/NMI: each method-section
pair contributes its pre-specified seed-0 result, and cohort values are macro
means across sections.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


COHORTS = {
    "mPFC": ("BZ5", "BZ9", "BZ14"),
    "HPR": (
        "MERFISH_0.04",
        "MERFISH_0.09",
        "MERFISH_0.14",
        "MERFISH_0.19",
        "MERFISH_0.24",
    ),
}
METHODS = (
    "Leiden",
    "UTAG",
    "BANKSY",
    "BayesSpace",
    "SpaGCN",
    "STAGATE",
    "GraphST",
    "MENDER",
    "BASS",
    "DR-SC",
    "HGB-ST",
)


def _read_json_rows(root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for source in sorted(root.rglob("*.json")):
        if "predictions" not in source.parts:
            continue
        try:
            row = json.loads(source.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if {"method", "dataset", "ARI", "NMI"}.issubset(row):
            row["source_file"] = str(source)
            rows.append(row)
    return rows


def _hgb_seed0(path: Path) -> list[dict[str, object]]:
    table = pd.read_csv(path)
    table = table.loc[
        (table["clustering_seed"].astype(int) == 0)
        & table["cohort"].isin(COHORTS)
    ].copy()
    return [
        {
            "method": "HGB-ST",
            "dataset": row.dataset,
            "seed": 0,
            "ARI": float(row.ARI),
            "NMI": float(row.NMI),
            "runtime_seconds": float(row.runtime_seconds),
            "backend": "frozen HGB-ST, pre-specified cohort profile",
            "source_file": str(path),
        }
        for row in table.itertuples(index=False)
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path("results/stransfer_external_20260816/baselines_seed0"),
    )
    parser.add_argument(
        "--hgb-metrics",
        type=Path,
        default=Path(
            "results/stransfer_external_20260816/seed_stability/"
            "per_slice_seed_metrics.csv"
        ),
    )
    args = parser.parse_args()

    rows = _read_json_rows(args.benchmark_dir)
    rows.extend(_hgb_seed0(args.hgb_metrics))
    if not rows:
        raise RuntimeError("No completed benchmark rows found")

    runs = pd.DataFrame(rows)
    runs = runs.loc[runs["method"].isin(METHODS)].copy()
    runs["cohort"] = runs["dataset"].map(
        {section: cohort for cohort, sections in COHORTS.items() for section in sections}
    )
    runs = runs.dropna(subset=["cohort"])
    runs["priority"] = runs["source_file"].astype(str).map(
        lambda value: 0 if "native_mclust_results" in value else 1
    )
    runs = (
        runs.sort_values(["method", "dataset", "priority"])
        .drop_duplicates(["method", "dataset"], keep="first")
        .drop(columns="priority")
    )

    expected = {(method, section) for method in METHODS if method != "BayesSpace" for sections in COHORTS.values() for section in sections}
    observed = set(zip(runs["method"], runs["dataset"]))
    missing = sorted(expected - observed)

    summary = (
        runs.groupby(["method", "cohort"], sort=False)
        .agg(
            sections=("dataset", "nunique"),
            ARI_mean=("ARI", "mean"),
            ARI_std=("ARI", "std"),
            NMI_mean=("NMI", "mean"),
            NMI_std=("NMI", "std"),
            runtime_seconds_mean=("runtime_seconds", "mean"),
        )
        .reset_index()
    )
    order = {method: index for index, method in enumerate(METHODS)}
    summary["method_order"] = summary["method"].map(order)
    summary["cohort_order"] = summary["cohort"].map({"mPFC": 0, "HPR": 1})
    summary = summary.sort_values(["method_order", "cohort_order"]).drop(
        columns=["method_order", "cohort_order"]
    )

    args.benchmark_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.benchmark_dir / "combined_section_runs.csv", index=False)
    summary.to_csv(args.benchmark_dir / "cohort_macro_summary.csv", index=False)
    audit = {
        "protocol": "fixed seed 0; macro mean across 3 mPFC or 5 HPR sections",
        "label_usage": "known K and final scoring only",
        "bayespace": "not applicable to non-Visium mPFC/HPR inputs",
        "bass_warning": (
            "MERFISH_0.24 reported that beta did not converge within the "
            "pre-specified 2000 burn-in iterations; the run was retained."
        ),
        "expected_non_bayespace_runs": len(expected),
        "observed_non_bayespace_runs": len(expected) - len(missing),
        "missing": [{"method": method, "dataset": dataset} for method, dataset in missing],
        "finite_metrics": bool(
            np.isfinite(runs[["ARI", "NMI"]].to_numpy(dtype=float)).all()
        ),
    }
    (args.benchmark_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Evaluate external predictions created by the native R methods."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DATASET_NAMES, DEFAULT_MANIFEST, load_external, metric_row, save_run, write_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES))
    parser.add_argument("--methods", nargs="+", default=["BayesSpace", "BASS", "DR-SC"])
    parser.add_argument(
        "--benchmark-dir", type=Path,
        default=Path("results/external_official_benchmark_20260811")
    )
    args = parser.parse_args()
    rows = []
    for method in args.methods:
        for dataset in args.datasets:
            source = args.benchmark_dir / "r_native" / method / f"{dataset}.csv"
            if not source.exists():
                continue
            result = pd.read_csv(source)
            data = load_external(dataset, args.manifest)
            aligned = result.set_index("spot").loc[data.obs_names]
            labels = aligned["prediction"].to_numpy(dtype=np.int64)
            metadata = {}
            for column in aligned.columns:
                if column in {"prediction", "runtime_seconds", "target_k"}:
                    continue
                value = aligned[column].iloc[0]
                metadata[column] = value.item() if isinstance(value, np.generic) else value
            row = metric_row(
                method, data, labels, float(aligned["runtime_seconds"].iloc[0]), 0,
                backend={
                    "BayesSpace": "native BayesSpace spatialCluster",
                    "BASS": "native BASS sampler",
                    "DR-SC": "native DR-SC core",
                }[method],
                **metadata,
            )
            save_run(args.benchmark_dir / "r_native_results", method, data, labels, row)
            rows.append(row)
            print(method, dataset, f"ARI={row['ARI']:.4f}", f"NMI={row['NMI']:.4f}")
    write_summary(args.benchmark_dir, rows, "r_official")


if __name__ == "__main__":
    main()

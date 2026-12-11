"""Evaluate predictions produced by the native R reference methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DLPFC_SLICES, load_dlpfc, metric_row, save_run, write_summary


METHODS = ("BayesSpace", "BASS", "DR-SC")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=Path("results/dlpfc_official_benchmark_20260810"),
    )
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--slices", nargs="+", default=list(DLPFC_SLICES))
    args = parser.parse_args()

    raw_dir = args.benchmark_dir / "r_native"
    rows: list[dict[str, object]] = []
    for method in args.methods:
        for slice_id in args.slices:
            prediction_file = raw_dir / method / f"{slice_id}.csv"
            if not prediction_file.exists():
                continue
            result = pd.read_csv(prediction_file)
            data = load_dlpfc(slice_id)
            aligned = result.set_index("spot").loc[data.obs_names]
            labels = aligned["prediction"].to_numpy(dtype=np.int64)
            metadata = {}
            for column in aligned.columns:
                if column in {"prediction", "runtime_seconds", "target_k"}:
                    continue
                value = aligned[column].iloc[0]
                metadata[column] = value.item() if isinstance(value, np.generic) else value
            row = metric_row(
                method,
                data,
                labels,
                float(aligned["runtime_seconds"].iloc[0]),
                seed=0,
                backend={
                    "BayesSpace": "native BayesSpace spatialCluster",
                    "BASS": "native BASS Bayesian hierarchical sampler",
                    "DR-SC": "native DR-SC joint dimension reduction/spatial clustering",
                }[method],
                **metadata,
            )
            save_run(args.benchmark_dir / "r_native_results", method, data, labels, row)
            rows.append(row)
            print(method, slice_id, f"ARI={row['ARI']:.4f}", f"NMI={row['NMI']:.4f}")
    write_summary(args.benchmark_dir, rows, "r_official")


if __name__ == "__main__":
    main()

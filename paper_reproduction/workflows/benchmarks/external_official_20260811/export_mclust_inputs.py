"""Export external BANKSY/STAGATE embeddings for native mclust EEE."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import DATASET_NAMES, DEFAULT_MANIFEST, load_external


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES))
    parser.add_argument("--methods", nargs="+", default=["BANKSY", "STAGATE", "GraphST"])
    parser.add_argument(
        "--benchmark-dir", type=Path,
        default=Path("results/external_official_benchmark_20260811")
    )
    parser.add_argument(
        "--r-prefix",
        help=(
            "Optional ASCII path prefix visible to R (for example W:). "
            "Useful when the repository path contains non-ASCII characters."
        ),
    )
    args = parser.parse_args()
    jobs = []
    for method in args.methods:
        for dataset in args.datasets:
            source = args.benchmark_dir / "artifacts" / method / dataset / "embedding.npy"
            if not source.exists():
                continue
            embedding = np.asarray(np.load(source), dtype=np.float64)
            target_k = load_external(dataset, args.manifest).n_clusters
            output = args.benchmark_dir / "mclust_inputs" / method / f"{dataset}.csv.gz"
            output.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(embedding).to_csv(
                output, index=False, header=False, compression="gzip"
            )
            input_path = output.resolve().as_posix()
            if args.r_prefix:
                relative = output.resolve().relative_to(Path.cwd().resolve()).as_posix()
                input_path = f"{args.r_prefix.rstrip('/')}/{relative}"
            jobs.append(
                {
                    "method": method,
                    "dataset": dataset,
                    "target_k": target_k,
                    "input": input_path,
                }
            )
    jobs_file = args.benchmark_dir / "mclust_inputs" / "jobs.csv"
    jobs_file.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(jobs).to_csv(jobs_file, index=False)
    print(pd.DataFrame(jobs).to_string(index=False))


if __name__ == "__main__":
    main()

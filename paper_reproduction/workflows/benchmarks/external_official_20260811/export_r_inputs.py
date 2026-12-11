"""Export common PCA/expression inputs for native R external baselines."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

from .common import DATASET_NAMES, DEFAULT_MANIFEST, load_external


def _array_coordinates(data):
    if data.platform != "Visium":
        return data.spatial[:, 0], data.spatial[:, 1]
    metadata_path = data.source_path / "metadata.tsv"
    metadata = pd.read_csv(metadata_path, sep="\t", index_col=0).reindex(data.obs_names)
    if {"array_row", "array_col"}.issubset(metadata.columns):
        return metadata["array_row"].to_numpy(), metadata["array_col"].to_numpy()
    if {"2", "3"}.issubset(metadata.columns):
        return metadata["2"].to_numpy(), metadata["3"].to_numpy()
    raise KeyError(f"No Visium array coordinates found in {metadata_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/external_official_benchmark_20260811/r_inputs"),
    )
    args = parser.parse_args()
    for dataset in args.datasets:
        data = load_external(dataset, args.manifest)
        out = args.output_dir / dataset
        out.mkdir(parents=True, exist_ok=True)
        array_row, array_col = _array_coordinates(data)
        pd.DataFrame(
            {
                "spot": data.obs_names,
                "array_row": array_row,
                "array_col": array_col,
                "pxl_x": data.spatial[:, 0],
                "pxl_y": data.spatial[:, 1],
                "ground": data.truth,
                "target_k": data.n_clusters,
                "platform": data.platform,
            }
        ).to_csv(out / "metadata.csv", index=False)
        pd.DataFrame(data.pca, columns=[f"PC{i + 1}" for i in range(data.pca.shape[1])]).to_csv(
            out / "pca50.csv.gz", index=False, compression="gzip"
        )
        matrix = sparse.coo_matrix(np.asarray(data.expression, dtype=np.float32).T)
        with gzip.open(out / "expression_genes_by_spots.mtx.gz", "wb") as handle:
            mmwrite(handle, matrix, field="real", precision=7)
        print(dataset, data.expression.shape, data.platform, flush=True)


if __name__ == "__main__":
    main()


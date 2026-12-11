"""Export compact, method-neutral files consumed by the R reference methods."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

from .common import DEFAULT_DATA_ROOT, DLPFC_SLICES, load_dlpfc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slices", nargs="+", default=list(DLPFC_SLICES))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/dlpfc_official_benchmark_20260810/r_inputs"),
    )
    parser.add_argument("--expression", action="store_true")
    args = parser.parse_args()

    for slice_id in args.slices:
        out = args.output_dir / slice_id
        out.mkdir(parents=True, exist_ok=True)
        data = load_dlpfc(slice_id, args.data_root)
        source = args.data_root / slice_id / "Spatial_MGCN.h5ad"
        original = ad.read_h5ad(source, backed="r")

        obs = original.obs.loc[data.obs_names]
        meta = pd.DataFrame(
            {
                "spot": data.obs_names,
                "array_row": obs["array_row"].to_numpy(dtype=np.int64),
                "array_col": obs["array_col"].to_numpy(dtype=np.int64),
                "pxl_x": data.spatial[:, 0],
                "pxl_y": data.spatial[:, 1],
                "ground": data.truth,
                "target_k": data.n_clusters,
            }
        )
        meta.to_csv(out / "metadata.csv", index=False)
        pd.DataFrame(
            data.pca,
            columns=[f"PC{i + 1}" for i in range(data.pca.shape[1])],
        ).to_csv(out / "pca50.csv.gz", index=False, compression="gzip")

        if args.expression:
            # R methods conventionally take genes x spots matrices.
            matrix = sparse.coo_matrix(np.asarray(data.expression, dtype=np.float32).T)
            with gzip.open(out / "expression_genes_by_spots.mtx.gz", "wb") as handle:
                mmwrite(handle, matrix, field="real", precision=7)
            (out / "genes.txt").write_text(
                "\n".join(f"gene_{i}" for i in range(data.expression.shape[1])) + "\n",
                encoding="utf-8",
            )
        print(slice_id, data.expression.shape, "exported", flush=True)


if __name__ == "__main__":
    main()

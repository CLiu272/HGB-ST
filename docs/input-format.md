# Input format

The primary input is an AnnData `.h5ad` file:

| Element | Shape | Meaning |
|---|---|---|
| `X` | observations × genes | Dense or CSR/CSC sparse numeric expression matrix |
| `obsm['spatial']` | observations × 2 | Spatial x/y coordinates in the same row order as `X` |
| `obs_names` | observations | Unique observation identifiers |
| `var_names` | genes | Gene identifiers |
| `obs[label_key]` | observations | Optional reference labels for evaluation |

The lightweight loader reads only the required arrays. Extra embeddings, images and graphs are unnecessary. Finite expression values and spatial coordinates are required. Remove unannotated observations before computing reference metrics; the inference itself can run without annotations. Set `data.label_key: null` and give an integer `clustering.n_clusters` for unlabelled data.

The supplied DLPFC matrix is already processed. Keep `normalize_counts: auto` for reproducing the supplied run. For new raw counts, use `true`; for a matrix that has already been normalized and log transformed, use `false`. The automatic rule in this implementation normalizes when the maximum value is greater than 30 or the mean is greater than 3. Check that this rule is appropriate for your input instead of assuming it recognizes every normalization scheme.

To create a new input file, install `python -m pip install '.[data]'` and use:

```python
import anndata as ad
import numpy as np
import pandas as pd

# expression: observations-by-genes array or scipy sparse matrix
# coordinates: observations-by-2 array, in the same observation order
adata = ad.AnnData(
    X=expression,
    obs=pd.DataFrame(index=observation_ids),
    var=pd.DataFrame(index=gene_ids),
)
adata.obsm['spatial'] = np.asarray(coordinates, dtype=np.float32)
adata.write_h5ad('sample.h5ad', compression='gzip')
```

Raw Visium directories are also supported. They must contain `filtered_feature_bc_matrix.h5`, a supported spatial positions file under `spatial/`, and `metadata.tsv` when reference annotations are requested. The exact input filenames and label keys for archived runs are listed in `reproducibility/runs.csv` and their YAML configurations.

# Data

The repository includes two runnable datasets. No download is needed for the demos.

| Dataset | File | Observations × genes | Purpose |
|---|---|---|---|
| Simulated spatial bands | `synthetic/synthetic.h5ad` | 600 × 120 | Installation and inference example |
| DLPFC section 151673 | `dlpfc_151673/dlpfc_151673.h5ad` | 3,611 × 3,000 | Real processed-data example |

Each file has expression in `X`, spatial coordinates in `obsm['spatial']`, and evaluation labels in `obs['ground']`. Observation and gene metadata are stored inside the H5AD files; separate inspection CSV files are omitted. Synthetic gene names are simulated identifiers.

## Full benchmark inputs

The full raw cohorts are obtained from their original repositories or the processed-data providers below. Keep the input representation and annotation granularity consistent with the archived configuration. Substituting another preprocessing version can change the results.

| Cohort | Source | Required local layout under `data/external/` |
|---|---|---|
| DLPFC | [Original study data](https://research.libd.org/spatialLIBD/); [Spatial-MGCN processed deposit](https://doi.org/10.5281/zenodo.10279295) | `DLPFC/<section>/Spatial_MGCN.h5ad` |
| HBC | [10x Genomics](https://www.10xgenomics.com/datasets/human-breast-cancer-visium-fresh-frozen-whole-transcriptome-1-standard); [benchmark acquisition resources](https://github.com/hannshu/st_datasets) | `HBC/Human_Breast_Cancer/` |
| MBA | [benchmark acquisition resources](https://github.com/hannshu/st_datasets); [annotation/data catalogue](https://github.com/OliiverHu/BenchmarkST_reproducibility/blob/main/docs/source/Data%20availability.rst) | `MBA/Mouse_Brain_Anterior/` |
| MOSTA | [MOSTA study](https://doi.org/10.1016/j.cell.2022.04.003); [benchmark data catalogue](https://github.com/hannshu/st_datasets) | `MOSTA/E9.5_E1S1.MOSTA.h5ad` |
| STARmap visual cortex | [STARmap data](https://www.starmapresources.com/data/); [benchmark data catalogue](https://github.com/hannshu/st_datasets) | `STARmap/STARmap_20180505_BY3_1k.h5ad` |
| mPFC / HPR | [SDMBench data collection](https://figshare.com/projects/SDMBench/163942) | `mPFC/20180417_BZ5_control.h5ad`, `mPFC/20180419_BZ9_control.h5ad`, `mPFC/20180424_BZ14_control.h5ad`; `HPR/MERFISH_0.04.h5ad` through the five sections in the run index |

The local input filenames in `paper_reproduction/configs/runs.json` are authoritative for the provided runner. Dataset downloads are not performed automatically. External datasets retain their original licensing and citation requirements.

For DLPFC, the upstream archive is [DLPFC.rar](https://zenodo.org/records/10279295/files/DLPFC.rar?download=1), MD5 `cfde11e099d5f8f294102b71a5923531`. Extract it with a RAR-capable archive tool and arrange the processed section files as shown above. The original data study is Maynard et al., *Nature Neuroscience* (2021), [doi:10.1038/s41593-020-00787-0](https://doi.org/10.1038/s41593-020-00787-0); the preprocessing reference is Wang et al., *Briefings in Bioinformatics* (2023), [doi:10.1093/bib/bbad262](https://doi.org/10.1093/bib/bbad262).

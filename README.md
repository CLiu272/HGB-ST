# HGB-ST

HGB-ST identifies spatial domains from an expression matrix and spatial coordinates. It groups neighbouring observations into a three-level granular-ball hierarchy, clusters the mean expression representation at each level, aligns the cluster assignments through the hierarchy, and propagates the resulting probabilities to individual observations.

This repository accompanies **Hierarchical Granular-Ball Inference for Spatial Domain Identification**. The implementation uses fixed representations and analytic probability updates. A GPU is not required.

## Installation

Use Python 3.11 in a separate environment. From the repository root:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux/macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install:

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install .
```

The CPU PyTorch command is suitable for Windows and Linux. On macOS, install PyTorch with `python -m pip install torch` before installing this package. The package has been tested locally on Windows with Python 3.11; the GitHub workflow also defines a Linux check, which runs after publication. See [the tested environment](docs/environment.md) for the versions used for the supplied results.

## Run the examples

Both examples include their input data and run without network access after installation.

```bash
python demos/run_demo.py --dataset synthetic
python demos/run_demo.py --dataset dlpfc
```

The synthetic example has 600 observations, 120 genes and six simulated domains. It checks the full inference path; it is not biological evidence. The DLPFC example contains 3,611 observations and 3,000 processed genes from section 151673. It retains every observation and gene in the supplied processed section.

Results are written to `results/demo_synthetic/` and `results/demo_dlpfc/`. The main outputs are:

| File | Contents |
|---|---|
| `spot_clusters.csv` | Observation identifiers, inferred domains and posterior entropy |
| `spot_probabilities.npy` | Observation-by-domain probability matrix |
| `ball_clusters.csv` | Fine-ball assignments and sizes |
| `hierarchical_consensus.json` | Cross-level alignment and probability fusion diagnostics |
| `metrics.json` | ARI, NMI and other evaluation measures |
| `spatial_domains.png` | Reference annotations, inferred domains and posterior entropy |
| `environment.json` | Runtime and numerical-library versions |

Reference outputs are included in [reference/demos](reference/demos). To compare ARI and NMI with those runs:

```bash
python demos/run_demo.py --dataset synthetic --check
python demos/run_demo.py --dataset dlpfc --check
```

The check uses an absolute tolerance of `1e-6`. Different numerical libraries can change PCA or K-means solutions; a score difference should be inspected rather than treated as a new benchmark result.

![DLPFC example](reference/demos/dlpfc/spatial_domains.png)

Colours in the inferred-domain panel are matched to reference labels after inference for display. Reference labels do not enter inference. Posterior entropy measures assignment uncertainty and is not a calibrated probability of an anatomical boundary.

## Use another dataset

Supply an `.h5ad` file with expression in `X` and coordinates in `obsm['spatial']`. Reference labels are optional. Copy a configuration, set `data.label_key` to the appropriate annotation column or `null`, and specify the domain count explicitly:

```bash
python -m HGB_ST.train --config configs/dlpfc_151673.yaml --data path/to/sample.h5ad --n-clusters 7 --output results/sample
```

The equivalent installed command is `hgb-st`. Data paths in a configuration are relative to the working directory. The demo and reproduction scripts resolve their paths from the repository automatically. See [input format](docs/input-format.md) and [parameters](docs/parameters.md).

## Reproduction materials

[reproducibility/runs.csv](reproducibility/runs.csv) indexes 56 archived runs, including the final shared DLPFC profile and external-section/seed experiments. Each run has a portable configuration and recorded metrics; 24 primary runs also include observation-level predictions. Other sections require their external input files.

```bash
python scripts/reproduce.py --list
python scripts/reproduce.py --run DLPFC/151673
python scripts/verify_package.py
python -m unittest discover -s tests -v
```

[Reproducibility notes](docs/reproducibility.md) explain the development/validation split, annotation use, numerical differences and the scope of the supplied material. [Data sources](data/README.md) lists the original studies and acquisition locations. This package reproduces the HGB-ST inference pipeline and supplies selected numerical evidence; it does not install or rerun every third-party baseline or reconstruct every manuscript figure.

## Citation and licence

Author metadata is provided in [CITATION.cff](CITATION.cff). The manuscript has no assigned publication DOI in this snapshot. Code is distributed under the [MIT licence](LICENSE). The processed DLPFC data retain the [CC BY 4.0 terms of their upstream deposit](data/dlpfc_151673/README.md); the software licence does not replace those terms.

For questions about the method, contact Cheng Liu at chengliu10@gmail.com. Please include the configuration, software versions and a minimal reproducible input when reporting a problem.

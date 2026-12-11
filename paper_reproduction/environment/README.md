# Reproduction environments

The core examples were tested on Windows with Python 3.11.15. `requirements-tested.txt` records direct numerical dependency versions. It is not a universal cross-platform lock file. The local PyTorch build included CUDA support, while the core examples used CPU inference.

The saved baseline environment is recorded in `R_sessionInfo.txt`. It is a historical environment record, not evidence that a fresh R installation has been validated.

The baseline workflows additionally use igraph, leidenalg, STAGATE, SpaGCN, GraphST, native R mclust, BayesSpace, BASS and DR-SC. Recorded compatible and sparse adaptations retain their original descriptions. Some runners expect the original Python/R environment paths, external third-party source trees, PCA/embedding caches and Windows fonts. These installations and full benchmark inputs are not bundled.

Use a separate research checkout for legacy execution. Inspect its stage parameters, input paths and output paths before running it. The portable `run_hgb.py` and included examples are the supported direct entry points for core HGB-ST inference in this layout.

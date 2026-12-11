options(
  repos = c(CRAN = "https://cloud.r-project.org"),
  timeout = 1200,
  Ncpus = max(1L, min(4L, parallel::detectCores(logical = FALSE)))
)

if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager")
}

bioc_packages <- c(
  "S4Vectors", "IRanges", "GenomeInfoDb", "DelayedArray",
  "SummarizedExperiment", "SingleCellExperiment", "BiocParallel",
  "BiocSingular", "scater", "scran", "rhdf5", "BiocFileCache"
)
missing_bioc <- bioc_packages[
  !vapply(bioc_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_bioc)) {
  BiocManager::install(missing_bioc, ask = FALSE, update = FALSE)
}

cran_packages <- c("RCurl", "DirichletReg", "xgboost", "Seurat")
missing_cran <- cran_packages[
  !vapply(cran_packages, requireNamespace, logical(1), quietly = TRUE)
]
if (length(missing_cran)) {
  install.packages(missing_cran, dependencies = TRUE)
}

if (!requireNamespace("BayesSpace", quietly = TRUE)) {
  BiocManager::install("BayesSpace", ask = FALSE, update = FALSE)
}


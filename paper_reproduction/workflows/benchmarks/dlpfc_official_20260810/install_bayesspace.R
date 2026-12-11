options(repos = c(CRAN = "https://cloud.r-project.org"), timeout = 1200, Ncpus = 4L)
packages <- c(
  "GenomeInfoDbData", "S4Vectors", "IRanges", "GenomeInfoDb",
  "DelayedArray", "SummarizedExperiment", "SingleCellExperiment",
  "BiocParallel", "BiocSingular", "scater", "scran", "rhdf5",
  "BiocFileCache", "BayesSpace"
)
BiocManager::install(packages, ask = FALSE, update = FALSE)
stopifnot(requireNamespace("BayesSpace", quietly = TRUE))


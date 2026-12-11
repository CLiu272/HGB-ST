args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4L) {
  stop("Usage: Rscript run_r_method.R METHOD SLICE_ID INPUT_DIR OUTPUT_DIR")
}

method <- args[[1]]
slice_id <- args[[2]]
input_dir <- args[[3]]
output_dir <- args[[4]]
set.seed(0)

metadata <- read.csv(file.path(input_dir, slice_id, "metadata.csv"), check.names = FALSE)
pca <- as.matrix(read.csv(gzfile(file.path(input_dir, slice_id, "pca50.csv.gz"))))
target_k <- as.integer(metadata$target_k[[1]])
method_dir <- file.path(output_dir, method)
dir.create(method_dir, recursive = TRUE, showWarnings = FALSE)
output_file <- file.path(method_dir, paste0(slice_id, ".csv"))

started <- proc.time()[["elapsed"]]
extra <- list()

if (method == "BayesSpace") {
  bayes_nrep <- as.integer(Sys.getenv("BAYESSPACE_NREP", "10000"))
  bayes_burnin <- min(1000L, max(100L, bayes_nrep %/% 5L))
  suppressPackageStartupMessages(library(BayesSpace))
  suppressPackageStartupMessages(library(SingleCellExperiment))
  suppressPackageStartupMessages(library(S4Vectors))
  placeholder <- matrix(
    0,
    nrow = 1L,
    ncol = nrow(metadata),
    dimnames = list("placeholder", metadata$spot)
  )
  sce <- SingleCellExperiment(
    assays = list(logcounts = placeholder),
    colData = DataFrame(
      array_row = metadata$array_row,
      array_col = metadata$array_col,
      row.names = metadata$spot
    )
  )
  reducedDim(sce, "PCA") <- pca
  sce <- spatialCluster(
    sce,
    q = target_k,
    use.dimred = "PCA",
    d = 15,
    platform = "Visium",
    init.method = "mclust",
    model = "t",
    precision = "equal",
    nrep = bayes_nrep,
    burn.in = bayes_burnin,
    thin = 100
  )
  prediction <- as.integer(sce$spatial.cluster)
  extra <- list(nrep = bayes_nrep, burn_in = bayes_burnin, dimensions = 15L)
} else if (method == "BASS") {
  suppressPackageStartupMessages(library(BASS))
  features <- t(pca[, seq_len(min(20L, ncol(pca))), drop = FALSE])
  rownames(features) <- paste0("PC", seq_len(nrow(features)))
  colnames(features) <- metadata$spot
  locations <- as.matrix(metadata[, c("pxl_x", "pxl_y")])
  rownames(locations) <- metadata$spot
  object <- createBASSObject(
    X = list(features),
    xy = list(locations),
    C = target_k,
    R = target_k,
    init_method = "mclust",
    k = 6,
    burnin = 2000,
    nsample = 5000,
    beta_method = "SW"
  )
  object@X_run <- features
  object <- BASS.run(object)
  # Label switching does not affect ARI/NMI. Posterior mode avoids materializing
  # the costly ECR relabeling step and is an exposed BASS postprocess option.
  object <- BASS.postprocess(object, adjustLS = FALSE)
  prediction <- as.integer(object@results$z[[1]])
  extra <- list(burn_in = 2000L, nsample = 5000L, dimensions = nrow(features))
} else if (method == "DR-SC") {
  suppressPackageStartupMessages(library(Matrix))
  if (requireNamespace("DR.SC", quietly = TRUE)) {
    suppressPackageStartupMessages(library(DR.SC))
    get_adj <- DR.SC:::getAdj_reg
    fit_drsc <- DR.SC_fit
    extract_drsc <- DR.SC:::extractInfModel
  } else {
    # Load the repository's precompiled native core and original R wrappers.
    # This avoids installing the unused Seurat I/O/plotting interface; no model
    # implementation is changed.
    suppressPackageStartupMessages(library(mclust))
    suppressPackageStartupMessages(library(irlba))
    suppressPackageStartupMessages(library(CompQuadForm))
    suppressPackageStartupMessages(library(MASS))
    suppressPackageStartupMessages(library(purrr))
    DataFrame <- data.frame
    drsc_root <- file.path("third_party", "dlpfc_benchmarks", "DR.SC")
    dll <- dyn.load(file.path(drsc_root, "src", "DR.SC.dll"))
    registered <- getDLLRegisteredRoutines(dll)$.Call
    for (symbol_name in names(registered)) {
      assign(symbol_name, registered[[symbol_name]], envir = .GlobalEnv)
    }
    source(file.path(drsc_root, "R", "RcppExports.R"), local = .GlobalEnv)
    source(file.path(drsc_root, "R", "main.R"), local = .GlobalEnv)
    get_adj <- getAdj_reg
    fit_drsc <- DR.SC_fit
    extract_drsc <- extractInfModel
  }
  expression_file <- file.path(input_dir, slice_id, "expression_genes_by_spots.mtx.gz")
  expression <- readMM(gzfile(expression_file))
  # The shared H5AD contains 3,000 selected log-scale genes. Match the official
  # DLPFC workflow by retaining 500 genes with the largest sample variance.
  mean_x <- Matrix::rowMeans(expression)
  mean_x2 <- Matrix::rowMeans(expression ^ 2)
  variance <- pmax(0, mean_x2 - mean_x ^ 2)
  keep <- head(order(variance, decreasing = TRUE), 500L)
  X <- as.matrix(Matrix::t(expression[keep, , drop = FALSE]))
  rownames(X) <- metadata$spot
  colnames(X) <- paste0("gene_", keep)
  coordinates <- as.matrix(metadata[, c("array_row", "array_col")])
  adjacency <- get_adj(coordinates, platform = "Visium")
  fit <- fit_drsc(
    X,
    K = target_k,
    Adj_sp = adjacency,
    q = 15,
    verbose = FALSE,
    approxPCA = TRUE,
    coreNum = 1
  )
  prediction <- as.integer(extract_drsc(fit)$clusterList[[1]])
  extra <- list(n_features = ncol(X), dimensions = 15L)
} else {
  stop(paste("Unknown method:", method))
}

runtime <- proc.time()[["elapsed"]] - started
result <- data.frame(
  spot = metadata$spot,
  prediction = prediction,
  runtime_seconds = runtime,
  target_k = target_k,
  stringsAsFactors = FALSE
)
for (name in names(extra)) {
  result[[name]] <- extra[[name]]
}
write.csv(result, output_file, row.names = FALSE)
message(sprintf("[%s] %s complete in %.2fs", method, slice_id, runtime))

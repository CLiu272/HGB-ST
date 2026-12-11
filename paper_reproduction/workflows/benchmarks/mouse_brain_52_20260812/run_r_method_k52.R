args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4L) {
  stop("Usage: Rscript run_r_method_k52.R METHOD DATASET INPUT_DIR OUTPUT_DIR")
}

method <- args[[1]]
dataset <- args[[2]]
input_dir <- args[[3]]
output_dir <- args[[4]]
set.seed(0)

metadata <- read.csv(file.path(input_dir, dataset, "metadata.csv"), check.names = FALSE)
pca <- as.matrix(read.csv(gzfile(file.path(input_dir, dataset, "pca50.csv.gz"))))
target_k <- as.integer(metadata$target_k[[1]])
platform <- as.character(metadata$platform[[1]])
method_dir <- file.path(output_dir, method)
dir.create(method_dir, recursive = TRUE, showWarnings = FALSE)
output_file <- file.path(method_dir, paste0(dataset, ".csv"))
started <- proc.time()[["elapsed"]]
extra <- list(platform = platform)

if (method == "BayesSpace") {
  if (platform != "Visium") {
    stop("BayesSpace external benchmark is restricted to Visium datasets")
  }
  suppressPackageStartupMessages(library(BayesSpace))
  suppressPackageStartupMessages(library(SingleCellExperiment))
  suppressPackageStartupMessages(library(S4Vectors))
  placeholder <- matrix(0, nrow = 1L, ncol = nrow(metadata),
                        dimnames = list("placeholder", metadata$spot))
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
    sce, q = target_k, use.dimred = "PCA", d = 15,
    platform = "Visium", init.method = "mclust", model = "t",
    precision = "equal", nrep = 2000, burn.in = 400, thin = 100
  )
  prediction <- as.integer(sce$spatial.cluster)
  extra <- c(extra, list(nrep = 2000L, burn_in = 400L, dimensions = 15L))
} else if (method == "BASS") {
  suppressPackageStartupMessages(library(BASS))
  suppressPackageStartupMessages(library(mclust))
  features <- t(pca[, seq_len(min(20L, ncol(pca))), drop = FALSE])
  rownames(features) <- paste0("PC", seq_len(nrow(features)))
  colnames(features) <- metadata$spot
  locations <- as.matrix(metadata[, c("pxl_x", "pxl_y")])
  rownames(locations) <- metadata$spot

  # At K=52, mclust EEE returns NULL because its shared full covariance is
  # singular. BASS officially accepts either mclust or kmeans initialization;
  # use kmeans only when the requested mclust initialization is unavailable.
  mclust_probe <- tryCatch(
    mclust::Mclust(t(features), G = target_k, modelNames = "EEE", verbose = FALSE),
    error = function(condition) NULL
  )
  bass_init <- if (is.null(mclust_probe) || is.null(mclust_probe$classification)) {
    "kmeans"
  } else {
    "mclust"
  }
  object <- createBASSObject(
    X = list(features), xy = list(locations), C = target_k, R = target_k,
    init_method = bass_init, k = 6, burnin = 2000, nsample = 5000,
    beta_method = "SW"
  )
  object@X_run <- features
  object <- BASS.run(object)
  object <- BASS.postprocess(object, adjustLS = FALSE)
  prediction <- as.integer(object@results$z[[1]])
  extra <- c(extra, list(
    burn_in = 2000L, nsample = 5000L, dimensions = nrow(features),
    initialization = bass_init
  ))
} else if (method == "DR-SC") {
  suppressPackageStartupMessages(library(Matrix))
  suppressPackageStartupMessages(library(Rcpp))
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
  expression <- readMM(gzfile(file.path(input_dir, dataset, "expression_genes_by_spots.mtx.gz")))
  mean_x <- Matrix::rowMeans(expression)
  mean_x2 <- Matrix::rowMeans(expression ^ 2)
  variance <- pmax(0, mean_x2 - mean_x ^ 2)
  keep <- head(order(variance, decreasing = TRUE), 500L)
  X <- as.matrix(Matrix::t(expression[keep, , drop = FALSE]))
  rownames(X) <- metadata$spot
  coordinates <- if (platform == "Visium") {
    as.matrix(metadata[, c("array_row", "array_col")])
  } else {
    as.matrix(metadata[, c("pxl_x", "pxl_y")])
  }
  adjacency <- if (platform == "Visium") {
    getAdj_reg(coordinates, platform = "Visium")
  } else {
    getAdj_auto(coordinates)
  }
  fit <- DR.SC_fit(X, K = target_k, Adj_sp = adjacency, q = 15,
                   verbose = FALSE, approxPCA = TRUE, coreNum = 1)
  prediction <- as.integer(extractInfModel(fit)$clusterList[[1]])
  extra <- c(extra, list(n_features = ncol(X), dimensions = 15L))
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
for (name in names(extra)) result[[name]] <- extra[[name]]
write.csv(result, output_file, row.names = FALSE)
message(sprintf("[%s] %s complete in %.2fs", method, dataset, runtime))

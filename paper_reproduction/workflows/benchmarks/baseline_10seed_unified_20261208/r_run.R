# One frozen-profile R baseline run. Only job$seed changes between repetitions.
# INPUT: r_methods/<dataset>/<method>/seedN/config.json, created by r_dispatch.py.
suppressPackageStartupMessages(library(utils))
suppressPackageStartupMessages(library(stats))
suppressPackageStartupMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
job <- jsonlite::fromJSON(args[[1L]], simplifyVector = TRUE)
out <- dirname(args[[1L]])
warnings_seen <- character()
options(warn = 1)
set.seed(as.integer(job$seed))
started <- proc.time()[["elapsed"]]

run_model <- function() {
  input <- job$input_dir
  meta <- read.csv(file.path(input, "metadata.csv"), check.names = FALSE,
                   colClasses = c(spot = "character"))
  pca <- as.matrix(read.csv(gzfile(file.path(input, "pca50.csv.gz"))))
  target_k <- as.integer(unique(meta$target_k))
  stopifnot(length(target_k) == 1L, nrow(meta) == nrow(pca),
            !anyDuplicated(meta$spot), all(is.finite(pca)))
  platform <- unique(as.character(meta$platform))
  stopifnot(length(platform) == 1L)
  effective <- list()
  initialization <- NULL
  if (job$method == "BayesSpace") {
    suppressPackageStartupMessages(library(BayesSpace))
    suppressPackageStartupMessages(library(SingleCellExperiment))
    suppressPackageStartupMessages(library(S4Vectors))
    sce <- SingleCellExperiment(
      assays = list(logcounts = matrix(0, 1L, nrow(meta),
                         dimnames = list("unused_assay", meta$spot))),
      colData = DataFrame(array_row = meta$array_row, array_col = meta$array_col,
                          row.names = meta$spot))
    reducedDim(sce, "PCA") <- pca
    native <- BayesSpace::spatialCluster
    original_environment <- environment(native)
    original_neighbors <- get(".find_neighbors", envir = original_environment)
    runner <- native
    if (job$profile$mode != "native_Visium") {
      metadata(sce)$BayesSpace.data <- list(platform = "ST", is.enhanced = FALSE)
      edges <- read.csv(file.path(input, "neighbors_zero_based.csv"))
      n <- nrow(meta)
      stopifnot(all(edges$source >= 0 & edges$source < n),
                all(edges$target >= 0 & edges$target < n),
                all(edges$source != edges$target), !anyDuplicated(edges),
                setequal(paste(edges$source, edges$target, sep=":"),
                         paste(edges$target, edges$source, sep=":")))
      neighbors <- lapply(0:(n - 1L), function(i)
        sort(as.integer(edges$target[edges$source == i])))
      adapter <- function(sce, platform) {
        stopifnot(ncol(sce) == length(neighbors), identical(colnames(sce), meta$spot))
        sce$spot.idx <- seq_len(ncol(sce))
        sce$spot.neighbors <- vapply(neighbors, function(x)
          if (length(x)) paste(x + 1L, collapse=",") else NA_character_, character(1))
        list(sce, unname(neighbors))
      }
      if (job$profile$mode == "native_ST") {
        check <- lapply(original_neighbors(sce, "ST")[[2L]], function(x) sort(as.integer(x)))
        stopifnot(identical(unname(check), unname(neighbors)))
      } else if (job$profile$mode == "spatial_graph_adaptation") {
        local_env <- new.env(parent = original_environment)
        local_env$.find_neighbors <- adapter
        environment(runner) <- local_env
        stopifnot(identical(body(runner), body(native)))
      } else stop("Unknown BayesSpace topology")
      # Preserve the previously approved non-Visium seed position: immediately
      # before the native sampler, after input/adapter setup and package loads.
      set.seed(as.integer(job$seed))
    }
    fit <- runner(sce, q=target_k, use.dimred="PCA", d=15L,
                  platform=job$profile$platform_selector, init.method="mclust",
                  model="t", precision="equal", nrep=2000L, burn.in=400L,
                  thin=100L, gamma=job$profile$gamma,
                  save.chain=isTRUE(job$profile$save_chain),
                  chain.fname=file.path(out, "mcmc_chain.h5"))
    prediction <- as.integer(fit$spatial.cluster)
    initialization <- as.integer(fit$cluster.init)
    stopifnot(identical(get(".find_neighbors", envir=original_environment), original_neighbors),
              identical(environment(BayesSpace::spatialCluster), original_environment))
    effective <- list(dimensions=15L, nrep=2000L, burn_in=400L, thin=100L,
                      gamma=job$profile$gamma, model="t", precision="equal",
                      initialization="mclust EEE", topology=job$profile$mode,
                      namespace_unchanged=TRUE,
                      package_version=as.character(packageVersion("BayesSpace")),
                      convergence_established=FALSE)
  } else if (job$method == "BASS") {
    suppressPackageStartupMessages(library(BASS))
    features <- t(pca[, seq_len(min(20L, ncol(pca))), drop=FALSE])
    rownames(features) <- paste0("PC", seq_len(nrow(features)))
    colnames(features) <- meta$spot
    locations <- as.matrix(meta[, c("pxl_x", "pxl_y")])
    rownames(locations) <- meta$spot
    init_method <- "mclust"
    if (isTRUE(job$profile$mba_mclust_fallback)) {
      suppressPackageStartupMessages(library(mclust))
      probe <- tryCatch(mclust::Mclust(t(features), G=target_k, modelNames="EEE",
                                      verbose=FALSE), error=function(e) NULL)
      init_method <- if (is.null(probe) || is.null(probe$classification)) "kmeans" else "mclust"
    }
    object <- createBASSObject(X=list(features), xy=list(locations),
       C=target_k, R=target_k, init_method=init_method, k=6L,
       burnin=2000L, nsample=5000L, beta_method="SW")
    object@X_run <- features
    object <- BASS.run(object)
    object <- BASS.postprocess(object, adjustLS=FALSE)
    prediction <- as.integer(object@results$z[[1L]])
    effective <- list(dimensions=nrow(features), burn_in=2000L, nsample=5000L,
                      C=target_k, R=target_k, k=6L, beta_method="SW",
                      initialization=init_method, adjust_label_switching=FALSE,
                      package_version=as.character(packageVersion("BASS")))
  } else if (job$method == "DR-SC") {
    suppressPackageStartupMessages(library(Matrix))
    suppressPackageStartupMessages(library(Rcpp))
    suppressPackageStartupMessages(library(mclust))
    suppressPackageStartupMessages(library(irlba))
    suppressPackageStartupMessages(library(CompQuadForm))
    suppressPackageStartupMessages(library(MASS))
    suppressPackageStartupMessages(library(purrr))
    assign("DataFrame", data.frame, envir=.GlobalEnv)
    drsc_root <- file.path("third_party", "dlpfc_benchmarks", "DR.SC")
    dll <- dyn.load(file.path(drsc_root, "src", "DR.SC.dll"))
    registered <- getDLLRegisteredRoutines(dll)$.Call
    for (symbol_name in names(registered))
      assign(symbol_name, registered[[symbol_name]], envir=.GlobalEnv)
    source(file.path(drsc_root, "R", "RcppExports.R"), local=.GlobalEnv)
    source(file.path(drsc_root, "R", "main.R"), local=.GlobalEnv)
    expression <- readMM(gzfile(file.path(input, "expression_genes_by_spots.mtx.gz")))
    mean_x <- Matrix::rowMeans(expression)
    variance <- pmax(0, Matrix::rowMeans(expression ^ 2) - mean_x ^ 2)
    keep <- head(order(variance, decreasing=TRUE), 500L)
    X <- as.matrix(Matrix::t(expression[keep, , drop=FALSE]))
    rownames(X) <- meta$spot
    coordinates <- if (platform == "Visium")
      as.matrix(meta[, c("array_row", "array_col")]) else as.matrix(meta[, c("pxl_x", "pxl_y")])
    adjacency <- if (platform == "Visium") getAdj_reg(coordinates, platform="Visium") else getAdj_auto(coordinates)
    fit <- DR.SC_fit(X, K=target_k, Adj_sp=adjacency, q=15L,
                     verbose=FALSE, approxPCA=TRUE, coreNum=1L)
    prediction <- as.integer(extractInfModel(fit)$clusterList[[1L]])
    effective <- list(n_features=ncol(X), dimensions=15L, approxPCA=TRUE,
                      coreNum=1L, feature_indices_one_based=keep,
                      native_core="third_party/dlpfc_benchmarks/DR.SC/src/DR.SC.dll")
  } else stop("Unknown method")
  stopifnot(length(prediction) == nrow(meta), all(is.finite(prediction)), all(prediction >= 1L))
  result <- data.frame(spot=meta$spot, prediction=prediction,
                       runtime_seconds=proc.time()[["elapsed"]]-started,
                       target_k=target_k, stringsAsFactors=FALSE)
  if (!is.null(initialization)) result$initialization <- initialization
  write.csv(result, file.path(out, "predictions.csv"), row.names=FALSE)
  list(status="success", method=job$method, dataset=job$dataset, seed=job$seed,
       n_spots=nrow(meta), target_k=target_k, predicted_k=length(unique(prediction)),
       effective_profile=effective, runtime_seconds=proc.time()[["elapsed"]]-started)
}

result <- tryCatch(withCallingHandlers(run_model(), warning=function(w) {
    warnings_seen <<- c(warnings_seen, conditionMessage(w))
  }), error=function(e) list(status="failed", method=job$method, dataset=job$dataset,
                          seed=job$seed, error=conditionMessage(e),
                          runtime_seconds=proc.time()[["elapsed"]]-started))
result$warnings <- unique(warnings_seen)
result$R_version <- R.version.string
result$thread_budget <- list(OMP=Sys.getenv("OMP_NUM_THREADS"), BLAS=Sys.getenv("OPENBLAS_NUM_THREADS"))
jsonlite::write_json(result, file.path(out, "run_result.json"), auto_unbox=TRUE, pretty=TRUE, digits=NA)
capture.output(sessionInfo(), file=file.path(out, "sessionInfo.txt"))
message(job$method, " / ", job$dataset, " / seed ", job$seed, ": ", result$status,
        "; elapsed ", round(result$runtime_seconds,2), " s")
if (result$status != "success") quit(status=1L)

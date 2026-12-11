# Native BayesSpace sampler with an explicit call-local neighbor adaptation.
# Arguments: INPUT_DIR OUTPUT_DIR DATASET [NREP=2000] [BURN=400] [SEED=0]
# Original package namespace, historical results and manuscript files are untouched.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) >= 3L)
input_dir <- args[[1]]
output_dir <- args[[2]]
dataset <- args[[3]]
nrep <- if (length(args) >= 4L) as.integer(args[[4]]) else 2000L
burn <- if (length(args) >= 5L) as.integer(args[[5]]) else 400L
seed <- if (length(args) >= 6L) as.integer(args[[6]]) else 0L
thin <- 100L
stopifnot(nrep >= 100L, nrep %% thin == 0L, burn >= 0L, burn < nrep)

suppressPackageStartupMessages(library(utils))
suppressPackageStartupMessages(library(stats))
suppressPackageStartupMessages(library(BayesSpace))
suppressPackageStartupMessages(library(SingleCellExperiment))
suppressPackageStartupMessages(library(S4Vectors))
suppressPackageStartupMessages(library(jsonlite))

native <- BayesSpace::spatialCluster
native_namespace <- environment(native)
native_neighbors <- get('.find_neighbors', envir = native_namespace)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
job_dir <- file.path(input_dir, dataset)
meta <- read.csv(file.path(job_dir, 'metadata.csv'), check.names = FALSE)
pca <- as.matrix(read.csv(gzfile(file.path(job_dir, 'pca50.csv.gz'))))
edges <- read.csv(file.path(job_dir, 'neighbors_zero_based.csv'))
protocol <- jsonlite::fromJSON(file.path(job_dir, 'protocol.json'))
stopifnot(nrow(meta) == nrow(pca), ncol(pca) >= 15L,
          !anyDuplicated(meta$spot), all(is.finite(pca)),
          length(unique(meta$target_k)) == 1L)
n <- nrow(meta)
stopifnot(all(edges$source >= 0 & edges$source < n),
          all(edges$target >= 0 & edges$target < n),
          all(edges$source != edges$target), !anyDuplicated(edges))
edge_key <- paste(edges$source, edges$target, sep = ':')
stopifnot(setequal(edge_key, paste(edges$target, edges$source, sep = ':')))
neighbors <- lapply(0:(n-1L), function(i) sort(as.integer(edges$target[edges$source == i])))
stopifnot(all(vapply(neighbors, function(x) !anyDuplicated(x), logical(1))))

placeholder <- matrix(0, 1L, n, dimnames = list('unused_assay', as.character(meta$spot)))
sce <- SingleCellExperiment(
    assays = list(logcounts = placeholder),
    colData = DataFrame(array_row = meta$array_row, array_col = meta$array_col,
                        row.names = as.character(meta$spot)))
reducedDim(sce, 'PCA') <- pca
# Metadata initialization avoids accidental inherited state from prior calls.
metadata(sce)$BayesSpace.data <- list(platform = 'ST', is.enhanced = FALSE)

graph_adapter <- function(sce, platform) {
    stopifnot(ncol(sce) == length(neighbors),
              identical(colnames(sce), as.character(meta$spot)))
    sce$spot.idx <- seq_len(ncol(sce))
    sce$spot.neighbors <- vapply(neighbors, function(x)
        if (length(x)) paste(x + 1L, collapse = ',') else NA_character_, character(1))
    message('Call-local spatial graph: ', sum(lengths(neighbors) > 0L), '/', ncol(sce), ' spots with neighbors.')
    list(sce, unname(neighbors))
}

if (identical(protocol$mode, 'native_ST')) {
    # Verify the Python audit graph exactly equals native BayesSpace ST adjacency.
    check <- native_neighbors(sce, 'ST')[[2]]
    check <- lapply(check, function(x) sort(as.integer(x)))
    stopifnot(identical(unname(check), unname(neighbors)))
    runner <- native
    neighbor_validation <- 'Exact equality to native .find_neighbors(ST)'
} else if (identical(protocol$mode, 'spatial_graph_adaptation')) {
    # Copy a closure and replace its lookup locally, never mutate the namespace.
    runner <- native
    local_env <- new.env(parent = native_namespace)
    local_env$.find_neighbors <- graph_adapter
    environment(runner) <- local_env
    stopifnot(identical(get('.find_neighbors', envir = native_namespace), native_neighbors),
              identical(body(runner), body(native)))
    neighbor_validation <- 'Validated symmetric, zero-indexed spatial graph; unchanged native function body and sampler'
} else {
    stop('Unsupported protocol mode')
}

set.seed(seed)
message(dataset, ': ', protocol$display_name, '; n=', n,
        ', q=', meta$target_k[[1]], ', seed=', seed, ', nrep=', nrep,
        ', burn=', burn, ', gamma=', protocol$gamma)
started <- proc.time()[['elapsed']]
fit <- runner(sce, q = as.integer(meta$target_k[[1]]), use.dimred = 'PCA', d = 15L,
              platform = 'ST', init.method = 'mclust', model = 't', precision = 'equal',
              nrep = nrep, burn.in = burn, thin = thin, gamma = as.numeric(protocol$gamma),
              save.chain = TRUE, chain.fname = file.path(output_dir, paste0(dataset, '_chain.h5')))
elapsed <- proc.time()[['elapsed']] - started
labels <- as.integer(fit$spatial.cluster)
stopifnot(length(labels) == n, all(is.finite(labels)), all(labels >= 1L),
          identical(get('.find_neighbors', envir = native_namespace), native_neighbors))
result <- data.frame(spot = as.character(meta$spot), prediction = labels,
                     initialization = as.integer(fit$cluster.init), runtime_seconds = elapsed)
write.csv(result, file.path(output_dir, paste0(dataset, '.csv')), row.names = FALSE)
details <- list(dataset = dataset, method = protocol$display_name, mode = protocol$mode,
                original_platform = unique(meta$platform), platform_selector = 'ST',
                adjacency = protocol$adjacency_rule, neighbor_validation = neighbor_validation,
                BayesSpace_version = as.character(packageVersion('BayesSpace')),
                R_version = R.version.string, n_spots = n, target_k = meta$target_k[[1]],
                predicted_k = length(unique(labels)), dimensions = 15L, seed = seed,
                nrep = nrep, burn_in = burn, thin = thin, gamma = protocol$gamma,
                model = 't', precision = 'equal', init_method = 'mclust EEE',
                retained_mcmc_draws = (nrep %/% thin) - (burn %/% thin),
                runtime_seconds = elapsed, preprocessing = 'Frozen shared external benchmark PCA; not recomputed or label-selected',
                limitations = 'Compute-bounded single chain; convergence has not been established',
                package_namespace_unchanged = TRUE)
jsonlite::write_json(details, file.path(output_dir, paste0(dataset, '.json')), auto_unbox = TRUE, pretty = TRUE, digits = NA)
capture.output(sessionInfo(), file = file.path(output_dir, paste0(dataset, '_sessionInfo.txt')))
message('Completed ', dataset, ' in ', round(elapsed, 2), ' seconds; ', length(unique(labels)), ' nonempty classes.')

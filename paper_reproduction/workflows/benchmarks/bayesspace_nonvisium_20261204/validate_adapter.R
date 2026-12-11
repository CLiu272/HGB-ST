# Regression test for call-local BayesSpace neighbor injection.
# Run with the same installed-package/library environment as run.R.
# Only a synthetic 5 x 5 square grid is sampled; no dataset files are read.

# The benchmark launcher may set R_DEFAULT_PACKAGES=NULL.
suppressPackageStartupMessages(library(utils))
suppressPackageStartupMessages(library(stats))
suppressPackageStartupMessages(library(BayesSpace))
suppressPackageStartupMessages(library(SingleCellExperiment))
suppressPackageStartupMessages(library(S4Vectors))

native <- BayesSpace::spatialCluster
native_namespace <- environment(native)
native_neighbors <- get(".find_neighbors", envir = native_namespace,
                        inherits = FALSE)
native_body <- body(native)

grid <- expand.grid(array_col = seq_len(5L), array_row = seq_len(5L))
n <- nrow(grid)
spot_names <- sprintf("synthetic_%02d", seq_len(n))
init <- as.integer(ifelse(grid$array_col <= 2L, 1L,
                          ifelse(grid$array_col <= 4L, 2L, 3L)))
# Deterministic, non-collinear reduced features, with three separated groups.
# These are supplied directly as PCA input to isolate neighbor injection.
pca <- cbind(
    PC1 = 4 * (init - 2L) + sin(seq_len(n)) / 5,
    PC2 = (grid$array_row - 3L) / 3 + cos(seq_len(n)) / 7,
    PC3 = sin(grid$array_col * grid$array_row) / 2 + seq_len(n) / 100
)
rownames(pca) <- spot_names
sce <- SingleCellExperiment(
    assays = list(logcounts = matrix(
        0, nrow = 1L, ncol = n,
        dimnames = list("unused_synthetic_assay", spot_names)
    )),
    colData = DataFrame(
        array_row = grid$array_row,
        array_col = grid$array_col,
        row.names = spot_names
    )
)
reducedDim(sce, "PCA") <- pca
metadata(sce)$BayesSpace.data <- list(platform = "ST", is.enhanced = FALSE)

# Capture the actual installed package's native four-neighbor graph.
native_neighbor_result <- native_neighbors(sce, "ST")
neighbors <- native_neighbor_result[[2L]]
stopifnot(length(neighbors) == n,
          identical(sort(lengths(neighbors)),
                    sort(c(rep(2L, 4L), rep(3L, 12L), rep(4L, 9L)))),
          sum(lengths(neighbors)) == 80L)
for (i in seq_len(n)) {
    nbrs <- neighbors[[i]]
    stopifnot(all(nbrs >= 0L & nbrs < n),
              !any(nbrs == i - 1L), !anyDuplicated(nbrs))
}

graph_adapter <- function(sce, platform) {
    stopifnot(identical(platform, "ST"), ncol(sce) == length(neighbors),
              identical(colnames(sce), spot_names))
    sce$spot.idx <- seq_len(ncol(sce))
    # The SCE annotation is one-based; only the C++ list is zero-based.
    sce$spot.neighbors <- vapply(neighbors, function(x) {
        if (length(x)) paste(x + 1L, collapse = ",") else NA_character_
    }, character(1))
    list(sce, unname(neighbors))
}
injected_neighbor_result <- graph_adapter(sce, "ST")
# Native vapply() preserves split-list names ("1", ..., "25") in this
# annotation; its returned C++ neighbor list is explicitly unnamed. The
# adapter regenerates the same annotation values from that unnamed list.
# Compare values in SCE column order, ignoring only the names attribute.
stopifnot(identical(injected_neighbor_result[[2L]], neighbors),
          identical(injected_neighbor_result[[1L]]$spot.idx,
                    native_neighbor_result[[1L]]$spot.idx),
          identical(unname(injected_neighbor_result[[1L]]$spot.neighbors),
                    unname(native_neighbor_result[[1L]]$spot.neighbors)))

# Replace lookup only on this copied closure, never in the package namespace.
runner <- native
local_env <- new.env(parent = native_namespace)
local_env$.find_neighbors <- graph_adapter
environment(runner) <- local_env
stopifnot(identical(body(runner), native_body),
          identical(parent.env(environment(runner)), native_namespace),
          identical(environment(BayesSpace::spatialCluster), native_namespace),
          identical(get(".find_neighbors", envir = native_namespace,
                        inherits = FALSE), native_neighbors))

run_tiny_chain <- function(cluster_function) {
    cluster_function(
        sce, q = 3L, use.dimred = "PCA", d = 3L, platform = "ST",
        init = init, model = "t", precision = "equal", gamma = 2,
        nrep = 200L, burn.in = 0L, thin = 100L, save.chain = FALSE
    )
}
set.seed(271828L)
fit_native <- run_tiny_chain(native)
native_rng_state <- .Random.seed
set.seed(271828L)
fit_injected <- run_tiny_chain(runner)

stopifnot(
    identical(fit_native$spatial.cluster, fit_injected$spatial.cluster),
    identical(fit_native$cluster.init, fit_injected$cluster.init),
    identical(as.integer(fit_native$cluster.init), init),
    identical(native_rng_state, .Random.seed),
    identical(body(BayesSpace::spatialCluster), native_body),
    identical(environment(BayesSpace::spatialCluster), native_namespace),
    identical(get(".find_neighbors", envir = native_namespace,
                  inherits = FALSE), native_neighbors)
)
cat("PASS: native ST and call-local neighbor injection produced identical\n",
    "      final labels, explicit initialization, and final RNG state.\n",
    "      Native BayesSpace namespace and function body are unchanged.\n",
    "      Synthetic grid: 25 spots, 40 undirected edges; t/equal, gamma=2,\n",
    "      d=3, nrep=200, burn.in=0, thin=100; BayesSpace ",
    as.character(packageVersion("BayesSpace")), ".\n", sep = "")

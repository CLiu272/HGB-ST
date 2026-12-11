suppressPackageStartupMessages(library(utils))
suppressPackageStartupMessages(library(stats))
suppressPackageStartupMessages(library(jsonlite))
packages <- c("BayesSpace","BASS","SingleCellExperiment","S4Vectors","Matrix",
              "Rcpp","mclust","irlba","CompQuadForm","MASS","purrr")
versions <- lapply(packages, function(p) {
  stopifnot(requireNamespace(p, quietly=TRUE))
  as.character(packageVersion(p))
})
names(versions) <- packages
dll <- dyn.load("third_party/dlpfc_benchmarks/DR.SC/src/DR.SC.dll")
stopifnot(length(getDLLRegisteredRoutines(dll)$.Call) > 0L)
out <- "results/baseline_10seed_unified_20261208/r_methods"
dir.create(out, recursive=TRUE, showWarnings=FALSE)
write_json(list(R=R.version.string, packages=versions, native_DRSC_symbols=length(getDLLRegisteredRoutines(dll)$.Call),
                R_HOME=Sys.getenv("R_HOME"), R_LIBS=Sys.getenv("R_LIBS"),
                thread_budget=Sys.getenv(c("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"))),
           file.path(out,"environment.json"), auto_unbox=TRUE, pretty=TRUE)
capture.output(sessionInfo(), file=file.path(out,"environment_sessionInfo.txt"))
cat("R environment OK;", R.version.string, "\n")
print(versions)

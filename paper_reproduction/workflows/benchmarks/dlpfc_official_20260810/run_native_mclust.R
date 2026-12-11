args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript run_native_mclust.R JOBS_CSV OUTPUT_DIR")
}

suppressPackageStartupMessages(library(mclust))
jobs <- read.csv(args[[1]], stringsAsFactors = FALSE)
output_dir <- args[[2]]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

set.seed(0)
for (i in seq_len(nrow(jobs))) {
  job <- jobs[i, ]
  message(sprintf("[mclust] %s %s K=%d", job$method, job$dataset, job$target_k))
  embedding <- as.matrix(read.csv(job$input, header = FALSE, check.names = FALSE))
  started <- proc.time()[["elapsed"]]
  fit <- Mclust(
    embedding,
    G = as.integer(job$target_k),
    modelNames = "EEE",
    verbose = FALSE
  )
  runtime <- proc.time()[["elapsed"]] - started
  if (is.null(fit$classification)) {
    stop(sprintf("mclust failed for %s/%s", job$method, job$dataset))
  }
  out <- data.frame(
    prediction = as.integer(fit$classification),
    runtime_seconds = runtime,
    bic = as.numeric(fit$bic)
  )
  method_dir <- file.path(output_dir, job$method)
  dir.create(method_dir, recursive = TRUE, showWarnings = FALSE)
  write.csv(out, file.path(method_dir, paste0(job$dataset, ".csv")), row.names = FALSE)
}


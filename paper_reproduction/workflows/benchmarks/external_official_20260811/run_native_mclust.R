args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L) {
  stop("Usage: Rscript run_native_mclust.R JOBS_CSV OUTPUT_DIR")
}

suppressPackageStartupMessages(library(mclust))

jobs_file <- args[[1]]
output_dir <- args[[2]]
jobs <- read.csv(jobs_file, check.names = FALSE, stringsAsFactors = FALSE)

for (row_index in seq_len(nrow(jobs))) {
  job <- jobs[row_index, , drop = FALSE]
  set.seed(0)
  embedding <- as.matrix(
    read.csv(gzfile(job$input[[1]]), header = FALSE, check.names = FALSE)
  )
  started <- proc.time()[["elapsed"]]
  fit <- Mclust(
    embedding,
    G = as.integer(job$target_k[[1]]),
    modelNames = "EEE",
    verbose = FALSE
  )
  elapsed <- proc.time()[["elapsed"]] - started

  method_dir <- file.path(output_dir, job$method[[1]])
  dir.create(method_dir, recursive = TRUE, showWarnings = FALSE)
  result <- data.frame(
    prediction = as.integer(fit$classification),
    runtime_seconds = elapsed,
    bic = as.numeric(fit$bic)[[1]]
  )
  output_file <- file.path(method_dir, paste0(job$dataset[[1]], ".csv"))
  write.csv(result, output_file, row.names = FALSE)
  message(
    job$method[[1]], " / ", job$dataset[[1]],
    ": K=", job$target_k[[1]], ", runtime=", round(elapsed, 2), "s"
  )
}

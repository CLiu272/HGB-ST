# Separate recovery runner; the frozen r_run.R and installed BASS stay unchanged.
source("benchmarks/baseline_10seed_unified_20261208/r_bass_guard.R",local=.GlobalEnv)
.bass_recovery_state <- new.env()
.bass_native_original <- NULL
.bass_make_local_guard <- function() {
  .bass_native_original <<- BASS::BASS.run
  .make_guarded_bass_run(.bass_recovery_state,.bass_native_original)
}
.frozen_source <- readLines("benchmarks/baseline_10seed_unified_20261208/r_run.R",warn=FALSE)
.needle <- "    suppressPackageStartupMessages(library(BASS))"
stopifnot(sum(.frozen_source==.needle)==1L)
.index <- which(.frozen_source==.needle)
.frozen_source <- append(.frozen_source,"    BASS.run <- .bass_make_local_guard()",after=.index)
eval(parse(text=.frozen_source),envir=.GlobalEnv)
# The frozen runner exits nonzero itself on failure. A success reaches here.
stopifnot(identical(BASS::BASS.run,.bass_native_original))
.recovery_config <- jsonlite::fromJSON(commandArgs(trailingOnly=TRUE)[[1L]])
stopifnot(.recovery_config$method=="BASS",.recovery_config$dataset=="Mouse_Brain_Anterior_K52",
          .recovery_config$seed==8L,.bass_recovery_state$fallback_applied,
          .bass_recovery_state$pre_call_rng_restored)
.result_file <- file.path(dirname(commandArgs(trailingOnly=TRUE)[[1L]]),"run_result.json")
.details <- jsonlite::fromJSON(.result_file,simplifyVector=FALSE)
.details$effective_profile$precheck_initialization <- .details$effective_profile$initialization
.details$effective_profile$initialization <- .bass_recovery_state$actual_method
.details$numerical_initialization_recovery <- list(
  policy="actual initializer validity extends existing unavailable-mclust fallback",
  actual_failed_initializer=.bass_recovery_state$actual_initializer,
  pre_BASS_run_RNG_restored=TRUE,native_namespace_unchanged=TRUE,
  native_sampler_and_hyperparameters_unchanged=TRUE,
  failure_attempt_retained=.recovery_config$recovery_of)
jsonlite::write_json(.details,.result_file,auto_unbox=TRUE,pretty=TRUE,digits=NA)
message("Recovery completed with native kmeans initialization and unchanged native sampler.")

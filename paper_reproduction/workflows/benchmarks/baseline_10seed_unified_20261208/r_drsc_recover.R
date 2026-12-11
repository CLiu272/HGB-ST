source("benchmarks/baseline_10seed_unified_20261208/r_drsc_guard.R",local=.GlobalEnv)
.drsc_graph_state<-new.env()
.drsc_native_graph<-NULL
.drsc_make_local_guard<-function(native) {
  force(native);.drsc_native_graph<<-native
  .make_drsc_graph_guard(native,.drsc_graph_state)
}
.frozen_source<-readLines("benchmarks/baseline_10seed_unified_20261208/r_run.R",warn=FALSE)
.needle<-'    source(file.path(drsc_root, "R", "main.R"), local=.GlobalEnv)'
stopifnot(sum(.frozen_source==.needle)==1L)
.index<-which(.frozen_source==.needle)
.frozen_source<-append(.frozen_source,"    getAdj_auto <- .drsc_make_local_guard(getAdj_auto)",after=.index)
eval(parse(text=.frozen_source),envir=.GlobalEnv)
stopifnot(identical(getAdj_auto,.drsc_native_graph),.drsc_graph_state$fallback_applied)
.recovery_config<-jsonlite::fromJSON(commandArgs(trailingOnly=TRUE)[[1L]])
stopifnot(.recovery_config$method=="DR-SC",.recovery_config$dataset=="STARmap_visual_cortex",.recovery_config$seed==7L)
.folder<-dirname(commandArgs(trailingOnly=TRUE)[[1L]])
saveRDS(.drsc_graph_state$graph,file.path(.folder,"recovery_spatial_graph.rds"))
.file<-file.path(.folder,"run_result.json")
.details<-jsonlite::fromJSON(.file,simplifyVector=FALSE)
.details$numerical_graph_bracket_recovery<-list(
  policy="failure-triggered geometry-only upper-bracket robustness amendment",
  details=.drsc_graph_state$details,
  graph_function_and_native_model_unchanged=TRUE,
  original_failure_attempt_retained=.recovery_config$recovery_of)
jsonlite::write_json(.details,.file,auto_unbox=TRUE,pretty=TRUE,digits=NA)
message("DR-SC numerical bracket recovery complete; native degree criterion/model and RNG stream retained.")

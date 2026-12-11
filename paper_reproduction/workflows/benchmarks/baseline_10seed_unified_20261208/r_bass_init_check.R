suppressPackageStartupMessages(library(utils))
suppressPackageStartupMessages(library(stats))
suppressPackageStartupMessages(library(jsonlite))
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==2L)
job <- fromJSON(args[[1L]])
dest <- args[[2L]]
dir.create(dest, recursive=TRUE, showWarnings=FALSE)
source("benchmarks/baseline_10seed_unified_20261208/r_bass_guard.R", local=.GlobalEnv)
set.seed(as.integer(job$seed))
meta <- read.csv(file.path(job$input_dir,"metadata.csv"),check.names=FALSE,
                 colClasses=c(spot="character"))
pca <- as.matrix(read.csv(gzfile(file.path(job$input_dir,"pca50.csv.gz"))))
suppressPackageStartupMessages(library(BASS))
features <- t(pca[,seq_len(20L),drop=FALSE])
rownames(features) <- paste0("PC",seq_len(nrow(features)))
colnames(features) <- meta$spot
locations <- as.matrix(meta[,c("pxl_x","pxl_y")]);rownames(locations)<-meta$spot
suppressPackageStartupMessages(library(mclust))
target_k <- as.integer(meta$target_k[[1L]])
probe <- tryCatch(mclust::Mclust(t(features),G=target_k,modelNames="EEE",verbose=FALSE),error=function(e)NULL)
init_method <- if(is.null(probe)||is.null(probe$classification)) "kmeans" else "mclust"
object <- createBASSObject(X=list(features),xy=list(locations),C=target_k,R=target_k,
                          init_method=init_method,k=6L,burnin=2000L,nsample=5000L,beta_method="SW")
object@X_run <- features
pre_rng <- get(".Random.seed",envir=.GlobalEnv)
native <- BASS::BASS.run
native_init <- .bass_init_only(native)
baseline <- native_init(object)
assign(".Random.seed",pre_rng,envir=.GlobalEnv)
state <- new.env()
guarded <- .make_guarded_bass_run(state,native)
guarded_init <- .bass_init_only(guarded)
environment(guarded_init)$.guard_native_run <- native_init
checked <- guarded_init(object)
baseline_valid <- length(baseline$init_c)==nrow(meta) && length(baseline$init_z)==nrow(meta) &&
  is.matrix(baseline$init_mu) && identical(dim(baseline$init_mu),c(20L,target_k))
if(baseline_valid) {
  stopifnot(!state$fallback_applied,identical(baseline,checked))
} else {
  stopifnot(job$seed==8L,state$fallback_applied,state$pre_call_rng_restored,
            length(checked$init_c)==nrow(meta),length(checked$init_z)==nrow(meta),
            checked$method=="kmeans")
}
stopifnot(identical(BASS::BASS.run,native))
saveRDS(baseline,file.path(dest,"native_initialization.rds"))
saveRDS(checked,file.path(dest,"guarded_initialization.rds"))
write_json(list(seed=job$seed,status="success",probe_initialization=init_method,
  native_initialization_valid=baseline_valid,
  native_n_init_c=length(baseline$init_c),native_n_init_z=length(baseline$init_z),
  valid_path_initializer_and_rng_exactly_identical=if(baseline_valid)identical(baseline,checked)else NULL,
  numerical_fallback_applied=state$fallback_applied,
  pre_call_rng_restored=if(state$fallback_applied)state$pre_call_rng_restored else NULL,
  native_namespace_unchanged=TRUE,posterior_sampler_invoked=FALSE),
  file.path(dest,"result.json"),auto_unbox=TRUE,pretty=TRUE,digits=NA)
cat("INIT CHECK PASS seed",job$seed,"valid-original",baseline_valid,"fallback",state$fallback_applied,"\n")

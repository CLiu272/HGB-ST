suppressPackageStartupMessages(library(utils))
suppressPackageStartupMessages(library(stats))
suppressPackageStartupMessages(library(jsonlite))
args <- commandArgs(trailingOnly=TRUE);stopifnot(length(args)==2L)
job<-fromJSON(args[[1L]]);dest<-args[[2L]]
dir.create(dest,recursive=TRUE,showWarnings=FALSE)
source("benchmarks/baseline_10seed_unified_20261208/r_drsc_guard.R",local=.GlobalEnv)
set.seed(as.integer(job$seed))
meta<-read.csv(file.path(job$input_dir,"metadata.csv"),check.names=FALSE,colClasses=c(spot="character"))
pca<-as.matrix(read.csv(gzfile(file.path(job$input_dir,"pca50.csv.gz"))))
suppressPackageStartupMessages(library(Matrix))
suppressPackageStartupMessages(library(Rcpp))
suppressPackageStartupMessages(library(mclust))
suppressPackageStartupMessages(library(irlba))
suppressPackageStartupMessages(library(CompQuadForm))
suppressPackageStartupMessages(library(MASS))
suppressPackageStartupMessages(library(purrr))
DataFrame<-data.frame
drsc_root<-"third_party/dlpfc_benchmarks/DR.SC"
dll<-dyn.load(file.path(drsc_root,"src/DR.SC.dll"))
registered<-getDLLRegisteredRoutines(dll)$.Call
for(symbol_name in names(registered))assign(symbol_name,registered[[symbol_name]],envir=.GlobalEnv)
source(file.path(drsc_root,"R/RcppExports.R"),local=.GlobalEnv)
source(file.path(drsc_root,"R/main.R"),local=.GlobalEnv)
expression<-readMM(gzfile(file.path(job$input_dir,"expression_genes_by_spots.mtx.gz")))
mean_x<-Matrix::rowMeans(expression)
variance<-pmax(0,Matrix::rowMeans(expression^2)-mean_x^2)
keep<-head(order(variance,decreasing=TRUE),500L)
X<-as.matrix(Matrix::t(expression[keep,,drop=FALSE]));rownames(X)<-meta$spot
platform<-unique(meta$platform)
coordinates<-if(platform=="Visium")as.matrix(meta[,c("array_row","array_col")]) else as.matrix(meta[,c("pxl_x","pxl_y")])
pre_rng<-get(".Random.seed",envir=.GlobalEnv)
if(platform=="Visium") {
  baseline<-getAdj_reg(coordinates,platform="Visium")
  baseline_rng<-get(".Random.seed",envir=.GlobalEnv)
  assign(".Random.seed",pre_rng,envir=.GlobalEnv)
  checked<-getAdj_reg(coordinates,platform="Visium")
  checked_rng<-get(".Random.seed",envir=.GlobalEnv)
  valid<-TRUE; fallback<-FALSE;details<-list(mode="native_Visium_path_not_modified")
} else {
  native<-getAdj_auto
  baseline<-tryCatch(native(coordinates),error=function(e)e)
  baseline_rng<-get(".Random.seed",envir=.GlobalEnv)
  assign(".Random.seed",pre_rng,envir=.GlobalEnv)
  state<-new.env()
  guarded<-.make_drsc_graph_guard(native,state)
  checked<-guarded(coordinates)
  checked_rng<-get(".Random.seed",envir=.GlobalEnv)
  valid<-!inherits(baseline,"error");fallback<-state$fallback_applied
  details<-if(fallback)state$details else list(mode=state$mode)
  stopifnot(identical(getAdj_auto,native))
}
if(valid) {
  stopifnot(identical(baseline,checked),identical(baseline_rng,checked_rng),!fallback)
} else {
  stopifnot(job$dataset=="STARmap_visual_cortex",job$seed==7L,fallback,
            identical(baseline_rng,checked_rng))
}
saveRDS(baseline,file.path(dest,"native_graph.rds"))
saveRDS(checked,file.path(dest,"guarded_graph.rds"))
saveRDS(baseline_rng,file.path(dest,"native_post_graph_rng.rds"))
saveRDS(checked_rng,file.path(dest,"guarded_post_graph_rng.rds"))
write_json(list(dataset=job$dataset,seed=job$seed,status="success",native_graph_valid=valid,
               valid_graph_and_RNG_exactly_identical=if(valid)TRUE else NULL,
               numerical_bracket_expansion=fallback,native_post_call_RNG_preserved=TRUE,
               median_degree=as.numeric(median(Matrix::rowSums(checked))),
               n_nodes=nrow(checked),directed_edges=length(checked@x),
               symmetric=isSymmetric(checked),self_edges=any(diag(checked)!=0),
               finite_binary=all(is.finite(checked@x))&&all(checked@x==1),
               model_fitting_invoked=FALSE,details=details),
           file.path(dest,"result.json"),auto_unbox=TRUE,pretty=TRUE,digits=NA)
cat("GRAPH CHECK PASS",job$dataset,job$seed,"native-valid",valid,"expanded",fallback,"\n")

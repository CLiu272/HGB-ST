# Native mclust EEE for BANKSY-compatible representations, one genuine fit per seed.
args <- commandArgs(trailingOnly=TRUE)
stopifnot(length(args)==1L)
suppressPackageStartupMessages(library(utils))
suppressPackageStartupMessages(library(stats))
suppressPackageStartupMessages(library(mclust))
jobs <- read.csv(args[[1]], stringsAsFactors=FALSE, check.names=FALSE)
valid_fit <- function(fit,n) {
  !is.null(fit) && length(fit$classification)==n &&
    all(is.finite(fit$classification)) && length(fit$bic)==1L && is.finite(fit$bic)
}
attempt <- function(y,k,seed,full_data=FALSE) {
  set.seed(as.integer(seed))
  warnings <- character();error <- '';started <- proc.time()[['elapsed']]
  fit <- tryCatch(withCallingHandlers({
    if (full_data) Mclust(y,G=k,modelNames='EEE',
      initialization=list(subset=seq_len(nrow(y))),verbose=FALSE,warn=TRUE)
    else Mclust(y,G=k,modelNames='EEE',verbose=FALSE,warn=TRUE)
  },warning=function(w){warnings<<-c(warnings,conditionMessage(w));invokeRestart('muffleWarning')}),
    error=function(e){error<<-conditionMessage(e);NULL})
  list(fit=fit,elapsed=proc.time()[['elapsed']]-started,
       warnings=paste(warnings,collapse=' | '),error=error)
}
for (i in seq_len(nrow(jobs))) {
  job <- jobs[i,,drop=FALSE]
  if (file.exists(job$output[[1]])) {
    message('BANKSY cached native fit: ',job$dataset[[1]],' seed ',job$seed[[1]])
    next
  }
  y <- as.matrix(read.csv(job$input[[1]],header=FALSE,check.names=FALSE))
  attempts <- list(attempt(y,as.integer(job$target_k[[1]]),job$seed[[1]]))
  initialization <- 'default'
  if (!valid_fit(attempts[[1]]$fit,nrow(y))) {
    attempts[[2]] <- attempt(y,as.integer(job$target_k[[1]]),job$seed[[1]],full_data=TRUE)
    initialization <- 'full-data hierarchical initialization fallback'
  }
  attempt_table <- do.call(rbind,lapply(seq_along(attempts),function(j) {
    a <- attempts[[j]];data.frame(attempt=j,initialization=if(j==1L)'default' else 'full-data fallback',
      valid=valid_fit(a$fit,nrow(y)),runtime_seconds=a$elapsed,warnings=a$warnings,error=a$error)
  }))
  write.csv(attempt_table,sub('native_mclust.csv$','native_mclust_attempts.csv',job$output[[1]]),row.names=FALSE)
  fit <- attempts[[length(attempts)]]$fit
  stopifnot(valid_fit(fit,nrow(y)))
  elapsed <- sum(vapply(attempts,function(a)a$elapsed,numeric(1)))
  write.csv(data.frame(prediction=as.integer(fit$classification),
                      native_runtime_seconds=elapsed,bic=as.numeric(fit$bic)[[1]],
                      initialization_used=initialization,fallback_used=length(attempts)>1L),
            job$output[[1]],row.names=FALSE)
  message('BANKSY native completed: ',job$dataset[[1]],' seed ',job$seed[[1]],
          ' in ',round(elapsed,2),'s; mclust ',as.character(packageVersion('mclust')))
}

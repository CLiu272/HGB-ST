args <- commandArgs(trailingOnly=TRUE)
if (!(length(args) %in% c(2L,3L))) stop('Usage: neural_mclust_policy.R JOBS_CSV OUTPUT_ROOT [retry]')
suppressPackageStartupMessages(library(utils))
suppressPackageStartupMessages(library(stats))
suppressPackageStartupMessages(library(mclust))
jobs <- read.csv(args[[1]], stringsAsFactors=FALSE, check.names=FALSE)
root <- args[[2]]
retry_only <- length(args)==3L && args[[3]]=='retry'
cat('R:',R.version.string,'\nmclust:',as.character(packageVersion('mclust')),'\n')

valid_fit <- function(fit,n) {
  !is.null(fit) && !is.null(fit$classification) && length(fit$classification)==n &&
    all(is.finite(fit$classification)) && !is.null(fit$bic) &&
    is.finite(as.numeric(fit$bic)[[1]])
}

attempt <- function(x,seed,k,full_hc,folder) {
  set.seed(as.integer(seed))
  messages <- character()
  started <- proc.time()[['elapsed']]
  fit <- tryCatch(withCallingHandlers({
    if (full_hc) {
      Mclust(x,G=as.integer(k),modelNames='EEE',
             initialization=list(subset=seq_len(nrow(x))),verbose=FALSE,warn=TRUE)
    } else {
      Mclust(x,G=as.integer(k),modelNames='EEE',verbose=FALSE,warn=TRUE)
    }
  },warning=function(w) {
    messages <<- c(messages,conditionMessage(w))
    invokeRestart('muffleWarning')
  }),error=function(e) {messages <<- c(messages,paste('ERROR:',conditionMessage(e)));NULL})
  elapsed <- proc.time()[['elapsed']]-started
  stage <- if(full_hc)'full_hc' else 'default'
  writeLines(messages,file.path(folder,paste0('decoder_',stage,'_warnings.txt')))
  diagnostic <- data.frame(seed=seed,target_k=k,model='EEE',stage=stage,
                           valid=valid_fit(fit,nrow(x)),runtime_seconds=elapsed,
                           classification_length=if(is.null(fit$classification))0 else length(fit$classification),
                           predicted_k=if(is.null(fit$classification))NA else length(unique(fit$classification)),
                           selected_bic=if(is.null(fit$bic))NA else as.numeric(fit$bic)[[1]],
                           hcModelName=mclust.options('hcModelName'),hcUse=mclust.options('hcUse'),
                           configured_default_subset=mclust.options('subset'))
  write.csv(diagnostic,file.path(folder,paste0('decoder_',stage,'_diagnostic.csv')),row.names=FALSE)
  list(fit=fit,elapsed=elapsed,valid=valid_fit(fit,nrow(x)),warnings=messages)
}

for(i in seq_len(nrow(jobs))) {
  job <- jobs[i,,drop=FALSE]
  folder <- file.path(root,job$method,job$dataset,paste0('seed_',job$seed))
  output <- file.path(folder,'decoder_result.csv')
  if(file.exists(output))next
  failure <- file.path(folder,'decoder_failed.txt')
  if(retry_only && !file.exists(failure))next
  marker <- file.path(folder,'training_done.json')
  while(!file.exists(marker)) {
    if(file.exists(file.path(folder,'failed.json')))break
    Sys.sleep(1)
  }
  if(!file.exists(marker))next
  log <- file.path(folder,if(retry_only)'decoder_recovery.log' else 'decoder.log')
  sink(log,append=FALSE,split=FALSE)
  outcome <- tryCatch({
    x <- as.matrix(read.csv(gzfile(file.path(folder,'artifacts','embedding.csv.gz')),header=FALSE,check.names=FALSE))
    cat('Seed:',job$seed,'G:',job$target_k,'model: EEE\n')
    default_elapsed <- NA_real_
    if(retry_only) {
      cat('Preserved earlier failed default fit; retry identical seed/K/model using full-data HC.\n')
      accepted <- attempt(x,job$seed,job$target_k,TRUE,folder)
      initialization <- 'full_data_hierarchical_fallback'
    } else {
      accepted <- attempt(x,job$seed,job$target_k,FALSE,folder)
      default_elapsed <- accepted$elapsed
      initialization <- 'native_default'
      if(!accepted$valid) {
        writeLines('Native default EEE fit was invalid; same-seed full-data HC retry follows.',failure)
        accepted <- attempt(x,job$seed,job$target_k,TRUE,folder)
        initialization <- 'full_data_hierarchical_fallback'
      }
    }
    if(!accepted$valid)stop('Native EEE full-data HC retry returned no valid full classification/finite BIC')
    fit <- accepted$fit
    elapsed <- accepted$elapsed
    if(initialization!='native_default' && is.finite(default_elapsed))elapsed <- elapsed+default_elapsed
    result <- data.frame(prediction=as.integer(fit$classification),runtime_seconds=elapsed,
                         bic=as.numeric(fit$bic)[[1]],seed=as.integer(job$seed),model='EEE',
                         mclust_version=as.character(packageVersion('mclust')),
                         initialization=initialization,failed_default_runtime_unrecorded=retry_only,
                         configured_k=as.integer(job$target_k),predicted_k=length(unique(fit$classification)))
    write.csv(result,paste0(output,'.tmp'),row.names=FALSE)
    file.rename(paste0(output,'.tmp'),output)
    if(file.exists(failure))file.rename(failure,file.path(folder,'decoder_default_failed.txt'))
    cat('Completed',job$dataset,'seed',job$seed,'accepted initialization',initialization,
        'occupied K',length(unique(fit$classification)),'\n')
    TRUE
  },error=function(e) {
    writeLines(conditionMessage(e),failure)
    cat('FAILED:',conditionMessage(e),'\n')
    FALSE
  })
  sink()
  cat(job$dataset,'seed',job$seed,if(outcome)'complete' else 'FAILED','\n')
  flush.console()
}

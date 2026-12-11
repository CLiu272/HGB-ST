args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 2L) stop('Usage: neural_mclust.R JOBS_CSV OUTPUT_ROOT')
suppressPackageStartupMessages(library(utils))
suppressPackageStartupMessages(library(stats))
suppressPackageStartupMessages(library(mclust))
jobs <- read.csv(args[[1]], stringsAsFactors=FALSE, check.names=FALSE)
root <- args[[2]]
cat('R:', R.version.string, '\nmclust:', as.character(packageVersion('mclust')), '\n')
for (i in seq_len(nrow(jobs))) {
  job <- jobs[i,,drop=FALSE]
  folder <- file.path(root, job$method, job$dataset, paste0('seed_',job$seed))
  input <- file.path(folder,'artifacts','embedding.csv.gz')
  marker <- file.path(folder,'training_done.json')
  output <- file.path(folder,'decoder_result.csv')
  if (file.exists(output)) next
  while (!file.exists(marker)) {
    if (file.exists(file.path(folder,'failed.json'))) break
    Sys.sleep(1)
  }
  if (!file.exists(marker)) next
  log <- file.path(folder,'decoder.log')
  sink(log, append=FALSE, split=FALSE)
  outcome <- tryCatch({
    cat('Training seed and decoder seed:',job$seed,'\n')
    set.seed(as.integer(job$seed))
    embedding <- as.matrix(read.csv(gzfile(input),header=FALSE,check.names=FALSE))
    started <- proc.time()[['elapsed']]
    fit <- Mclust(embedding,G=as.integer(job$target_k),modelNames='EEE',verbose=FALSE)
    elapsed <- proc.time()[['elapsed']]-started
    if (is.null(fit$classification) || length(fit$classification)!=nrow(embedding)) stop('mclust returned no full classification')
    result <- data.frame(prediction=as.integer(fit$classification),runtime_seconds=elapsed,
                         bic=as.numeric(fit$bic)[[1]],seed=as.integer(job$seed),
                         model='EEE',mclust_version=as.character(packageVersion('mclust')))
    write.csv(result,paste0(output,'.tmp'),row.names=FALSE)
    file.rename(paste0(output,'.tmp'),output)
    cat('Completed',job$dataset,'seed',job$seed,'seconds',elapsed,'\n')
    TRUE
  },error=function(e) {
    writeLines(conditionMessage(e),file.path(folder,'decoder_failed.txt'))
    cat('FAILED:',conditionMessage(e),'\n')
    FALSE
  })
  sink()
  cat(job$dataset,'seed',job$seed,if(outcome)'complete' else 'FAILED','\n')
  flush.console()
}

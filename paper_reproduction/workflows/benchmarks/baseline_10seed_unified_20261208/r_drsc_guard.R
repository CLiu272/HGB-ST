# A disclosed, failure-triggered upper-bracket robustness amendment. The native
# median-degree target, bisection and DR-SC model remain unchanged.
.make_drsc_graph_guard <- function(native, state) {
  force(native)
  function(pos, lower.med=4, upper.med=6, radius.upper=NULL) {
    pre_rng <- get(".Random.seed",envir=.GlobalEnv)
    error <- NULL
    graph <- tryCatch(native(pos,lower.med=lower.med,upper.med=upper.med,radius.upper=radius.upper),
                      error=function(e){error <<- e; NULL})
    if(is.null(error)) {
      state$fallback_applied <- FALSE
      state$mode <- "native_valid_path"
      return(graph)
    }
    exact <- "The radius.upper is too smaller that cannot find median neighbors greater than 4."
    if(!identical(conditionMessage(error),exact)||!is.null(radius.upper)) stop(error)
    failed_post_rng <- get(".Random.seed",envir=.GlobalEnv)
    assign(".Random.seed",pre_rng,envir=.GlobalEnv)
    idx <- sample(nrow(pos),min(100,nrow(pos)))
    dis <- dist(pos[idx,])
    initial <- as.numeric(sort(dis)[20L])
    stopifnot(is.finite(initial),initial>0,
              identical(get(".Random.seed",envir=.GlobalEnv),failed_post_rng))
    upper <- initial
    med <- as.numeric(median(Matrix::rowSums(getneighborhood_fast(pos,radius=upper))))
    stopifnot(med<lower.med)
    original_med <- med
    n_double <- 0L
    while(med<lower.med) {
      next_upper <- 2*upper
      stopifnot(is.finite(next_upper),next_upper>upper,n_double<60L)
      upper <- next_upper
      med <- as.numeric(median(Matrix::rowSums(getneighborhood_fast(pos,radius=upper))))
      n_double <- n_double+1L
    }
    assign(".Random.seed",pre_rng,envir=.GlobalEnv)
    message("Numerical graph-bracket amendment: native sampled upper was invalid; ",
            "expanded geometrically by doubling, preserving median-degree target4--6 and RNG draw count.")
    graph <- native(pos,lower.med=lower.med,upper.med=upper.med,radius.upper=upper)
    returned_med <- as.numeric(median(Matrix::rowSums(graph)))
    stopifnot(returned_med>=lower.med,returned_med<=upper.med,
              identical(get(".Random.seed",envir=.GlobalEnv),failed_post_rng),
              all(dim(graph)==c(nrow(pos),nrow(pos))),isSymmetric(graph),all(diag(graph)==0),
              all(is.finite(graph@x)),all(graph@x==1))
    state$fallback_applied <- TRUE
    state$mode <- "expanded_invalid_native_bracket"
    state$details <- list(original_native_error=conditionMessage(error),
                         original_radius_upper=initial,original_upper_median_degree=original_med,
                         expanded_radius_upper=upper,expanded_upper_median_degree=med,
                         number_of_doublings=n_double,returned_median_degree=returned_med,
                         sampled_indices_one_based=idx,
                         target_median_degree=c(lower.med,upper.med),native_bisection_max_iterations=30L,
                         post_call_RNG_identical_to_failed_native_call=TRUE,
                         n_nodes=nrow(graph),directed_edges=length(graph@x),symmetric=TRUE,
                         binary=TRUE,self_edges=FALSE,labels_or_scores_used=FALSE)
    state$graph <- graph
    graph
  }
}

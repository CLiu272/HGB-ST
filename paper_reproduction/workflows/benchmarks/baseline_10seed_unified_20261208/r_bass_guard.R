# Call-local validity guard around the installed, unchanged native BASS.run.
# No package binding, native sampler, model parameter, or valid RNG path changes.
.bass_fit_index <- function(fun) {
  expressions <- as.list(body(fun))
  selected <- which(vapply(expressions, function(x) {
    is.call(x) && identical(x[[1L]], as.name("<-")) &&
      identical(x[[2L]], as.name("output")) && is.call(x[[3L]]) &&
      identical(x[[3L]][[1L]], as.name("BASSFit"))
  }, logical(1)))
  stopifnot(length(selected) == 1L)
  selected
}

.bass_init_only <- function(fun) {
  index <- .bass_fit_index(fun)
  original <- as.list(body(fun))
  body(fun) <- as.call(c(original[seq_len(index-1L)], list(quote(return(list(
    init_c=init_c, init_z=init_z, init_mu=init_mu,
    rng_state=get(".Random.seed", envir=.GlobalEnv), method=BASS@init_method))))))
  fun
}

.make_guarded_bass_run <- function(state, native=BASS::BASS.run) {
  index <- .bass_fit_index(native)
  original <- as.list(body(native))
  guard <- quote({
    .guard_n <- ncol(BASS@X_run)
    .guard_c_ok <- length(init_c) == .guard_n && all(is.finite(init_c)) &&
      all(init_c >= 0 & init_c < BASS@C)
    .guard_z_ok <- length(init_z) == .guard_n && all(is.finite(init_z)) &&
      all(init_z >= 0 & init_z < BASS@R)
    .guard_mu_ok <- is.matrix(init_mu) &&
      identical(as.integer(dim(init_mu)), as.integer(c(nrow(BASS@X_run), BASS@C))) &&
      all(is.finite(init_mu))
    .guard_state$actual_initializer <- list(method=BASS@init_method,
      n_expected=.guard_n, n_init_c=length(init_c), n_init_z=length(init_z),
      init_mu_dimensions=dim(init_mu), c_valid=.guard_c_ok,
      z_valid=.guard_z_ok, mu_valid=.guard_mu_ok)
    .guard_state$actual_method <- BASS@init_method
    if (!all(.guard_c_ok, .guard_z_ok, .guard_mu_ok)) {
      if (BASS@init_method != "mclust") stop("Native kmeans initializer is numerically invalid")
      .guard_state$fallback_applied <- TRUE
      assign(".Random.seed", .guard_pre_rng, envir=.GlobalEnv)
      .guard_state$pre_call_rng_restored <- identical(
        get(".Random.seed", envir=.GlobalEnv), .guard_pre_rng)
      .guard_state$actual_method <- "kmeans"
      message("Numerical initialization fallback: actual native mclust initializer unavailable; ",
              "restored pre-BASS.run RNG; invoking unchanged native kmeans sampler.")
      BASS@init_method <- "kmeans"
      return(.guard_native_run(BASS))
    }
  })
  cloned <- native
  # Original expressions remain in their original order. The additional
  # capture/validation expressions perform no stochastic operations.
  body(cloned) <- as.call(c(original[1L],
    list(quote(.guard_pre_rng <- get(".Random.seed", envir=.GlobalEnv))),
    original[2L:(index-1L)], list(guard), original[index:length(original)]))
  env <- new.env(parent=environment(native))
  env$.guard_state <- state
  env$.guard_native_run <- native
  environment(cloned) <- env
  state$fallback_applied <- FALSE
  state$native_function_unchanged <- identical(BASS::BASS.run, native)
  cloned
}

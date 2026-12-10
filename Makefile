BLAS_CFLAGS := $(shell pkg-config --cflags openblas 2>/dev/null)
BLAS_LIBS   := $(shell pkg-config --libs openblas 2>/dev/null || echo -lopenblas)

# -fopenmp is in the default flags because linalg/tensor.h's element-wise
# kernels, reductions and batched product all have a parallel form that is
# simply not reached without it - the header tests the predefined _OPENMP
# macro and takes the serial walk when the compiler was not told to thread.
# Every path guarded by it computes the same answers either way (make test
# builds and runs tests/correctness/test_tensor both with and without), so
# this is a speed flag rather than a behavioural one. OpenMP is inside the
# "whatever ships with GCC" half of the dependency policy,
# and a build that removes this flag still compiles and still
# passes, just on one thread.
OPENMP_CFLAGS ?= -fopenmp

# -ftrivial-auto-var-init=pattern fills every otherwise-uninitialized local
# with a fixed byte pattern. One correctness binary is built with it, so that
# a struct field left unset fails the same way on every run instead of
# whenever the stack happens to hold the wrong bytes - which is how
# ad_tensor_val's unset trailing strides passed a test written to catch them.
# Probed rather than assumed: the flag is GCC 12 and later, and an older
# compiler still has to build this project.
AUTO_INIT_CFLAGS := $(shell $(CC) -ftrivial-auto-var-init=pattern -E -x c /dev/null >/dev/null 2>&1 \
                       && echo -ftrivial-auto-var-init=pattern)
CFLAGS  = -Wall -Wextra -O3 -march=native -ffast-math $(OPENMP_CFLAGS) $(BLAS_CFLAGS) $(if $(MAT_DOUBLE),-DMAT_DOUBLE)
LDLIBS  = -lm $(BLAS_LIBS)

# LAPACKE is not a dependency of this library and must never reach LDLIBS.
# It is linked only by the targets that compare a replacement against the
# LAPACKE routine it replaced, which need both arms in one binary to time
# and cross-check them on identical data. Those targets are kept out of
# `test` and `bench.sh` so the suite builds against OpenBLAS alone; run
# them by hand on a machine with liblapacke-dev installed.
LAPACKE_LIBS = -llapacke

# Every statistical test binary below is built at float64 whatever MAT_DOUBLE
# says, through STAT_CFLAGS rather than CFLAGS. It is not a preference. The
# regressions underneath a unit root or co-integration statistic are
# ill-conditioned by construction - a levels regressor against its own
# difference - and in float32 the published critical values they are checked
# against are not reproduced to the digits the papers print; every one of those
# suites fails there.
STAT_CFLAGS = -Wall -Wextra -O3 -march=native -ffast-math $(OPENMP_CFLAGS) $(BLAS_CFLAGS) -DMAT_DOUBLE

# sd/qvarma.h is the exception to the paragraph above, and picks its precision
# one script at a time. A fit runs at either precision and the model reports
# what it could and could not compute there, so a script that only estimates,
# forecasts or times the model is built with MODEL_CFLAGS and pays float32
# prices; a script whose result depends on the curvature of the likelihood is
# built with STAT_CFLAGS. Which is which is stated at each target below.
#
# What float32 costs, measured on this machine at K=3 and T=600:
# nothing in speed until the
# cross-section grows, 1.87x at K=40, and fits that stop earlier and further
# from the optimum.
MODEL_CFLAGS = -Wall -Wextra -O3 -march=native -ffast-math $(OPENMP_CFLAGS) $(BLAS_CFLAGS)

BASIS_DEPS := basis/poly.h basis/spline.h stats.h dist/chi_squared.h special.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h

UNIT_ROOT_DEPS := inference/unit_root.h dist/gauss.h dist/broadcast.h stats.h dist/chi_squared.h random/random.h linalg/solver.h linalg/decomp.h linalg/mat.h tests/check.h
COINTEGRATION_DEPS := inference/cointegration.h $(UNIT_ROOT_DEPS)
SDLOC_DEPS := sd/score_driven_location.h inference/sign_restrictions.h stats.h dist/mv/student_traced.h linalg/factor.h solver/lbfgs.h ad.h json.h special.h random/random.h dist/mv/student.h dist/mv/gauss.h dist/student.h dist/gauss.h dist/broadcast.h linalg/solver.h linalg/decomp.h linalg/mat.h
VAR_DEPS := varima/var.h regression.h stats.h dist/chi_squared.h special.h json.h random/random.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/tensor.h linalg/mat.h
LP_MODEL_DEPS := lp/lp.h $(VAR_DEPS)
LP_NL_MODEL_DEPS := lp/lp_nl.h filter/hp.h filter/kalman.h solver/brent.h solver/lbfgs.h frame/frame.h $(LP_MODEL_DEPS)
KALMAN_DEPS := filter/kalman.h solver/lbfgs.h random/random.h linalg/tensor.h linalg/decomp.h linalg/factor.h linalg/mat.h
DYNAMIC_FACTOR_DEPS := ss/dynamic_factor.h json.h $(KALMAN_DEPS)
QVARMA_DEPS := sd/qvarma.h dist/mv/student_traced.h linalg/factor.h solver/lbfgs.h ad.h json.h special.h random/random.h stats.h dist/chi_squared.h dist/mv/student.h dist/mv/gauss.h dist/student.h dist/gauss.h dist/broadcast.h linalg/solver.h linalg/decomp.h linalg/mat.h

# Installation tiers.
# core:  linalg/*.h (mat.h, decomp.h, solver.h), random/*.h (random.h, lhs.h),
#        ad.h, dist/*.h, solver/*.h, filter/*.h (trend-cycle and state space filters),
#        and the hypothesis tests in inference/ (unit_root.h, cointegration.h,
#        qlr_test.h, mcs.h, fast_mcs.h, seri_mcs.h) - math and general-purpose statistics, no model
#        implementations.
#        Note solver.h (linalg/, "solving Ax=b") and solver/ (this dir, the
#        Optimizer interface + Adam) are deliberately unrelated despite the
#        shared name.
# model: core, plus nn/*.h, sd/*.h, varima/*.h, lp/*.h and ss/*.h - model architectures with fitting APIs.
# development: everything else (tests/, examples/, scripts/) - never
#        installed, only relevant when working on ET_AL. itself.
VERSION := 0.1.0
PREFIX  ?= /usr/local
INCDIR  := $(PREFIX)/include/et_al.
PKGCONFIGDIR := $(PREFIX)/lib/pkgconfig

CORE_HEADERS := ad.h json.h special.h stats.h dist/chi_squared.h regression.h
CORE_SUBDIRS := linalg random dist dist/mv solver frame cluster inference basis filter
MODEL_SUBDIRS := nn sd varima lp ss

# --- examples ---

# Every example, in one target. An example is documentation that has to keep
# compiling, and until this existed nothing built any of them: each had its own
# rule and no target named them together, so a rename or a signature change in
# a header broke an example silently. check.sh builds this alongside the test
# binaries.
#
# Derived from the sources rather than listed, so a new example is covered the
# moment it exists. An example .c with no rule below fails this target rather
# than being skipped, which is the intended outcome: the rule is what says
# which precision and which headers it needs.
EXAMPLES := $(patsubst %.c,%,$(wildcard examples/*.c))

examples: $(EXAMPLES)

# float64 (STAT_CFLAGS): its first section regresses on 1, x, x^2, x^3 with x
# in the thousands, so the design's condition number is 8e13 and at float32 the
# SVD behind mat_cond does not converge on it. The example says so itself.
examples/basis_example: examples/basis_example.c $(BASIS_DEPS) frame/csv.h frame/frame.h
	$(CC) $(STAT_CFLAGS) -I. examples/basis_example.c $(LDLIBS) -o examples/basis_example

examples/mat_example: examples/mat_example.c linalg/mat.h
	$(CC) $(CFLAGS) -I. examples/mat_example.c $(LDLIBS) -o examples/mat_example

examples/tensor_example: examples/tensor_example.c linalg/tensor.h linalg/mat.h frame/npy.h frame/frame.h
	$(CC) $(CFLAGS) -I. examples/tensor_example.c $(LDLIBS) -o examples/tensor_example

examples/mlp_example: examples/mlp_example.c nn/mlp.h json.h solver/adam.h solver/optimizer.h ad.h special.h linalg/solver.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) -I. examples/mlp_example.c $(LDLIBS) -o examples/mlp_example

examples/encoder: examples/encoder.c frame/csv.h frame/frame.h stats.h dist/chi_squared.h nn/mlp.h json.h solver/adam.h solver/optimizer.h ad.h special.h linalg/solver.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) -I. examples/encoder.c $(LDLIBS) -o examples/encoder

examples/mcs_example: examples/mcs_example.c inference/mcs.h dist/gauss.h dist/broadcast.h stats.h dist/chi_squared.h random/random.h special.h frame/csv.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) -I. examples/mcs_example.c $(LDLIBS) -o examples/mcs_example

examples/singular_draws_example: examples/singular_draws_example.c linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h random/random.h
	$(CC) $(STAT_CFLAGS) -I. examples/singular_draws_example.c $(LDLIBS) -o examples/singular_draws_example

examples/lhs_example: examples/lhs_example.c random/lhs.h random/random.h stats.h dist/chi_squared.h frame/csv.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) -I. examples/lhs_example.c $(LDLIBS) -o examples/lhs_example

examples/cluster_example: examples/cluster_example.c cluster/cluster.h random/random.h linalg/mat.h
	$(CC) $(CFLAGS) -I. examples/cluster_example.c $(LDLIBS) -o examples/cluster_example

examples/rdata_example: examples/rdata_example.c frame/rdata.h frame/gzip.h frame/csv.h frame/frame.h stats.h dist/chi_squared.h linalg/mat.h
	$(CC) $(CFLAGS) -I. examples/rdata_example.c $(LDLIBS) -o examples/rdata_example

examples/cumsum_rolling_mean_example: examples/cumsum_rolling_mean_example.c frame/frame.h linalg/tensor.h linalg/mat.h random/random.h
	$(CC) $(CFLAGS) -I. examples/cumsum_rolling_mean_example.c $(LDLIBS) -o examples/cumsum_rolling_mean_example

examples/hp_filter_example: examples/hp_filter_example.c filter/hp.h filter/kalman.h solver/brent.h solver/lbfgs.h linalg/solver.h linalg/factor.h linalg/tensor.h linalg/mat.h frame/frame.h random/random.h
	$(CC) $(STAT_CFLAGS) -I. examples/hp_filter_example.c $(LDLIBS) -o examples/hp_filter_example

examples/band_solve_example: examples/band_solve_example.c linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) -I. examples/band_solve_example.c $(LDLIBS) -o examples/band_solve_example

examples/var_example: examples/var_example.c $(VAR_DEPS)
	$(CC) $(STAT_CFLAGS) -I. examples/var_example.c $(LDLIBS) -o examples/var_example

examples/ols_covariance_example: examples/ols_covariance_example.c regression.h stats.h dist/chi_squared.h special.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h random/random.h
	$(CC) $(STAT_CFLAGS) -I. examples/ols_covariance_example.c $(LDLIBS) -o examples/ols_covariance_example

examples/lp_example: examples/lp_example.c $(LP_MODEL_DEPS)
	$(CC) $(STAT_CFLAGS) -I. examples/lp_example.c $(LDLIBS) -o examples/lp_example

examples/lp_nl_example: examples/lp_nl_example.c $(LP_NL_MODEL_DEPS)
	$(CC) $(STAT_CFLAGS) -I. examples/lp_nl_example.c $(LDLIBS) -o examples/lp_nl_example

examples/lp_bias_example: examples/lp_bias_example.c lp/lp_bias.h lp/lp_nl_causal.h random/block_bootstrap.h regression.h $(LP_NL_MODEL_DEPS)
	$(CC) $(STAT_CFLAGS) -I. examples/lp_bias_example.c $(LDLIBS) -o examples/lp_bias_example

examples/csv_missing_values_example: examples/csv_missing_values_example.c frame/csv.h frame/frame.h linalg/mat.h
	$(CC) $(STAT_CFLAGS) -I. examples/csv_missing_values_example.c $(LDLIBS) -o examples/csv_missing_values_example

examples/join_example: examples/join_example.c frame/join.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) -I. examples/join_example.c $(LDLIBS) -o examples/join_example

# float64: the tour ends by printing each estimate against the parameter it was
# simulated from, and at float32 the fit stops before it gets there.
examples/qvarma_example: examples/qvarma_example.c $(QVARMA_DEPS)
	$(CC) $(STAT_CFLAGS) -I. examples/qvarma_example.c $(LDLIBS) -o examples/qvarma_example

# float64 for the same reason as the tour above, and because it reports a
# likelihood ratio, a difference of two maxima.
examples/qvarma_fixed_parameters_example: examples/qvarma_fixed_parameters_example.c $(QVARMA_DEPS)
	$(CC) $(STAT_CFLAGS) -I. examples/qvarma_fixed_parameters_example.c $(LDLIBS) -o examples/qvarma_fixed_parameters_example

# float64, as the model's tests are: the report compares two maxima.
examples/dynamic_factor_example: examples/dynamic_factor_example.c $(DYNAMIC_FACTOR_DEPS)
	$(CC) $(STAT_CFLAGS) -I. examples/dynamic_factor_example.c $(LDLIBS) -o examples/dynamic_factor_example

examples/unit_root_example: examples/unit_root_example.c $(COINTEGRATION_DEPS) frame/csv.h frame/frame.h
	$(CC) $(STAT_CFLAGS) -I. examples/unit_root_example.c $(LDLIBS) -o examples/unit_root_example

# --- benchmarks (tests/performance/) ---

# Standalone design-space benchmark (no Python/ctypes, no pandas/NumPy
# comparison) - compares our own row-major/column-major/cached-columnar
# DataFrame storage candidates against each other.
# Deliberately not part of the
# `test`/`bench.sh` targets (those gate correctness and the pandas/NumPy
# comparison suites respectively) - run directly:
#   make tests/performance/bench_storage_layout && ./tests/performance/bench_storage_layout
tests/performance/bench_storage_layout: tests/performance/bench_storage_layout.c linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/bench_storage_layout.c $(LDLIBS) -o tests/performance/bench_storage_layout

# Standalone design-space benchmarks for candidate changes to ad.h, all now
# adopted: a bump allocator for node structs and gradients (bench_tape_pool),
# a fused quadratic form (bench_chol_quadform), and reusing a tape's blocks
# across an optimizer loop instead of tape_new/tape_free per iteration
# (bench_tape_reset). Each compares the candidate against what it replaced
# on the primitive itself, not on any model built over it. Deliberately not
# part of the `test`/`bench.sh` targets - run directly:
#   make tests/performance/bench_tape_pool && ./tests/performance/bench_tape_pool
tests/performance/bench_tape_pool: tests/performance/bench_tape_pool.c ad.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/bench_tape_pool.c $(LDLIBS) -o tests/performance/bench_tape_pool

tests/performance/bench_chol_quadform: tests/performance/bench_chol_quadform.c ad.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/bench_chol_quadform.c $(LDLIBS) -o tests/performance/bench_chol_quadform

tests/performance/bench_tape_reset: tests/performance/bench_tape_reset.c ad.h linalg/solver.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/bench_tape_reset.c $(LDLIBS) -o tests/performance/bench_tape_reset

# Where MAT_GEMM_SMALL (linalg/mat.h) and TRSM_SMALL_N (linalg/factor.h) come
# from: the dimension below which a BLAS call costs more than the loop it
# dispatches to, from one caller and from one caller per hardware thread.
# -fopenmp because the concurrent column is half the answer - OpenBLAS's
# per-process buffer table is what makes concurrent small calls expensive, and
# without the flag the pragmas are discarded and every cell measures one
# caller. Built both ways, since the
# thresholds are per precision. Run directly:
#   make bench-small_blas_threshold
tests/performance/small_blas_threshold: tests/performance/small_blas_threshold.c linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(MODEL_CFLAGS) -fopenmp tests/performance/small_blas_threshold.c $(LDLIBS) -o tests/performance/small_blas_threshold

tests/performance/small_blas_threshold_float64: tests/performance/small_blas_threshold.c linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(STAT_CFLAGS) -fopenmp tests/performance/small_blas_threshold.c $(LDLIBS) -o tests/performance/small_blas_threshold_float64

bench-small_blas_threshold: tests/performance/small_blas_threshold tests/performance/small_blas_threshold_float64
	./tests/performance/small_blas_threshold
	./tests/performance/small_blas_threshold_float64

# A candidate version of lp/lp_bias.h's bootstrap, and the regression.h and
# random/block_bootstrap.h code under it, against a baseline source tree:
# every estimate compared byte for byte (the binary fails if any differs),
# then both timed in alternated parallel regions, every thread bootstrapping
# its own series. Float64, as the lp/ suites. Results go to
# out/lp_bias_candidates_report.txt. Not part of `test` or bench.sh.
#   make bench-lp_bias_candidates LP_BIAS_BASELINE=<tree>
LP_BIAS_CANDIDATE ?= .
bench-lp_bias_candidates: tests/performance/lp_bias_candidates.c tests/performance/lp_bias_arm.c tests/performance/lp_bias_arm.h
	@test -n "$(LP_BIAS_BASELINE)" || { echo "set LP_BIAS_BASELINE to the source tree to compare against"; exit 1; }
	$(CC) $(STAT_CFLAGS) -I$(LP_BIAS_BASELINE) -DLP_BIAS_ARM_ENTRY=lp_bias_arm_baseline -c tests/performance/lp_bias_arm.c -o tests/performance/lp_bias_arm_baseline.o
	$(CC) $(STAT_CFLAGS) -I$(LP_BIAS_CANDIDATE) -DLP_BIAS_ARM_ENTRY=lp_bias_arm_candidate -c tests/performance/lp_bias_arm.c -o tests/performance/lp_bias_arm_candidate.o
	$(CC) $(STAT_CFLAGS) tests/performance/lp_bias_candidates.c tests/performance/lp_bias_arm_baseline.o tests/performance/lp_bias_arm_candidate.o $(LDLIBS) -o tests/performance/lp_bias_candidates
	rm -f tests/performance/lp_bias_arm_baseline.o tests/performance/lp_bias_arm_candidate.o
	./tests/performance/lp_bias_candidates

# Which Cholesky factor and solve regression.h's ols_bootstrap_draw uses: its
# scalar loops against linalg/factor.h's _potrf/_potrs, every thread running
# its own bootstrap.
tests/performance/ols_bootstrap_cholesky_candidates: tests/performance/ols_bootstrap_cholesky_candidates.c regression.h random/block_bootstrap.h linalg/factor.h
	$(CC) $(STAT_CFLAGS) tests/performance/ols_bootstrap_cholesky_candidates.c $(LDLIBS) -o tests/performance/ols_bootstrap_cholesky_candidates

bench-ols_bootstrap_cholesky_candidates: tests/performance/ols_bootstrap_cholesky_candidates
	./tests/performance/ols_bootstrap_cholesky_candidates

# Prototype of the hybrid per-column caching design for frame/sql.h
# Runs
# both a correctness check (production df_sql vs. the prototype
# df_sql_v2, on identical queries) and a benchmark, before any of this
# is ported into frame/sql.h for real. Not part of `test`/`bench.sh`.
tests/performance/bench_sql_hybrid: tests/performance/bench_sql_hybrid.c frame/sql.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/bench_sql_hybrid.c $(LDLIBS) -o tests/performance/bench_sql_hybrid

# Second prototype, contrasting with bench_sql_hybrid above - a
# genuinely columnar (Polars-style) evaluator with no caching
# heuristics, in COLD (convert every call) and WARM (source pre-
# converted once) variants. See the file header. Not part of
# `test`/`bench.sh`.
tests/performance/bench_sql_columnar: tests/performance/bench_sql_columnar.c frame/sql.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/bench_sql_columnar.c $(LDLIBS) -o tests/performance/bench_sql_columnar

# Third prototype - a precise (not approximate) port of two specific
# techniques from Polars' real source (bit-packed comparison masks via
# AVX2, run-based row extraction via a SlicesIterator port), targeting
# sql_select_rows's scattered row-gather specifically, identified as the
# real bottleneck by the two prototypes above.
# Not part of `test`/`bench.sh`.
tests/performance/bench_sql_faithful: tests/performance/bench_sql_faithful.c frame/sql.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/bench_sql_faithful.c $(LDLIBS) -o tests/performance/bench_sql_faithful

# v5 - fuses v4's separate run-detection and bulk-copy passes into one,
# diagnosed via direct phase timing of v4 (not guessed) to be the
# dominant remaining cost.
# Not part of `test`/`bench.sh`.
tests/performance/bench_sql_v5: tests/performance/bench_sql_v5.c frame/sql.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/bench_sql_v5.c $(LDLIBS) -o tests/performance/bench_sql_v5

# v6 - parallelizes v5's comparison kernel and fused row-extraction via
# OpenMP (a count-then-scatter pattern for extraction), guarded by a
# size threshold so small queries stay single-threaded. -fopenmp is
# already part of $(CFLAGS) via openblas's own pkg-config metadata, not
# newly added here.
# Not part of `test`/`bench.sh`.
tests/performance/bench_sql_v6: tests/performance/bench_sql_v6.c frame/sql.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/bench_sql_v6.c $(LDLIBS) -o tests/performance/bench_sql_v6

# Hash-based GROUP BY prototype -
# correctness vs production plus an isolated timing comparison. Not part
# of `test`/`bench.sh`.
tests/performance/bench_sql_groupby: tests/performance/bench_sql_groupby.c frame/sql.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/bench_sql_groupby.c $(LDLIBS) -o tests/performance/bench_sql_groupby

# Many LP fits at once, one per thread, as a Monte Carlo study runs them.
tests/performance/lp_throughput: tests/performance/lp_throughput.c $(LP_NL_MODEL_DEPS)
	$(CC) $(STAT_CFLAGS) tests/performance/lp_throughput.c $(LDLIBS) -o tests/performance/lp_throughput
bench-lp_throughput: tests/performance/lp_throughput
	./tests/performance/lp_throughput

# The score-driven location model's analytic gradient against its traced one,
# per evaluation and per fit; see the file's header. Not part of `test`/`bench.sh`.
tests/performance/score_driven_location_gradient_cost: tests/performance/score_driven_location_gradient_cost.c $(SDLOC_DEPS)
	$(CC) $(STAT_CFLAGS) tests/performance/score_driven_location_gradient_cost.c $(LDLIBS) -o tests/performance/score_driven_location_gradient_cost
bench-score_driven_location_gradient_cost: tests/performance/score_driven_location_gradient_cost
	./tests/performance/score_driven_location_gradient_cost

libcsvnabench.so: tests/performance/bench_csv_missing_values.c frame/csv.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/performance/bench_csv_missing_values.c $(LDLIBS) -o libcsvnabench.so

libolscovbench.so: tests/performance/bench_ols_covariance.c regression.h stats.h dist/chi_squared.h linalg/solver.h linalg/factor.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/performance/bench_ols_covariance.c $(LDLIBS) -o libolscovbench.so

liblpbench.so: tests/performance/bench_lp.c $(LP_MODEL_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/performance/bench_lp.c $(LDLIBS) -o liblpbench.so

liblpnlbench.so: tests/performance/bench_lp_nl.c $(LP_NL_MODEL_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/performance/bench_lp_nl.c $(LDLIBS) -o liblpnlbench.so

libbandcholbench.so: tests/performance/bench_band_chol.c linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/performance/bench_band_chol.c $(LDLIBS) -o libbandcholbench.so

libkalmanbench.so: tests/performance/bench_kalman.c $(DYNAMIC_FACTOR_DEPS)
	$(CC) $(STAT_CFLAGS) -shared -fPIC tests/performance/bench_kalman.c $(LDLIBS) -o libkalmanbench.so

libbrentbench.so: tests/performance/bench_brent.c solver/brent.h linalg/mat.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/performance/bench_brent.c $(LDLIBS) -o libbrentbench.so

libhpbench.so: tests/performance/bench_hp_filter.c filter/hp.h filter/kalman.h solver/brent.h solver/lbfgs.h linalg/solver.h linalg/factor.h linalg/tensor.h linalg/mat.h frame/frame.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/performance/bench_hp_filter.c $(LDLIBS) -o libhpbench.so

librollingbench.so: tests/performance/bench_rolling_mean.c linalg/mat.h linalg/tensor.h frame/frame.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/performance/bench_rolling_mean.c $(LDLIBS) -o librollingbench.so

libcumsumbench.so: tests/performance/bench_cumsum.c linalg/mat.h linalg/tensor.h frame/frame.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/performance/bench_cumsum.c $(LDLIBS) -o libcumsumbench.so

libmat.so: tests/performance/bench_mat.c linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_mat.c $(LDLIBS) -o libmat.so

libtensor.so: tests/performance/bench_tensor.c linalg/tensor.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_tensor.c $(LDLIBS) -o libtensor.so

libdecomp.so: tests/performance/bench_decomp.c linalg/solver.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_decomp.c $(LDLIBS) -o libdecomp.so

libdist.so: tests/performance/bench_dist.c dist/student.h dist/gauss.h dist/mv/student.h dist/mv/gauss.h dist/broadcast.h special.h random/random.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_dist.c $(LDLIBS) -o libdist.so

libad.so: tests/performance/bench_ad.c ad.h special.h linalg/solver.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_ad.c $(LDLIBS) -o libad.so

libframe.so: tests/performance/bench_frame.c frame/sql.h frame/csv.h frame/txt.h frame/npy.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_frame.c $(LDLIBS) -o libframe.so

# Separate from libframe.so because .npz is the one frame/ format whose
# cost is dominated by DEFLATE rather than by parsing, so its benchmark
# is as much about frame/gzip.h's two directions as about the container.
libnpz.so: tests/performance/bench_npz.c frame/npz.h frame/npy.h frame/frame.h frame/gzip.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_npz.c $(LDLIBS) -o libnpz.so

# ctypes-loadable .so exposing production df_sql plus all three session
# prototypes (v2/v3/v4) side by side, for bench_sql_compare.py to time
# against real pandas AND real Polars on identical data/queries.
libsqlcompare.so: tests/performance/bench_sql_compare.c frame/sql.h frame/csv.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_sql_compare.c $(LDLIBS) -o libsqlcompare.so

# ctypes-loadable .so exposing production df_sql plus the hash-based
# GROUP BY prototype (df_sql_v1, see tests/performance/bench_sql_groupby.c),
# for bench_sql_groupby_compare.py to time against real pandas AND real
# Polars on identical data/queries.
libsqlgroupbycompare.so: tests/performance/bench_sql_groupby_compare.c frame/sql.h frame/csv.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_sql_groupby_compare.c $(LDLIBS) -o libsqlgroupbycompare.so

# ctypes-loadable .so exposing production df_join (frame/join.h), for
# bench_join_compare.py to time against real Polars .join() on identical
# CSV data.
libjoincompare.so: tests/performance/bench_join_compare.c frame/join.h frame/csv.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_join_compare.c $(LDLIBS) -o libjoincompare.so

librandom.so: tests/performance/bench_random.c random/random.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_random.c $(LDLIBS) -o librandom.so

libstats.so: tests/performance/bench_stats.c stats.h dist/chi_squared.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_stats.c $(LDLIBS) -o libstats.so

libadam.so: tests/performance/bench_adam.c solver/adam.h solver/optimizer.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_adam.c $(LDLIBS) -o libadam.so

libspecial.so: tests/performance/bench_special.c special.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_special.c $(LDLIBS) -o libspecial.so

libjson.so: tests/performance/bench_json.c json.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_json.c $(LDLIBS) -o libjson.so

# --- correctness tests (tests/correctness/) ---
tests/correctness/test_mat: tests/correctness/test_mat.c linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_mat.c $(LDLIBS) -o tests/correctness/test_mat

tests/correctness/test_tensor: tests/correctness/test_tensor.c linalg/tensor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_tensor.c $(LDLIBS) -o tests/correctness/test_tensor

# The same suite with the threads taken away, which is a different set of
# kernels. -Wno-unknown-pragmas because taking -fopenmp away is the point of
# this target, and every omp pragma in the header is then a warning that says
# only that the flag is absent - which is what was asked for.
# Kernels: linalg/tensor.h tests the predefined _OPENMP macro and walks an
# odometer where the threaded build rebuilds each row's offsets by division,
# and the reductions and the batched product each have a serial form of their
# own. Both have to reach the same answers, so both are built and both run.
tests/correctness/test_tensor_serial: tests/correctness/test_tensor.c linalg/tensor.h linalg/mat.h
	$(CC) $(filter-out -fopenmp,$(CFLAGS)) -Wno-unknown-pragmas tests/correctness/test_tensor.c $(LDLIBS) -o tests/correctness/test_tensor_serial

# Where the parallel region starts paying for itself, which is what
# TENSOR_OMP_MIN in linalg/tensor.h records.
tests/performance/tensor_omp_threshold: tests/performance/tensor_omp_threshold.c linalg/tensor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/tensor_omp_threshold.c $(LDLIBS) -o tests/performance/tensor_omp_threshold

tests/performance/cumsum_threshold: tests/performance/cumsum_threshold.c linalg/mat.h random/random.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -DMAT_CUMSUM_OMP_MIN_ROWS=1 -DMAT_CUMSUM_OMP_MIN_COLUMNS=1 -DMAT_CUMSUM_OMP_MAX=2147483647 tests/performance/cumsum_threshold.c $(LDLIBS) -o tests/performance/cumsum_threshold

tests/performance/rolling_mean_threshold: tests/performance/rolling_mean_threshold.c linalg/mat.h random/random.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -DMAT_ROLLING_OMP_MIN=1 -DMAT_ROLLING_OMP_MAX=2147483647 tests/performance/rolling_mean_threshold.c $(LDLIBS) -o tests/performance/rolling_mean_threshold

bench-rolling_mean_threshold: tests/performance/rolling_mean_threshold
	./tests/performance/rolling_mean_threshold

bench-cumsum_threshold: tests/performance/cumsum_threshold
	./tests/performance/cumsum_threshold

# stats_dargsort's insertion and radix paths against each other and against
# qsort, the measurement STATS_DARGSORT_INSERTION_MAX is set from.
tests/performance/dargsort_threshold: tests/performance/dargsort_threshold.c stats.h dist/chi_squared.h random/random.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/dargsort_threshold.c $(LDLIBS) -o tests/performance/dargsort_threshold

bench-dargsort_threshold: tests/performance/dargsort_threshold
	./tests/performance/dargsort_threshold

# stats_median on samples where most values are equal, against a sample of
# distinct values of the same length, at every hardware thread. Some cells take
# minutes per call; results go to out/median_repeated_values_report.txt.
# Where the blocked banded Cholesky starts to pay, and at which block width:
# PBTRF_BLOCKED_MIN_KD and _pbtrf_nb_for in linalg/factor.h. Writes
# out/band_chol_block_threshold_report.txt.
tests/performance/band_chol_block_threshold: tests/performance/band_chol_block_threshold.c linalg/factor.h linalg/mat.h random/random.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE tests/performance/band_chol_block_threshold.c $(LDLIBS) -o tests/performance/band_chol_block_threshold

bench-band_chol_block_threshold: tests/performance/band_chol_block_threshold
	./tests/performance/band_chol_block_threshold

# Whether one solve over a banded Cholesky factor is faster written out or as
# two ?tbsv calls, which is why linalg/factor.h's _pbtrs is written out.
# Writes out/band_chol_solve_threshold_report.txt.
tests/performance/band_chol_solve_threshold: tests/performance/band_chol_solve_threshold.c linalg/factor.h linalg/mat.h random/random.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE tests/performance/band_chol_solve_threshold.c $(LDLIBS) -o tests/performance/band_chol_solve_threshold

bench-band_chol_solve_threshold: tests/performance/band_chol_solve_threshold
	./tests/performance/band_chol_solve_threshold

tests/performance/median_repeated_values: tests/performance/median_repeated_values.c stats.h dist/chi_squared.h random/random.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/median_repeated_values.c $(LDLIBS) -o tests/performance/median_repeated_values

bench-median_repeated_values: tests/performance/median_repeated_values
	./tests/performance/median_repeated_values

# The selection behind stats_median against the one it replaced and two
# alternatives, on repeated, random and sorted input. Every arm is checked
# against a full sort before anything is timed; some cells of the replaced
# selection take minutes per call. An optional N=<n> caps the sample length
# for a quick run. Results go to out/median_candidates_report.txt.
tests/performance/median_candidates: tests/performance/median_candidates.c stats.h dist/chi_squared.h random/random.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/median_candidates.c $(LDLIBS) -o tests/performance/median_candidates

bench-median_candidates: tests/performance/median_candidates
	./tests/performance/median_candidates $(N)

# Not part of bench.sh: stats_quickselect against the branch-free selection and
# two dispatches between them on ordered, nearly ordered and random input; see
# the file's header. N caps the sample length. Writes
# out/selection_dispatch_candidates_report.txt.
tests/performance/selection_dispatch_candidates: tests/performance/selection_dispatch_candidates.c stats.h random/random.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/selection_dispatch_candidates.c $(LDLIBS) -o tests/performance/selection_dispatch_candidates

bench-selection_dispatch_candidates: tests/performance/selection_dispatch_candidates
	./tests/performance/selection_dispatch_candidates $(N)

bench-tensor_omp_threshold: tests/performance/tensor_omp_threshold
	./tests/performance/tensor_omp_threshold

# Whether tiling a reduction over an outer axis pays. It does not, by enough;
# the file is the record of the measurement rather than a benchmark of
# shipped code - see its own header comment.
tests/performance/tensor_reduce_tile: tests/performance/tensor_reduce_tile.c linalg/tensor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/tensor_reduce_tile.c $(LDLIBS) -o tests/performance/tensor_reduce_tile

bench-tensor_reduce_tile: tests/performance/tensor_reduce_tile
	./tests/performance/tensor_reduce_tile

# Where threading tensor_matmul's batch loop stops paying, which is where
# OpenBLAS starts threading one product on its own.
tests/performance/tensor_batch_threads: tests/performance/tensor_batch_threads.c linalg/tensor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/tensor_batch_threads.c $(LDLIBS) -o tests/performance/tensor_batch_threads

bench-tensor_batch_threads: tests/performance/tensor_batch_threads
	./tests/performance/tensor_batch_threads

tests/correctness/test_decomp: tests/correctness/test_decomp.c linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_decomp.c $(LDLIBS) -o tests/correctness/test_decomp

tests/correctness/test_solver: tests/correctness/test_solver.c linalg/solver.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_solver.c $(LDLIBS) -o tests/correctness/test_solver

tests/correctness/lstsq_rank_deficiency: tests/correctness/lstsq_rank_deficiency.c tests/check.h random/random.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/lstsq_rank_deficiency.c $(LDLIBS) -o tests/correctness/lstsq_rank_deficiency

tests/correctness/mv_density_dispatch: tests/correctness/mv_density_dispatch.c tests/check.h random/random.h dist/mv/gauss.h dist/mv/student.h dist/mv/matgauss.h linalg/decomp.h linalg/factor.h linalg/mat.h special.h
	$(CC) $(CFLAGS) tests/correctness/mv_density_dispatch.c $(LDLIBS) -o tests/correctness/mv_density_dispatch

tests/correctness/singularity_rule_comparison: tests/correctness/singularity_rule_comparison.c tests/check.h random/random.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/singularity_rule_comparison.c $(LDLIBS) -o tests/correctness/singularity_rule_comparison

tests/correctness/hac_covariance_correctness: tests/correctness/hac_covariance_correctness.c tests/check.h stats.h dist/chi_squared.h special.h linalg/decomp.h linalg/factor.h linalg/mat.h random/random.h
	$(CC) $(CFLAGS) tests/correctness/hac_covariance_correctness.c $(LDLIBS) -o tests/correctness/hac_covariance_correctness

tests/correctness/ols_covariance_correctness: tests/correctness/ols_covariance_correctness.c tests/check.h regression.h stats.h dist/chi_squared.h special.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h random/random.h
	$(CC) $(CFLAGS) tests/correctness/ols_covariance_correctness.c $(LDLIBS) -o tests/correctness/ols_covariance_correctness

tests/correctness/ols_covariance_recovery: tests/correctness/ols_covariance_recovery.c tests/check.h regression.h stats.h dist/chi_squared.h special.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h random/random.h
	$(CC) $(STAT_CFLAGS) tests/correctness/ols_covariance_recovery.c $(LDLIBS) -o tests/correctness/ols_covariance_recovery

tests/correctness/ols_pseudo_inverse_fallback: tests/correctness/ols_pseudo_inverse_fallback.c tests/check.h random/random.h regression.h stats.h dist/chi_squared.h special.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/ols_pseudo_inverse_fallback.c $(LDLIBS) -o tests/correctness/ols_pseudo_inverse_fallback

tests/correctness/ols_resampled_rows_correctness: tests/correctness/ols_resampled_rows_correctness.c tests/check.h random/block_bootstrap.h random/random.h regression.h stats.h dist/chi_squared.h special.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/ols_resampled_rows_correctness.c $(LDLIBS) -o tests/correctness/ols_resampled_rows_correctness

tests/correctness/ols_replication_bias_correctness: tests/correctness/ols_replication_bias_correctness.c tests/check.h random/random.h regression.h stats.h dist/chi_squared.h special.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/ols_replication_bias_correctness.c $(LDLIBS) -o tests/correctness/ols_replication_bias_correctness

tests/correctness/rank_rule_consistency: tests/correctness/rank_rule_consistency.c tests/check.h random/random.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/rank_rule_consistency.c $(LDLIBS) -o tests/correctness/rank_rule_consistency

tests/correctness/chol_singularity: tests/correctness/chol_singularity.c tests/check.h random/random.h linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/chol_singularity.c $(LDLIBS) -o tests/correctness/chol_singularity

tests/correctness/test_special: tests/correctness/test_special.c special.h
	$(CC) $(CFLAGS) tests/correctness/test_special.c $(LDLIBS) -o tests/correctness/test_special

tests/correctness/test_stats: tests/correctness/test_stats.c stats.h dist/chi_squared.h random/random.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_stats.c $(LDLIBS) -o tests/correctness/test_stats

tests/correctness/test_mcs: tests/correctness/test_mcs.c inference/mcs.h dist/gauss.h dist/broadcast.h stats.h dist/chi_squared.h random/random.h special.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_mcs.c $(LDLIBS) -o tests/correctness/test_mcs

tests/correctness/test_mcs_variance: tests/correctness/test_mcs_variance.c inference/mcs.h dist/gauss.h dist/broadcast.h stats.h dist/chi_squared.h random/random.h special.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_mcs_variance.c $(LDLIBS) -o tests/correctness/test_mcs_variance

# The layer under mcs()'s entry points: the primitives the header calls
# public so a caller can run their own elimination loop, and the check
# that such a loop reproduces mcs() when its scratch is sized per round
# rather than once for the first one.
tests/correctness/mcs_primitives: tests/correctness/mcs_primitives.c inference/mcs.h dist/gauss.h dist/broadcast.h tests/check.h stats.h dist/chi_squared.h random/random.h special.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/mcs_primitives.c $(LDLIBS) -o tests/correctness/mcs_primitives

# Coverage and power over repeated samples, the property the procedure
# exists for and the one a comparison against a previous version's
# numbers cannot speak to. See the file header.
tests/correctness/mcs_size_and_power: tests/correctness/mcs_size_and_power.c inference/mcs.h dist/gauss.h dist/broadcast.h stats.h dist/chi_squared.h random/random.h special.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/mcs_size_and_power.c $(LDLIBS) -o tests/correctness/mcs_size_and_power

# A map of which settings give a set worth reading, one factor at a time
# from a common baseline, plus the two interactions that matter. A study
# rather than a check: it writes out/mcs_settings_study.txt and asserts
# nothing, the way qvarma_recovery_study.c does, and takes several
# minutes, so it is deliberately outside `make test`.
tests/correctness/mcs_settings_study: tests/correctness/mcs_settings_study.c inference/mcs.h dist/gauss.h dist/broadcast.h stats.h dist/chi_squared.h random/random.h special.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/mcs_settings_study.c $(LDLIBS) -o tests/correctness/mcs_settings_study

study-mcs_settings: tests/correctness/mcs_settings_study
	./tests/correctness/mcs_settings_study

# inference/fast_mcs.h, the one-pass fast MCS of Barde (2026): against a
# reference written from the paper and against mcs() where Proposition 1
# makes them equal, then coverage and power on mcs_size_and_power.c's
# design with mcs() run beside it.
FAST_MCS_DEPS := inference/fast_mcs.h inference/mcs.h dist/gauss.h dist/broadcast.h stats.h dist/chi_squared.h random/random.h special.h frame/frame.h linalg/mat.h

tests/correctness/fast_mcs_correctness: tests/correctness/fast_mcs_correctness.c $(FAST_MCS_DEPS) tests/check.h
	$(CC) $(CFLAGS) tests/correctness/fast_mcs_correctness.c $(LDLIBS) -o tests/correctness/fast_mcs_correctness

tests/correctness/fast_mcs_size_and_power: tests/correctness/fast_mcs_size_and_power.c $(FAST_MCS_DEPS)
	$(CC) $(CFLAGS) tests/correctness/fast_mcs_size_and_power.c $(LDLIBS) -o tests/correctness/fast_mcs_size_and_power

# inference/seri_mcs.h, the Model Confidence Set with the analytic
# equivalence test of Seri et al. (2021): every round against its set
# recomputed from scratch, the paper's matrix form, invariances, the abort
# on a constant column, and size, coverage and power by simulation, written
# to out/seri_mcs_correctness_size.txt.
SERI_MCS_DEPS := inference/seri_mcs.h inference/mcs.h dist/gauss.h dist/broadcast.h stats.h dist/chi_squared.h random/random.h special.h frame/frame.h linalg/mat.h frame/npz.h frame/npy.h frame/gzip.h

# examples/datasets/seri_2021_simulation_runs.npz from the authors' Data.csv
# (see scripts/seri_runs_to_npz.c), built at float32 since the archive is
# written at the build's precision. Not part of `test`.
scripts/seri_runs_to_npz: scripts/seri_runs_to_npz.c frame/csv.h frame/npz.h frame/npy.h frame/frame.h frame/gzip.h linalg/mat.h
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) scripts/seri_runs_to_npz.c $(LDLIBS) -o scripts/seri_runs_to_npz
seri-runs-npz: scripts/seri_runs_to_npz
	@test -n "$(SERI_RUNS_CSV)" || { echo "set SERI_RUNS_CSV to the authors' Data.csv"; exit 1; }
	./scripts/seri_runs_to_npz $(SERI_RUNS_CSV) examples/datasets/seri_2021_simulation_runs.npz

tests/correctness/seri_mcs_correctness: tests/correctness/seri_mcs_correctness.c $(SERI_MCS_DEPS) tests/check.h
	$(CC) $(CFLAGS) tests/correctness/seri_mcs_correctness.c $(LDLIBS) -o tests/correctness/seri_mcs_correctness

tests/correctness/test_random: tests/correctness/test_random.c random/random.h stats.h dist/chi_squared.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_random.c $(LDLIBS) -o tests/correctness/test_random

tests/correctness/test_lhs: tests/correctness/test_lhs.c random/lhs.h random/random.h special.h linalg/mat.h tests/check.h
	$(CC) $(CFLAGS) tests/correctness/test_lhs.c $(LDLIBS) -o tests/correctness/test_lhs

tests/correctness/block_bootstrap_correctness: tests/correctness/block_bootstrap_correctness.c random/block_bootstrap.h random/random.h stats.h dist/chi_squared.h linalg/mat.h tests/check.h
	$(CC) $(CFLAGS) tests/correctness/block_bootstrap_correctness.c $(LDLIBS) -o tests/correctness/block_bootstrap_correctness

# The four basis/ suites. Built at the default precision rather than at
# float64, unlike the statistical binaries below: each one passes at both, and
# `make MAT_DOUBLE=1 test` is what covers the other half. Where a check needs a
# different tolerance at float32 it derives one from sizeof(mreal) rather than
# the suite being built one way.
tests/correctness/poly_correctness: tests/correctness/poly_correctness.c $(BASIS_DEPS) tests/check.h
	$(CC) $(CFLAGS) tests/correctness/poly_correctness.c $(LDLIBS) -o tests/correctness/poly_correctness

tests/correctness/spline_design_correctness: tests/correctness/spline_design_correctness.c $(BASIS_DEPS) tests/check.h
	$(CC) $(CFLAGS) tests/correctness/spline_design_correctness.c $(LDLIBS) -o tests/correctness/spline_design_correctness

tests/correctness/spline_basis_correctness: tests/correctness/spline_basis_correctness.c $(BASIS_DEPS) tests/check.h
	$(CC) $(CFLAGS) tests/correctness/spline_basis_correctness.c $(LDLIBS) -o tests/correctness/spline_basis_correctness

tests/correctness/spline_objects_correctness: tests/correctness/spline_objects_correctness.c $(BASIS_DEPS) tests/check.h
	$(CC) $(CFLAGS) tests/correctness/spline_objects_correctness.c $(LDLIBS) -o tests/correctness/spline_objects_correctness

# random/lhs.h against a live R and its lhs package, the only way to check that
# the two produce the same distribution of designs. R is a development-tier
# dependency, so this stays out of `test`
# and `check.sh` and is run on its own. The .so exposes plain C symbols for
# R's .C() interface and needs no R header to build.
liblhsagreement.so: tests/correctness/lhs_r_agreement.c random/lhs.h random/random.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/correctness/lhs_r_agreement.c $(LDLIBS) -o liblhsagreement.so

test-lhs-r: liblhsagreement.so
	Rscript tests/correctness/lhs_r_agreement.R

# basis/poly.h and basis/spline.h against a live R and its splines package.
# Both sides compute the same deterministic functions, so this compares
# numbers element by element rather than distributions, which is what the lhs
# comparison next to it cannot do. R is a development-tier dependency,
# so this stays out of `test` and `check.sh`.
# Built at the precision MAT_DOUBLE selects rather than pinned to float64, so
# both halves of the claim can be checked: the R side reads sizeof(mreal) back
# out of the object and sets its tolerance from it.
libbasisagreement.so: tests/correctness/basis_r_agreement.c $(BASIS_DEPS)
	$(CC) $(CFLAGS) -shared -fPIC tests/correctness/basis_r_agreement.c $(LDLIBS) -o libbasisagreement.so

test-basis-r: libbasisagreement.so
	Rscript tests/correctness/basis_r_agreement.R

# basis/poly.h and basis/spline.h against R's stats and splines packages for
# speed, over the same entry points. Not part of bench.sh, which drives the
# Python comparison suites.
libbasisbench.so: tests/performance/bench_basis.c $(BASIS_DEPS)
	$(CC) $(STAT_CFLAGS) -shared -fPIC tests/performance/bench_basis.c $(LDLIBS) -o libbasisbench.so

bench-basis: libbasisbench.so
	Rscript tests/performance/bench_basis.R

# random/lhs.h against R's lhs package for speed, same two entry points the
# agreement test drives. Not part of bench.sh, which drives the Python
# comparison suites.
liblhs.so: tests/performance/bench_lhs.c random/lhs.h random/random.h linalg/mat.h
	$(CC) $(CFLAGS) -shared -fPIC tests/performance/bench_lhs.c $(LDLIBS) -o liblhs.so

bench-lhs: liblhs.so
	Rscript tests/performance/bench_lhs.R

tests/correctness/test_broadcast: tests/correctness/test_broadcast.c dist/broadcast.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_broadcast.c $(LDLIBS) -o tests/correctness/test_broadcast

tests/correctness/test_gauss: tests/correctness/test_gauss.c dist/gauss.h dist/broadcast.h random/random.h stats.h dist/chi_squared.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_gauss.c $(LDLIBS) -o tests/correctness/test_gauss

tests/correctness/test_student: tests/correctness/test_student.c dist/student.h dist/gauss.h dist/broadcast.h special.h random/random.h stats.h dist/chi_squared.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_student.c $(LDLIBS) -o tests/correctness/test_student

tests/correctness/test_mvgauss: tests/correctness/test_mvgauss.c dist/mv/gauss.h dist/gauss.h dist/broadcast.h random/random.h stats.h dist/chi_squared.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_mvgauss.c $(LDLIBS) -o tests/correctness/test_mvgauss

tests/correctness/chi_squared_tail_correctness: tests/correctness/chi_squared_tail_correctness.c dist/chi_squared.h dist/gauss.h dist/broadcast.h special.h random/random.h linalg/mat.h tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/chi_squared_tail_correctness.c $(LDLIBS) -o tests/correctness/chi_squared_tail_correctness

tests/correctness/test_mvstudent: tests/correctness/test_mvstudent.c dist/mv/student.h dist/mv/gauss.h dist/student.h dist/gauss.h dist/broadcast.h special.h random/random.h stats.h dist/chi_squared.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_mvstudent.c $(LDLIBS) -o tests/correctness/test_mvstudent

tests/correctness/mvstudent_traced_agreement: tests/correctness/mvstudent_traced_agreement.c dist/mv/student_traced.h dist/mv/student.h dist/mv/gauss.h ad.h special.h random/random.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/mvstudent_traced_agreement.c $(LDLIBS) -o tests/correctness/mvstudent_traced_agreement

tests/correctness/test_matgauss: tests/correctness/test_matgauss.c dist/mv/matgauss.h dist/mv/gauss.h dist/gauss.h dist/broadcast.h random/random.h stats.h dist/chi_squared.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_matgauss.c $(LDLIBS) -o tests/correctness/test_matgauss

tests/correctness/test_matgauss_recovery: tests/correctness/test_matgauss_recovery.c dist/mv/matgauss.h dist/mv/gauss.h dist/gauss.h dist/broadcast.h random/random.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_matgauss_recovery.c $(LDLIBS) -o tests/correctness/test_matgauss_recovery

tests/correctness/test_ad: tests/correctness/test_ad.c ad.h linalg/tensor.h dist/gauss.h dist/student.h dist/mv/gauss.h dist/mv/student.h dist/broadcast.h special.h random/random.h linalg/solver.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_ad.c $(LDLIBS) -o tests/correctness/test_ad

# Built with AUTO_INIT_CFLAGS (see above): this file's first check asserts that
# a node hands back a fully populated Tensor, and without a deterministic fill
# an unset field is whatever the stack held.
tests/correctness/ad_tensor_gradients: tests/correctness/ad_tensor_gradients.c ad.h special.h linalg/solver.h linalg/decomp.h linalg/tensor.h linalg/mat.h
	$(CC) $(CFLAGS) $(AUTO_INIT_CFLAGS) tests/correctness/ad_tensor_gradients.c $(LDLIBS) -o tests/correctness/ad_tensor_gradients

tests/correctness/test_tape_reset: tests/correctness/test_tape_reset.c ad.h linalg/solver.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_tape_reset.c $(LDLIBS) -o tests/correctness/test_tape_reset

tests/correctness/test_adam: tests/correctness/test_adam.c solver/adam.h solver/optimizer.h dist/gauss.h dist/broadcast.h random/random.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_adam.c $(LDLIBS) -o tests/correctness/test_adam

tests/correctness/test_optimizer: tests/correctness/test_optimizer.c solver/adam.h solver/optimizer.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_optimizer.c $(LDLIBS) -o tests/correctness/test_optimizer

tests/correctness/test_mlp: tests/correctness/test_mlp.c nn/mlp.h json.h solver/adam.h solver/optimizer.h ad.h special.h linalg/solver.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_mlp.c $(LDLIBS) -o tests/correctness/test_mlp

tests/correctness/test_cluster: tests/correctness/test_cluster.c cluster/cluster.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_cluster.c $(LDLIBS) -o tests/correctness/test_cluster

tests/correctness/test_frame: tests/correctness/test_frame.c frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_frame.c $(LDLIBS) -o tests/correctness/test_frame

tests/correctness/csv_missing_values: tests/correctness/csv_missing_values.c tests/check.h frame/csv.h frame/frame.h linalg/mat.h random/random.h
	$(CC) $(CFLAGS) tests/correctness/csv_missing_values.c $(LDLIBS) -o tests/correctness/csv_missing_values

tests/correctness/test_csv: tests/correctness/test_csv.c frame/csv.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_csv.c $(LDLIBS) -o tests/correctness/test_csv

tests/correctness/test_txt: tests/correctness/test_txt.c frame/txt.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_txt.c $(LDLIBS) -o tests/correctness/test_txt

tests/correctness/test_npy: tests/correctness/test_npy.c frame/npy.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_npy.c $(LDLIBS) -o tests/correctness/test_npy

tests/correctness/test_npz: tests/correctness/test_npz.c frame/npz.h frame/npy.h frame/sql.h frame/join.h frame/frame.h frame/gzip.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_npz.c $(LDLIBS) -o tests/correctness/test_npz

# A double build reading '<f4' members, which exists only at float64, so the
# binary is built with -DMAT_DOUBLE whatever MAT_DOUBLE says.
tests/correctness/float32_file_widening: tests/correctness/float32_file_widening.c frame/npz.h frame/npy.h frame/frame.h frame/gzip.h linalg/mat.h tests/check.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE tests/correctness/float32_file_widening.c $(LDLIBS) -o tests/correctness/float32_file_widening

# The one check here that runs against a live numpy rather than against bytes
# numpy produced once during development, which is the only way to test the
# writer at all - nothing in a Python-free suite can call np.load. numpy and
# pandas are development-tier dependencies,
# so this stays out of `test` and `check.sh` and is run on its own; the script
# reports a skip rather than a failure when neither is installed.
tests/correctness/npz_python_interop: tests/correctness/npz_python_interop.c frame/npz.h frame/npy.h frame/frame.h frame/gzip.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/npz_python_interop.c $(LDLIBS) -o tests/correctness/npz_python_interop

test-npz-python: tests/correctness/npz_python_interop
	python tests/correctness/npz_python_interop.py

HDF4_DEPS := frame/hdf4.h frame/npy.h frame/frame.h frame/gzip.h linalg/mat.h linalg/tensor.h

tests/correctness/hdf4_correctness: tests/correctness/hdf4_correctness.c $(HDF4_DEPS) tests/check.h
	$(CC) $(CFLAGS) tests/correctness/hdf4_correctness.c $(LDLIBS) -o tests/correctness/hdf4_correctness

# frame/hdf4.h against the HDF4 library of The HDF Group, which
# scripts/install-hdf4-reference.sh builds into _temp/hdf4. The library
# needs zlib and libjpeg, so this stays out of `test` and `check.sh`.
HDF4_REFERENCE := _temp/hdf4
HDF4_REFERENCE_LIBS := $(HDF4_REFERENCE)/lib/libmfhdf.a $(HDF4_REFERENCE)/lib/libhdf.a -ljpeg -lz

$(HDF4_REFERENCE)/lib/libmfhdf.a:
	bash scripts/install-hdf4-reference.sh

tests/correctness/hdf4_reference_agreement: tests/correctness/hdf4_reference_agreement.c $(HDF4_DEPS) tests/check.h $(HDF4_REFERENCE)/lib/libmfhdf.a
	$(CC) $(STAT_CFLAGS) -I$(HDF4_REFERENCE)/include tests/correctness/hdf4_reference_agreement.c $(HDF4_REFERENCE_LIBS) $(LDLIBS) -o tests/correctness/hdf4_reference_agreement

test-hdf4-reference: tests/correctness/hdf4_reference_agreement
	./tests/correctness/hdf4_reference_agreement

# Regenerates examples/datasets/hdf4_reference_fixtures.hdf, the file the
# library writes and tests/correctness/hdf4_correctness reads without it.
scripts/hdf4_reference_fixtures: scripts/hdf4_reference_fixtures.c $(HDF4_REFERENCE)/lib/libmfhdf.a
	$(CC) -O2 -I$(HDF4_REFERENCE)/include scripts/hdf4_reference_fixtures.c $(HDF4_REFERENCE_LIBS) -lm -o scripts/hdf4_reference_fixtures

hdf4-fixtures: scripts/hdf4_reference_fixtures
	./scripts/hdf4_reference_fixtures examples/datasets/hdf4_reference_fixtures.hdf

# frame/hdf4.h against the HDF4 library on the same reads and writes, at
# both precisions; out/bench_hdf4_f32_report.txt and
# out/bench_hdf4_f64_report.txt. Not part of `test` or bench.sh.
BENCH_HDF4_DEPS := tests/performance/bench_hdf4.c $(HDF4_DEPS) random/random.h $(HDF4_REFERENCE)/lib/libmfhdf.a

tests/performance/bench_hdf4: $(BENCH_HDF4_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -I$(HDF4_REFERENCE)/include tests/performance/bench_hdf4.c $(HDF4_REFERENCE_LIBS) $(LDLIBS) -o tests/performance/bench_hdf4

tests/performance/bench_hdf4_f64: $(BENCH_HDF4_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -DMAT_DOUBLE -I$(HDF4_REFERENCE)/include tests/performance/bench_hdf4.c $(HDF4_REFERENCE_LIBS) $(LDLIBS) -o tests/performance/bench_hdf4_f64

bench-hdf4: tests/performance/bench_hdf4 tests/performance/bench_hdf4_f64
	./tests/performance/bench_hdf4
	./tests/performance/bench_hdf4_f64

# Where an HDF4 read spends its time, stage by stage, at both precisions:
# out/hdf4_read_stages_f32_report.txt and out/hdf4_read_stages_f64_report.txt.
HDF4_READ_STAGES_DEPS := tests/performance/hdf4_read_stages.c $(HDF4_DEPS) random/random.h $(HDF4_REFERENCE)/lib/libmfhdf.a

tests/performance/hdf4_read_stages: $(HDF4_READ_STAGES_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -I$(HDF4_REFERENCE)/include tests/performance/hdf4_read_stages.c $(HDF4_REFERENCE_LIBS) $(LDLIBS) -o tests/performance/hdf4_read_stages

tests/performance/hdf4_read_stages_f64: $(HDF4_READ_STAGES_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -DMAT_DOUBLE -I$(HDF4_REFERENCE)/include tests/performance/hdf4_read_stages.c $(HDF4_REFERENCE_LIBS) $(LDLIBS) -o tests/performance/hdf4_read_stages_f64

bench-hdf4_read_stages: tests/performance/hdf4_read_stages tests/performance/hdf4_read_stages_f64
	./tests/performance/hdf4_read_stages
	./tests/performance/hdf4_read_stages_f64

# A candidate HDF4 reader and writer against a baseline source tree: what
# both read and write must be identical byte for byte, then the two are
# timed alternately. out/hdf4_candidates_f32_report.txt or _f64_report.txt:
#   git worktree add out/hdf4_baseline <commit>
#   make bench-hdf4_candidates HDF4_BASELINE=out/hdf4_baseline
#   make MAT_DOUBLE=1 bench-hdf4_candidates HDF4_BASELINE=out/hdf4_baseline
HDF4_CANDIDATE ?= .

bench-hdf4_candidates: tests/performance/hdf4_candidates.c tests/performance/hdf4_arm.c tests/performance/hdf4_arm.h $(HDF4_REFERENCE)/lib/libmfhdf.a
	@test -n "$(HDF4_BASELINE)" || { echo "set HDF4_BASELINE to the source tree to compare against"; exit 1; }
	$(CC) $(CFLAGS) -I$(HDF4_BASELINE) -DHDF4_ARM_ENTRY=hdf4_arm_baseline -c tests/performance/hdf4_arm.c -o tests/performance/hdf4_arm_baseline.o
	$(CC) $(CFLAGS) -I$(HDF4_CANDIDATE) -DHDF4_ARM_ENTRY=hdf4_arm_candidate -c tests/performance/hdf4_arm.c -o tests/performance/hdf4_arm_candidate.o
	$(CC) $(CFLAGS) -I$(HDF4_REFERENCE)/include tests/performance/hdf4_candidates.c tests/performance/hdf4_arm_baseline.o tests/performance/hdf4_arm_candidate.o $(HDF4_REFERENCE_LIBS) $(LDLIBS) -o tests/performance/hdf4_candidates
	rm -f tests/performance/hdf4_arm_baseline.o tests/performance/hdf4_arm_candidate.o
	./tests/performance/hdf4_candidates

# Checks mat_cumsum, tensor_cumsum and df_cumsum against numpy and polars in
# both precisions. Needs an interpreter with both: make test-cumsum-python PYTHON=...
CUMSUM_DEPS := tests/correctness/cumsum_reference_agreement.c linalg/mat.h linalg/tensor.h frame/frame.h
libcumsum_f64.so: $(CUMSUM_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/cumsum_reference_agreement.c $(LDLIBS) -o libcumsum_f64.so
libcumsum_f32.so: $(CUMSUM_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -shared -fPIC tests/correctness/cumsum_reference_agreement.c $(LDLIBS) -o libcumsum_f32.so
test-cumsum-python: libcumsum_f64.so libcumsum_f32.so
	$(or $(PYTHON),python3) tests/correctness/cumsum_reference_agreement.py

tests/correctness/band_chol_correctness: tests/correctness/band_chol_correctness.c linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h random/random.h tests/check.h
	$(CC) $(CFLAGS) tests/correctness/band_chol_correctness.c $(LDLIBS) -o tests/correctness/band_chol_correctness

# solver/brent.h computes in double whatever MAT_DOUBLE says. The test is
# built with CFLAGS all the same, so that it also compiles against each
# precision of linalg/mat.h, which brent.h includes.
tests/correctness/brent_correctness: tests/correctness/brent_correctness.c solver/brent.h linalg/mat.h random/random.h tests/check.h
	$(CC) $(CFLAGS) tests/correctness/brent_correctness.c $(LDLIBS) -o tests/correctness/brent_correctness

# float64 whatever MAT_DOUBLE says: the checks compare likelihoods and their
# central differences, which at float32 carry more rounding than the
# tolerances the reference comparisons need.
tests/correctness/kalman_correctness: tests/correctness/kalman_correctness.c tests/check.h $(KALMAN_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/kalman_correctness.c $(LDLIBS) -o tests/correctness/kalman_correctness

# float64 for the same reason. Writes its cache files under out/ and removes
# them.
tests/correctness/dynamic_factor_correctness: tests/correctness/dynamic_factor_correctness.c tests/check.h $(DYNAMIC_FACTOR_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/dynamic_factor_correctness.c $(LDLIBS) -o tests/correctness/dynamic_factor_correctness

# Checks filter/kalman.h and ss/dynamic_factor.h against the JAX code they
# translate, copied into tests/correctness/kalman_reference/:
# make test-kalman-python PYTHON=... for an interpreter with jax and numpy.
libkalman_agreement.so: tests/correctness/kalman_reference_agreement.c $(DYNAMIC_FACTOR_DEPS)
	$(CC) $(STAT_CFLAGS) -shared -fPIC tests/correctness/kalman_reference_agreement.c $(LDLIBS) -o libkalman_agreement.so
test-kalman-python: libkalman_agreement.so
	$(or $(PYTHON),python3) tests/correctness/kalman_reference_agreement.py

tests/correctness/hp_filter_correctness: tests/correctness/hp_filter_correctness.c filter/hp.h filter/kalman.h solver/brent.h solver/lbfgs.h tests/check.h linalg/solver.h linalg/factor.h linalg/tensor.h linalg/mat.h frame/frame.h random/random.h
	$(CC) $(CFLAGS) tests/correctness/hp_filter_correctness.c $(LDLIBS) -o tests/correctness/hp_filter_correctness

tests/correctness/hp_filter_recovery: tests/correctness/hp_filter_recovery.c filter/hp.h filter/kalman.h solver/brent.h solver/lbfgs.h tests/check.h linalg/solver.h linalg/factor.h linalg/tensor.h linalg/mat.h frame/frame.h random/random.h
	$(CC) $(STAT_CFLAGS) tests/correctness/hp_filter_recovery.c $(LDLIBS) -o tests/correctness/hp_filter_recovery

HP_CAUSAL_DEPS := filter/hp.h filter/kalman.h solver/brent.h solver/lbfgs.h tests/check.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/tensor.h linalg/mat.h frame/frame.h random/random.h

# The causal filter against the two-sided one; built at the precision
# MAT_DOUBLE selects, its bound scaled by the build's unit roundoff.
tests/correctness/hp_filter_causal_correctness: tests/correctness/hp_filter_causal_correctness.c $(HP_CAUSAL_DEPS)
	$(CC) $(CFLAGS) tests/correctness/hp_filter_causal_correctness.c $(LDLIBS) -o tests/correctness/hp_filter_causal_correctness

# The estimate of q, a likelihood maximised, at float64 like every other
# statistical binary.
tests/correctness/hp_filter_lambda_estimation: tests/correctness/hp_filter_lambda_estimation.c $(HP_CAUSAL_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/hp_filter_lambda_estimation.c $(LDLIBS) -o tests/correctness/hp_filter_lambda_estimation

tests/correctness/rolling_mean_correctness: tests/correctness/rolling_mean_correctness.c tests/check.h linalg/mat.h linalg/tensor.h frame/frame.h random/random.h
	$(CC) $(CFLAGS) tests/correctness/rolling_mean_correctness.c $(LDLIBS) -o tests/correctness/rolling_mean_correctness

# Checks mat_rolling_mean, tensor_rolling_mean and df_rolling_mean against numpy
# and polars in both precisions: make test-rolling-mean-python PYTHON=...
ROLLING_DEPS := tests/correctness/rolling_mean_reference_agreement.c linalg/mat.h linalg/tensor.h frame/frame.h
librolling_f64.so: $(ROLLING_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/rolling_mean_reference_agreement.c $(LDLIBS) -o librolling_f64.so
librolling_f32.so: $(ROLLING_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -shared -fPIC tests/correctness/rolling_mean_reference_agreement.c $(LDLIBS) -o librolling_f32.so
# Checks filter/hp.h against statsmodels and lpirfs' algorithm in both
# precisions: make test-hp-filter-python PYTHON=...
HP_DEPS := tests/correctness/hp_filter_reference_agreement.c filter/hp.h filter/kalman.h solver/brent.h solver/lbfgs.h linalg/solver.h linalg/factor.h linalg/tensor.h linalg/mat.h frame/frame.h
libhp_f64.so: $(HP_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/hp_filter_reference_agreement.c $(LDLIBS) -o libhp_f64.so
libhp_f32.so: $(HP_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -shared -fPIC tests/correctness/hp_filter_reference_agreement.c $(LDLIBS) -o libhp_f32.so
test-hp-filter-python: libhp_f64.so libhp_f32.so
	$(or $(PYTHON),python3) tests/correctness/hp_filter_reference_agreement.py

# Checks filter/hp.h's causal and two-sided filters, hp_log_likelihood and
# hp_estimate against statsmodels' UnobservedComponents smooth trend model with
# its exact diffuse start: make test-hp-state-space-python PYTHON=...
HPSS_DEPS := tests/correctness/hp_filter_state_space_agreement.c $(HP_CAUSAL_DEPS)
libhpss_f64.so: $(HPSS_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/hp_filter_state_space_agreement.c $(LDLIBS) -o libhpss_f64.so
libhpss_f32.so: $(HPSS_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -shared -fPIC tests/correctness/hp_filter_state_space_agreement.c $(LDLIBS) -o libhpss_f32.so
test-hp-state-space-python: libhpss_f64.so libhpss_f32.so
	$(or $(PYTHON),python3) tests/correctness/hp_filter_state_space_agreement.py

# Checks the banded Cholesky (linalg/decomp.h, linalg/solver.h) against
# scipy.linalg and numpy.linalg in both precisions:
# make test-band-chol-python PYTHON=...
BAND_CHOL_DEPS := tests/correctness/band_chol_reference_agreement.c linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h
libbandchol_f64.so: $(BAND_CHOL_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/band_chol_reference_agreement.c $(LDLIBS) -o libbandchol_f64.so
libbandchol_f32.so: $(BAND_CHOL_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -shared -fPIC tests/correctness/band_chol_reference_agreement.c $(LDLIBS) -o libbandchol_f32.so
test-band-chol-python: libbandchol_f64.so libbandchol_f32.so
	$(or $(PYTHON),python3) tests/correctness/band_chol_reference_agreement.py

# Checks solver/brent.h against scipy.optimize's bounded scalar minimizer:
# make test-brent-python PYTHON=... Two builds. libbrent_ieee.so drops
# -ffast-math and contracts no multiply-add, so its arithmetic is scipy's
# and the two searches must visit the same points; libbrent.so is the
# project's own flags, whose rounding can send a search down another path
# to the same minimum, so only the answers are compared there.
BRENT_DEPS := tests/correctness/brent_reference_agreement.c solver/brent.h linalg/mat.h
libbrent.so: $(BRENT_DEPS)
	$(CC) $(CFLAGS) -shared -fPIC tests/correctness/brent_reference_agreement.c $(LDLIBS) -o libbrent.so
libbrent_ieee.so: $(BRENT_DEPS)
	$(CC) $(filter-out -ffast-math,$(CFLAGS)) -ffp-contract=off -shared -fPIC tests/correctness/brent_reference_agreement.c $(LDLIBS) -o libbrent_ieee.so
test-brent-python: libbrent.so libbrent_ieee.so
	$(or $(PYTHON),python3) tests/correctness/brent_reference_agreement.py

# Injects the faults listed in tests/correctness/mutation_detection.py into a
# copy of the sources under out/mutation_detection/ and checks that the
# banded Cholesky and solver/brent.h tests catch them. Outside `test`: it
# rebuilds a test binary for every fault, and one check needs scipy.
test-mutations:
	$(or $(PYTHON),python3) tests/correctness/mutation_detection.py

# Checks frame/csv.h's missing-value markers against pandas, polars and R:
# make test-csv-na-python PYTHON=...
libcsvna_f64.so: tests/correctness/csv_missing_values_reference_agreement.c frame/csv.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/csv_missing_values_reference_agreement.c $(LDLIBS) -o libcsvna_f64.so
test-csv-na-python: libcsvna_f64.so
	$(or $(PYTHON),python3) tests/correctness/csv_missing_values_reference_agreement.py

# Checks regression.h's ols_covariance against statsmodels and lpirfs' newey_west,
# in both precisions: make test-ols-covariance-python PYTHON=...
OLSCOV_DEPS := tests/correctness/ols_covariance_reference_agreement.c regression.h stats.h dist/chi_squared.h linalg/solver.h linalg/factor.h linalg/decomp.h linalg/mat.h
libolscov_f64.so: $(OLSCOV_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/ols_covariance_reference_agreement.c $(LDLIBS) -o libolscov_f64.so
libolscov_f32.so: $(OLSCOV_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -shared -fPIC tests/correctness/ols_covariance_reference_agreement.c $(LDLIBS) -o libolscov_f32.so
test-ols-covariance-python: libolscov_f64.so libolscov_f32.so
	$(or $(PYTHON),python3) tests/correctness/ols_covariance_reference_agreement.py

# Checks lp/lp.h against lpirfs 0.2.5 itself, in both precisions; needs R with
# the lpirfs R package installed: make test-lp-python PYTHON=...
LP_DEPS := tests/correctness/lp_reference_agreement.c $(LP_MODEL_DEPS)
liblp_f64.so: $(LP_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/lp_reference_agreement.c $(LDLIBS) -o liblp_f64.so
liblp_f32.so: $(LP_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -shared -fPIC tests/correctness/lp_reference_agreement.c $(LDLIBS) -o liblp_f32.so
test-lp-python: liblp_f64.so liblp_f32.so
	$(or $(PYTHON),python3) tests/correctness/lp_reference_agreement.py

# Checks lp/lp_nl.h against lpirfs 0.2.5 itself, in both precisions; needs R
# with the lpirfs R package installed: make test-lp-nl-python PYTHON=...
LP_NL_DEPS := tests/correctness/lp_nl_reference_agreement.c $(LP_NL_MODEL_DEPS)
liblp_nl_f64.so: $(LP_NL_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/lp_nl_reference_agreement.c $(LDLIBS) -o liblp_nl_f64.so
liblp_nl_f32.so: $(LP_NL_DEPS)
	$(CC) $(filter-out -DMAT_DOUBLE,$(CFLAGS)) -shared -fPIC tests/correctness/lp_nl_reference_agreement.c $(LDLIBS) -o liblp_nl_f32.so
test-lp-nl-python: liblp_nl_f64.so liblp_nl_f32.so
	$(or $(PYTHON),python3) tests/correctness/lp_nl_reference_agreement.py

# special.h's regularized incomplete gamma functions against mpmath at 60
# digits, across df from 1 to 1000000 of the chi-squared tail; writes
# out/gammainc_reference_agreement_report.txt. Needs an interpreter with
# mpmath: make test-gammainc-python PYTHON=...
libgammainc_f64.so: tests/correctness/gammainc_reference_agreement.c special.h
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/gammainc_reference_agreement.c $(LDLIBS) -o libgammainc_f64.so
test-gammainc-python: libgammainc_f64.so
	$(or $(PYTHON),python3) tests/correctness/gammainc_reference_agreement.py

# inference/seri_mcs.h against the R code Seri et al. (2021) published with
# the paper, tests/correctness/seri_mcs_authors_code.R, from
# https://github.com/mmartinoli87/Model-Confidence-Set, on the paper's data
# and on random designs, in both precisions; writes
# out/seri_mcs_r_agreement_report.txt. Needs Rscript. The authors' code is
# development only: no install target copies anything from tests/.
libserimcs_f64.so: tests/correctness/seri_mcs_r_agreement.c $(SERI_MCS_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/seri_mcs_r_agreement.c $(LDLIBS) -o libserimcs_f64.so
libserimcs_f32.so: tests/correctness/seri_mcs_r_agreement.c $(SERI_MCS_DEPS)
	$(CC) $(CFLAGS) -shared -fPIC tests/correctness/seri_mcs_r_agreement.c $(LDLIBS) -o libserimcs_f32.so
test-seri-mcs-r: libserimcs_f64.so libserimcs_f32.so
	Rscript tests/correctness/seri_mcs_r_agreement.R

# Checks inference/fast_mcs.h against the authors' implementation of the
# paper, run on the same draws; needs numpy and a clone of
# https://github.com/Sylvain-Barde/fastMCS in _temp/fastMCS:
# git clone https://github.com/Sylvain-Barde/fastMCS _temp/fastMCS
# make test-fast-mcs-python PYTHON=...
libfastmcs_f64.so: tests/correctness/fast_mcs_reference_agreement.c $(FAST_MCS_DEPS)
	$(CC) $(CFLAGS) -DMAT_DOUBLE -shared -fPIC tests/correctness/fast_mcs_reference_agreement.c $(LDLIBS) -o libfastmcs_f64.so
test-fast-mcs-python: libfastmcs_f64.so
	$(or $(PYTHON),python3) tests/correctness/fast_mcs_reference_agreement.py

test-rolling-mean-python: librolling_f64.so librolling_f32.so
	$(or $(PYTHON),python3) tests/correctness/rolling_mean_reference_agreement.py

tests/correctness/cumsum_correctness: tests/correctness/cumsum_correctness.c tests/check.h linalg/mat.h linalg/tensor.h frame/frame.h random/random.h
	$(CC) $(CFLAGS) tests/correctness/cumsum_correctness.c $(LDLIBS) -o tests/correctness/cumsum_correctness

tests/correctness/test_json: tests/correctness/test_json.c json.h
	$(CC) $(CFLAGS) tests/correctness/test_json.c $(LDLIBS) -o tests/correctness/test_json

tests/correctness/test_sql: tests/correctness/test_sql.c frame/sql.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_sql.c $(LDLIBS) -o tests/correctness/test_sql

tests/correctness/test_join: tests/correctness/test_join.c frame/join.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/test_join.c $(LDLIBS) -o tests/correctness/test_join

tests/correctness/gzip_inflate: tests/correctness/gzip_inflate.c frame/gzip.h
	$(CC) $(CFLAGS) tests/correctness/gzip_inflate.c $(LDLIBS) -o tests/correctness/gzip_inflate

tests/correctness/gzip_deflate: tests/correctness/gzip_deflate.c frame/gzip.h
	$(CC) $(CFLAGS) tests/correctness/gzip_deflate.c $(LDLIBS) -o tests/correctness/gzip_deflate

tests/correctness/rdata_array_read: tests/correctness/rdata_array_read.c frame/rdata.h frame/gzip.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/rdata_array_read.c $(LDLIBS) -o tests/correctness/rdata_array_read

# --- statistical test and model suites (built at float64, see STAT_CFLAGS).
tests/correctness/adf_correctness: tests/correctness/adf_correctness.c $(UNIT_ROOT_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/adf_correctness.c $(LDLIBS) -o tests/correctness/adf_correctness

tests/correctness/kpss_correctness: tests/correctness/kpss_correctness.c $(UNIT_ROOT_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/kpss_correctness.c $(LDLIBS) -o tests/correctness/kpss_correctness

tests/correctness/dfgls_correctness: tests/correctness/dfgls_correctness.c $(UNIT_ROOT_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/dfgls_correctness.c $(LDLIBS) -o tests/correctness/dfgls_correctness

tests/correctness/otto_correctness: tests/correctness/otto_correctness.c $(UNIT_ROOT_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/otto_correctness.c $(LDLIBS) -o tests/correctness/otto_correctness

tests/correctness/hlt_union_correctness: tests/correctness/hlt_union_correctness.c $(UNIT_ROOT_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/hlt_union_correctness.c $(LDLIBS) -o tests/correctness/hlt_union_correctness

tests/correctness/hlt_break_correctness: tests/correctness/hlt_break_correctness.c $(UNIT_ROOT_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/hlt_break_correctness.c $(LDLIBS) -o tests/correctness/hlt_break_correctness

tests/correctness/hhlt_correctness: tests/correctness/hhlt_correctness.c $(UNIT_ROOT_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/hhlt_correctness.c $(LDLIBS) -o tests/correctness/hhlt_correctness

tests/correctness/zivot_andrews_correctness: tests/correctness/zivot_andrews_correctness.c $(UNIT_ROOT_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/zivot_andrews_correctness.c $(LDLIBS) -o tests/correctness/zivot_andrews_correctness

tests/correctness/johansen_correctness: tests/correctness/johansen_correctness.c $(COINTEGRATION_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/johansen_correctness.c $(LDLIBS) -o tests/correctness/johansen_correctness

tests/correctness/engle_granger_correctness: tests/correctness/engle_granger_correctness.c $(COINTEGRATION_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/engle_granger_correctness.c $(LDLIBS) -o tests/correctness/engle_granger_correctness

tests/correctness/maki_correctness: tests/correctness/maki_correctness.c $(COINTEGRATION_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/maki_correctness.c $(LDLIBS) -o tests/correctness/maki_correctness

tests/correctness/qlr_test_correctness: tests/correctness/qlr_test_correctness.c inference/qlr_test.h linalg/mat.h tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/qlr_test_correctness.c $(LDLIBS) -o tests/correctness/qlr_test_correctness

tests/correctness/kolmogorov_smirnov_correctness: tests/correctness/kolmogorov_smirnov_correctness.c inference/kolmogorov_smirnov.h stats.h dist/chi_squared.h random/random.h linalg/mat.h tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/kolmogorov_smirnov_correctness.c $(LDLIBS) -o tests/correctness/kolmogorov_smirnov_correctness

# Both precisions pass; built at float64 with the other inference suites.
tests/correctness/sign_restrictions_correctness: tests/correctness/sign_restrictions_correctness.c inference/sign_restrictions.h linalg/decomp.h dist/gauss.h stats.h random/random.h linalg/mat.h tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/sign_restrictions_correctness.c $(LDLIBS) -o tests/correctness/sign_restrictions_correctness

tests/correctness/lbfgs_correctness: tests/correctness/lbfgs_correctness.c solver/lbfgs.h random/random.h linalg/mat.h
	$(CC) $(STAT_CFLAGS) tests/correctness/lbfgs_correctness.c $(LDLIBS) -o tests/correctness/lbfgs_correctness

tests/correctness/score_driven_location_correctness: tests/correctness/score_driven_location_correctness.c $(SDLOC_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/score_driven_location_correctness.c $(LDLIBS) -o tests/correctness/score_driven_location_correctness

# float64: it compares the responses with central differences of a long double
# simulator to 1e-8 of their size.
tests/correctness/score_driven_location_impulse_responses: tests/correctness/score_driven_location_impulse_responses.c $(SDLOC_DEPS) $(QVARMA_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/score_driven_location_impulse_responses.c $(LDLIBS) -o tests/correctness/score_driven_location_impulse_responses

# Not a pass/fail test: the estimate with the invertibility condition imposed
# against the one where it is only checked, on the same samples; see the file's
# header. REPLICATIONS sets the samples per truth and length (default 20).
# Writes out/score_driven_location_invertibility_modes_study.txt and .csv.
tests/correctness/score_driven_location_invertibility_modes_study: tests/correctness/score_driven_location_invertibility_modes_study.c $(SDLOC_DEPS)
	$(CC) $(STAT_CFLAGS) -fopenmp tests/correctness/score_driven_location_invertibility_modes_study.c $(LDLIBS) -o tests/correctness/score_driven_location_invertibility_modes_study

study-score_driven_location_invertibility_modes: tests/correctness/score_driven_location_invertibility_modes_study
	./tests/correctness/score_driven_location_invertibility_modes_study

# float64: it checks standard errors against the sample size, which needs fits
# that converge. At float32 one of its four fits does not.
tests/correctness/qvarma_correctness: tests/correctness/qvarma_correctness.c $(QVARMA_DEPS)
	$(CC) $(STAT_CFLAGS) tests/correctness/qvarma_correctness.c $(LDLIBS) -o tests/correctness/qvarma_correctness

# The analytic-gradient filter against the traced one it replaced in the fit,
# which is the test that the hand derivation matches reverse mode. float64: it
# compares two gradients coordinate by coordinate and both against a central
# difference, and float32 cannot separate a real disagreement from rounding
# over a few thousand accumulations.
tests/correctness/qvarma_analytic_agreement: tests/correctness/qvarma_analytic_agreement.c $(QVARMA_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/qvarma_analytic_agreement.c $(LDLIBS) -o tests/correctness/qvarma_analytic_agreement

# float32: it compares conditioning between model shapes, and passes here.
tests/correctness/qvarma_gaussian_limit: tests/correctness/qvarma_gaussian_limit.c $(QVARMA_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/qvarma_gaussian_limit.c $(LDLIBS) -o tests/correctness/qvarma_gaussian_limit

tests/correctness/qvarma_identification: tests/correctness/qvarma_identification.c $(QVARMA_DEPS)
	$(CC) $(MODEL_CFLAGS) tests/correctness/qvarma_identification.c $(LDLIBS) -o tests/correctness/qvarma_identification

# float64: its Monte Carlo checks a likelihood ratio, a difference of two maxima
# of order 1e3 that has to resolve numbers of order one.
tests/correctness/lag_matrix_layout: tests/correctness/lag_matrix_layout.c tests/check.h random/random.h regression.h stats.h dist/chi_squared.h special.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/lag_matrix_layout.c $(LDLIBS) -o tests/correctness/lag_matrix_layout

tests/correctness/var_correctness: tests/correctness/var_correctness.c $(VAR_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/var_correctness.c $(LDLIBS) -o tests/correctness/var_correctness

tests/correctness/var_recovery: tests/correctness/var_recovery.c $(VAR_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/var_recovery.c $(LDLIBS) -o tests/correctness/var_recovery

tests/correctness/lp_correctness: tests/correctness/lp_correctness.c tests/correctness/lp_long_double_reference.h $(LP_MODEL_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/lp_correctness.c $(LDLIBS) -o tests/correctness/lp_correctness

tests/correctness/lp_recovery: tests/correctness/lp_recovery.c $(LP_MODEL_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/lp_recovery.c $(LDLIBS) -o tests/correctness/lp_recovery

tests/correctness/lp_nl_correctness: tests/correctness/lp_nl_correctness.c tests/correctness/lp_long_double_reference.h $(LP_NL_MODEL_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/lp_nl_correctness.c $(LDLIBS) -o tests/correctness/lp_nl_correctness

tests/correctness/lp_nl_recovery: tests/correctness/lp_nl_recovery.c $(LP_NL_MODEL_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/lp_nl_recovery.c $(LDLIBS) -o tests/correctness/lp_nl_recovery

tests/correctness/lp_nl_causal_correctness: tests/correctness/lp_nl_causal_correctness.c tests/correctness/lp_long_double_reference.h lp/lp_nl_causal.h $(LP_NL_MODEL_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/lp_nl_causal_correctness.c $(LDLIBS) -o tests/correctness/lp_nl_causal_correctness

tests/correctness/lp_bias_correctness: tests/correctness/lp_bias_correctness.c tests/correctness/lp_long_double_reference.h lp/lp_bias.h lp/lp_nl_causal.h random/block_bootstrap.h regression.h $(LP_NL_MODEL_DEPS) tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/lp_bias_correctness.c $(LDLIBS) -o tests/correctness/lp_bias_correctness

tests/correctness/qvarma_fixed_parameter_fit: tests/correctness/qvarma_fixed_parameter_fit.c $(QVARMA_DEPS) special.h tests/check.h
	$(CC) $(STAT_CFLAGS) tests/correctness/qvarma_fixed_parameter_fit.c $(LDLIBS) -o tests/correctness/qvarma_fixed_parameter_fit

# float32 against float64: the model tier's scripts run sd/qvarma.h at float32
# (MODEL_CFLAGS), and this checks that build against the same header at
# float64, compiled from a second file with STAT_CFLAGS and linked in. Every
# et_al. function either side uses is static inline, so the two precisions
# share one binary without a symbol collision.
tests/correctness/qvarma_float32_accuracy: tests/correctness/qvarma_float32_accuracy.c tests/correctness/qvarma_float32_accuracy_float64.c tests/correctness/qvarma_float32_accuracy.h $(QVARMA_DEPS) special.h tests/check.h
	$(CC) $(STAT_CFLAGS) -c tests/correctness/qvarma_float32_accuracy_float64.c -o tests/correctness/qvarma_float32_accuracy_float64.o
	$(CC) $(MODEL_CFLAGS) tests/correctness/qvarma_float32_accuracy.c tests/correctness/qvarma_float32_accuracy_float64.o $(LDLIBS) -o tests/correctness/qvarma_float32_accuracy

# --- integration tests (tests/integration/) ---
# What belongs here rather than
# in tests/correctness/: a check whose subject is the hand-off between two
# modules, not either module on its own. Every one of these binaries includes
# headers from at least two different directories, which is what tells them
# apart from a correctness suite at a glance.

# Anything reaching inference/unit_root.h, inference/cointegration.h or sd/ is built at float64
# through STAT_CFLAGS, for the reason given above that variable.
FRAME_TO_MODEL_DEPS := frame/csv.h frame/frame.h nn/mlp.h solver/adam.h \
                       solver/optimizer.h inference/mcs.h $(COINTEGRATION_DEPS) $(QVARMA_DEPS)

tests/integration/frame_to_model: tests/integration/frame_to_model.c $(FRAME_TO_MODEL_DEPS)
	$(CC) $(STAT_CFLAGS) -I. tests/integration/frame_to_model.c $(LDLIBS) -o tests/integration/frame_to_model

# frame/ -> linalg/tensor.h -> linalg/decomp.h, plus the .npy round trip. At
# float64 like the other statistical binaries here, since it factorizes each
# period's matrix and compares two paths to a tolerance.
tests/integration/frame_to_tensor: tests/integration/frame_to_tensor.c tests/check.h frame/csv.h frame/npy.h frame/frame.h linalg/tensor.h linalg/decomp.h linalg/factor.h linalg/mat.h random/random.h
	$(CC) $(STAT_CFLAGS) -I. tests/integration/frame_to_tensor.c $(LDLIBS) -o tests/integration/frame_to_tensor

# linalg/tensor.h -> ad.h -> solver/adam.h: the composition a model over
# matrix-valued observations is. float64, since it compares two optimizer
# trajectories element by element after sixty steps.
tests/integration/tensor_to_optimizer: tests/integration/tensor_to_optimizer.c tests/check.h ad.h linalg/tensor.h linalg/solver.h linalg/decomp.h linalg/factor.h linalg/mat.h solver/adam.h solver/optimizer.h random/random.h special.h
	$(CC) $(STAT_CFLAGS) -I. tests/integration/tensor_to_optimizer.c $(LDLIBS) -o tests/integration/tensor_to_optimizer

tests/integration/join_missing_values: tests/integration/join_missing_values.c frame/join.h frame/csv.h frame/frame.h inference/mcs.h dist/gauss.h dist/broadcast.h nn/mlp.h solver/adam.h solver/optimizer.h $(UNIT_ROOT_DEPS)
	$(CC) $(STAT_CFLAGS) -I. tests/integration/join_missing_values.c $(LDLIBS) -o tests/integration/join_missing_values

tests/integration/distributed_simulation: tests/integration/distributed_simulation.c cluster/cluster.h $(UNIT_ROOT_DEPS)
	$(CC) $(STAT_CFLAGS) -I. tests/integration/distributed_simulation.c $(LDLIBS) -o tests/integration/distributed_simulation

tests/integration/optimizer_swap: tests/integration/optimizer_swap.c nn/mlp.h solver/adam.h solver/optimizer.h ad.h json.h special.h random/random.h frame/frame.h linalg/solver.h linalg/decomp.h linalg/mat.h
	$(CC) $(CFLAGS) -I. tests/integration/optimizer_swap.c $(LDLIBS) -o tests/integration/optimizer_swap

tests/integration/pipeline_ownership: tests/integration/pipeline_ownership.c $(FRAME_TO_MODEL_DEPS) frame/join.h frame/sql.h frame/npy.h frame/rdata.h frame/gzip.h
	$(CC) $(STAT_CFLAGS) -I. tests/integration/pipeline_ownership.c $(LDLIBS) -o tests/integration/pipeline_ownership

# Built at float64 like every other statistical binary here, since it runs the
# unit root and co-integration tests through both arms of the round trip.
tests/integration/npz_to_statistics: tests/integration/npz_to_statistics.c $(FRAME_TO_MODEL_DEPS) frame/npz.h frame/npy.h frame/csv.h frame/gzip.h
	$(CC) $(STAT_CFLAGS) -I. tests/integration/npz_to_statistics.c $(LDLIBS) -o tests/integration/npz_to_statistics

# Two translation units on purpose. One proves every header can be included
# together; the second includes them in the reverse order and links against the
# first, which is what would catch a duplicate external symbol.
HEADER_COMPOSITION_SRC := tests/integration/header_composition.c tests/integration/header_composition_reverse.c
ALL_HEADERS := $(CORE_HEADERS) $(wildcard linalg/*.h random/*.h dist/*.h dist/mv/*.h solver/*.h frame/*.h cluster/*.h inference/*.h basis/*.h filter/*.h nn/*.h sd/*.h varima/*.h lp/*.h ss/*.h)

tests/integration/header_composition: $(HEADER_COMPOSITION_SRC) $(ALL_HEADERS)
	$(CC) $(STAT_CFLAGS) -I. $(HEADER_COMPOSITION_SRC) $(LDLIBS) -o tests/integration/header_composition

# The same two files at float32, which is what an install produces by default.
# A separate binary rather than a flag on the one above, since both precisions
# have to compile and only one of them can be built at a time.
tests/integration/header_composition_f32: $(HEADER_COMPOSITION_SRC) $(ALL_HEADERS)
	$(CC) -Wall -Wextra -O3 -march=native -ffast-math $(OPENMP_CFLAGS) $(BLAS_CFLAGS) -I. $(HEADER_COMPOSITION_SRC) $(LDLIBS) -o tests/integration/header_composition_f32

# Built at float64 like every other statistical binary here: it runs a
# least-squares fit on a design matrix built from levels data, and a model
# confidence set on the residuals of one.
tests/integration/basis_to_regression: tests/integration/basis_to_regression.c $(BASIS_DEPS) frame/csv.h frame/frame.h json.h inference/mcs.h dist/gauss.h dist/broadcast.h tests/check.h
	$(CC) $(STAT_CFLAGS) -I. tests/integration/basis_to_regression.c $(LDLIBS) -o tests/integration/basis_to_regression

INTEGRATION_TESTS := tests/integration/frame_to_model tests/integration/frame_to_tensor \
                     tests/integration/tensor_to_optimizer \
                     tests/integration/join_missing_values \
                     tests/integration/distributed_simulation tests/integration/optimizer_swap \
                     tests/integration/pipeline_ownership tests/integration/npz_to_statistics \
                     tests/integration/header_composition tests/integration/header_composition_f32 \
                     tests/integration/basis_to_regression

test-integration: $(INTEGRATION_TESTS)
	for t in $(INTEGRATION_TESTS); do ./$$t || exit 1; done

# The composition of two modules is exactly where an ownership mistake lives -
# a view into a frame that outlives it, a fit result owning memory a loader
# allocated - and every per-module suite is already sanitizer-clean on its own.
# Run this before committing changes that allocate memory.
test-integration-asan:
	@for t in $(INTEGRATION_TESTS); do \
	  src=$$t.c; double=-DMAT_DOUBLE; \
	  case $$t in \
	    tests/integration/header_composition) src="$(HEADER_COMPOSITION_SRC)";; \
	    tests/integration/header_composition_f32) src="$(HEADER_COMPOSITION_SRC)"; double=;; \
	  esac; \
	  echo "--- $$t"; \
	  $(CC) -fsanitize=address,undefined -g -O1 $(BLAS_CFLAGS) $$double -I. $$src $(LDLIBS) -o $$t.asan || exit 1; \
	  ./$$t.asan || exit 1; \
	  rm -f $$t.asan; \
	done

# Not a pass/fail test: a Monte Carlo study that writes
# out/qvarma_recovery_study.txt and prints nothing. Deliberately absent from
# `test` and `test-stress` - it fits hundreds of models. REPLICATIONS sets
# draws per cell (default 12), MAX_ITERATIONS the solver budget. -fopenmp
# because its replications are independent and run in parallel; without the
# flag the pragmas are discarded and it computes the same answers serially.
# float64: every cell of the study reads a standard error.
tests/correctness/qvarma_recovery_study: tests/correctness/qvarma_recovery_study.c $(QVARMA_DEPS)
	$(CC) $(STAT_CFLAGS) -fopenmp tests/correctness/qvarma_recovery_study.c $(LDLIBS) -o tests/correctness/qvarma_recovery_study

study-qvarma_recovery: tests/correctness/qvarma_recovery_study
	./tests/correctness/qvarma_recovery_study

# Not a pass/fail test: how fast the spread of each t-QVARMA(1,1,2) estimate
# shrinks as the sample doubles from 400 to 51200, 1000 fits per length, and
# how fast its bias shrinks, from 12000 fits per length up to T = 6400, for
# two designs that differ only in whether alpha_1 and alpha_2 are collinear.
# Writes out/qvarma_consistency_rate_study_<design>_*.{csv,txt} and resumes
# from the per-run files it appends to if stopped, so a design already run
# only reloads. RUNS, BIAS_RUNS, MAX_ITERATIONS and
# FORCE_REFIT=1 are read from the environment. float64: the spread at the
# longest samples is several orders of magnitude below one.
tests/correctness/qvarma_consistency_rate_study: tests/correctness/qvarma_consistency_rate_study.c $(QVARMA_DEPS)
	$(CC) $(STAT_CFLAGS) -fopenmp tests/correctness/qvarma_consistency_rate_study.c $(LDLIBS) -o tests/correctness/qvarma_consistency_rate_study

study-qvarma_consistency_rate: tests/correctness/qvarma_consistency_rate_study
	./tests/correctness/qvarma_consistency_rate_study noncollinear
	./tests/correctness/qvarma_consistency_rate_study collinear

# Not a pass/fail test: from what sample length a t-QVARMA(1,1,2) with K = 5
# recovers its parameters, over 200 true parameter sets from a Latin hypercube
# that covers the parameter space, at T = 400, 1000, 2000, 5000, 10000, each
# sample fitted from the truth and from a perturbed start. Every cell is one
# task of cluster/cluster.h, so it runs on every thread here and on any
# machine named in CLUSTER_ADDRS; writes out/qvarma_parameter_space_study_*
# and resumes from the per-length files it appends to. CONFIGS, REPLICATIONS,
# MAX_ITERATIONS, CAPPED_MAX_ITERATIONS (refit the fits that hit the cap with
# this larger budget) and FORCE_REFIT=1 are read from the environment. float64.
tests/correctness/qvarma_parameter_space_study: tests/correctness/qvarma_parameter_space_study.c $(QVARMA_DEPS) random/lhs.h cluster/cluster.h inference/kolmogorov_smirnov.h
	$(CC) $(STAT_CFLAGS) -fopenmp tests/correctness/qvarma_parameter_space_study.c $(LDLIBS) -o tests/correctness/qvarma_parameter_space_study

study-qvarma_parameter_space: tests/correctness/qvarma_parameter_space_study
	./tests/correctness/qvarma_parameter_space_study

# Timings and design-space work for solver/lbfgs.h and sd/qvarma.h. Never
# part of `test` or `bench.sh`: each compares a candidate implementation
# against the one it would replace, on its own, rather than against an
# external package, since the model tier is compared only between versions
# of itself.
# float32: it times the recursion and the tape, and reports which build it ran
# at. Build it with STAT_CFLAGS to time the other one.
tests/performance/qvarma_performance: tests/performance/qvarma_performance.c $(QVARMA_DEPS)
	$(CC) $(MODEL_CFLAGS) tests/performance/qvarma_performance.c $(LDLIBS) -o tests/performance/qvarma_performance

# The two arms of the precision choice the Makefile makes above, at four
# cross-section sizes. Built both ways, since comparing them is the point.
tests/performance/qvarma_precision: tests/performance/qvarma_precision.c $(QVARMA_DEPS)
	$(CC) $(MODEL_CFLAGS) tests/performance/qvarma_precision.c $(LDLIBS) -o tests/performance/qvarma_precision

tests/performance/qvarma_precision_float64: tests/performance/qvarma_precision.c $(QVARMA_DEPS)
	$(CC) $(STAT_CFLAGS) tests/performance/qvarma_precision.c $(LDLIBS) -o tests/performance/qvarma_precision_float64

bench-qvarma_precision: tests/performance/qvarma_precision tests/performance/qvarma_precision_float64
	./tests/performance/qvarma_precision
	./tests/performance/qvarma_precision_float64

# The analytic-gradient filter against the taped one it replaced in the fit,
# value and value+gradient, at one thread and at one per hardware thread.
# -fopenmp because the parallel column is the point: without the flag the
# pragmas are discarded and every cell measures one thread. Built both ways,
# since the fit runs at either precision. Both binaries take an optional thread
# count as their first argument, which is how a run is made comparable with a
# table from a machine with a different core count. Run directly:
#   make bench-qvarma_analytic_filter
tests/performance/qvarma_analytic_filter: tests/performance/qvarma_analytic_filter.c $(QVARMA_DEPS)
	$(CC) $(MODEL_CFLAGS) -fopenmp tests/performance/qvarma_analytic_filter.c $(LDLIBS) -o tests/performance/qvarma_analytic_filter

tests/performance/qvarma_analytic_filter_float64: tests/performance/qvarma_analytic_filter.c $(QVARMA_DEPS)
	$(CC) $(STAT_CFLAGS) -fopenmp tests/performance/qvarma_analytic_filter.c $(LDLIBS) -o tests/performance/qvarma_analytic_filter_float64

bench-qvarma_analytic_filter: tests/performance/qvarma_analytic_filter tests/performance/qvarma_analytic_filter_float64
	./tests/performance/qvarma_analytic_filter
	./tests/performance/qvarma_analytic_filter_float64

# A batch of fits with both levels of parallelism at once: an OpenMP loop over
# the fits inside one machine, cluster/cluster.h handing ranges of fits between
# machines. float32 (MODEL_CFLAGS): it times fits and reads no curvature, which
# is what that variable is for. Run directly:
#   make bench-qvarma_cluster_fits
tests/performance/qvarma_cluster_fits: tests/performance/qvarma_cluster_fits.c $(QVARMA_DEPS) cluster/cluster.h
	$(CC) $(MODEL_CFLAGS) -fopenmp tests/performance/qvarma_cluster_fits.c $(LDLIBS) -o tests/performance/qvarma_cluster_fits

tests/performance/qvarma_cluster_fits_float64: tests/performance/qvarma_cluster_fits.c $(QVARMA_DEPS) cluster/cluster.h
	$(CC) $(STAT_CFLAGS) -fopenmp tests/performance/qvarma_cluster_fits.c $(LDLIBS) -o tests/performance/qvarma_cluster_fits_float64

# The binary to deploy to a machine that is not this one. -march=native targets
# whatever this machine is, and the deploy daemon runs the coordinator's own
# executable on the other machine, so a native build is only safe where both
# machines are the same part. x86-64-v3 is AVX2, FMA and BMI2, which every
# machine this has run on has, and it measured the same speed as native on the
# analytic filter. Use this one for a run spanning two different machines.
tests/performance/qvarma_cluster_fits_portable: tests/performance/qvarma_cluster_fits.c $(QVARMA_DEPS) cluster/cluster.h
	$(CC) -Wall -Wextra -O3 -march=x86-64-v3 -ffast-math $(BLAS_CFLAGS) -fopenmp tests/performance/qvarma_cluster_fits.c $(LDLIBS) -o tests/performance/qvarma_cluster_fits_portable

bench-qvarma_cluster_fits: tests/performance/qvarma_cluster_fits tests/performance/qvarma_cluster_fits_float64
	./tests/performance/qvarma_cluster_fits
	./tests/performance/qvarma_cluster_fits_float64

# Would evaluating several series in one loop beat one at a time, on a machine
# already using every thread. A prototype of the recursion and its adjoint,
# scalar and batched, timed against each other at several thread counts; it
# does not call sd/qvarma.h, so the ratio is what transfers and not the
# microseconds. -fopenmp because the full-width row is the point. Run directly:
#   make bench-qvarma_batched_filter
tests/performance/qvarma_batched_filter: tests/performance/qvarma_batched_filter.c linalg/mat.h
	$(CC) $(MODEL_CFLAGS) -fopenmp tests/performance/qvarma_batched_filter.c $(LDLIBS) -o tests/performance/qvarma_batched_filter

tests/performance/qvarma_batched_filter_float64: tests/performance/qvarma_batched_filter.c linalg/mat.h
	$(CC) $(STAT_CFLAGS) -fopenmp tests/performance/qvarma_batched_filter.c $(LDLIBS) -o tests/performance/qvarma_batched_filter_float64

bench-qvarma_batched_filter: tests/performance/qvarma_batched_filter tests/performance/qvarma_batched_filter_float64
	./tests/performance/qvarma_batched_filter
	./tests/performance/qvarma_batched_filter_float64

# mat_eig_sym reporting a failure rather than asserting on it, timed against
# the version that asserted - see the file's own comment for how the second
# arm is built once the old version is only reachable through git.
tests/performance/eig_sym_status: tests/performance/eig_sym_status.c $(QVARMA_DEPS)
	$(CC) $(STAT_CFLAGS) tests/performance/eig_sym_status.c $(LDLIBS) -o tests/performance/eig_sym_status

tests/performance/lbfgs_candidates: tests/performance/lbfgs_candidates.c solver/lbfgs.h linalg/mat.h
	$(CC) $(STAT_CFLAGS) tests/performance/lbfgs_candidates.c $(LDLIBS) -o tests/performance/lbfgs_candidates

tests/performance/lbfgs_performance: tests/performance/lbfgs_performance.c solver/lbfgs.h random/random.h linalg/mat.h
	$(CC) $(STAT_CFLAGS) tests/performance/lbfgs_performance.c $(LDLIBS) -o tests/performance/lbfgs_performance

tests/performance/lbfgs_direction_threshold: tests/performance/lbfgs_direction_threshold.c random/random.h linalg/mat.h
	$(CC) $(STAT_CFLAGS) tests/performance/lbfgs_direction_threshold.c $(LDLIBS) -o tests/performance/lbfgs_direction_threshold

tests/performance/lbfgs_largest_threshold: tests/performance/lbfgs_largest_threshold.c random/random.h linalg/mat.h
	$(CC) $(STAT_CFLAGS) tests/performance/lbfgs_largest_threshold.c $(LDLIBS) -o tests/performance/lbfgs_largest_threshold

tests/performance/lbfgs_copy_threshold: tests/performance/lbfgs_copy_threshold.c random/random.h linalg/mat.h
	$(CC) $(STAT_CFLAGS) tests/performance/lbfgs_copy_threshold.c $(LDLIBS) -o tests/performance/lbfgs_copy_threshold

# A candidate rewrite of inference/mcs.h against the shipped header, on
# agreement first and on time and allocated bytes second. The occasion is
# a candidate that spends less memory; the harness is not specific to it.
#
#   make bench-mcs_candidates MCS_CANDIDATE=inference/mcs_lowmem.h
#   STRESS=1 make bench-mcs_candidates MCS_CANDIDATE=...   (adds the two widest cases)
#
# The candidate has to sit in inference/ beside the header it would
# replace: it is a copy of that file and inherits its relative includes,
# so ../frame/frame.h has to resolve from where it is compiled.
#
# With no MCS_CANDIDATE both arms are the shipped header, which is the
# harness checking itself: the two must then agree bit for bit and time
# within noise. inference/mcs.h and any candidate for it are static
# inline throughout, so the same source compiled against each produces
# two objects that share no symbol and link into one binary - which is
# what lets the two arms alternate inside a single process rather than
# being timed in two runs an hour apart. The recipe rebuilds both arms
# every time, since MCS_CANDIDATE is a command-line variable and make
# cannot see that it changed. Exits nonzero when the two arms disagree.
# Results go to out/mcs_candidates_report.txt. Not part of `test` or
# `bench.sh`.
# Run the three MCS correctness suites against a candidate header instead
# of the shipped one, which is the gate a candidate has to pass before its
# speed is worth reading:
#
#   make test-mcs-candidate MCS_CANDIDATE=inference/mcs_fast.h
#   STRESS=1 make test-mcs-candidate MCS_CANDIDATE=inference/mcs_fast.h
#
# The binaries are built beside the ordinary ones with a _candidate suffix
# so a candidate run never leaves a stale binary where `make test` looks
# for one. Always rebuilt, since MCS_CANDIDATE is a command-line variable.
test-mcs-candidate:
	$(CC) $(CFLAGS) -I. -DMCS_HEADER='"$(MCS_CANDIDATE)"' tests/correctness/test_mcs.c $(LDLIBS) -o tests/correctness/test_mcs_candidate
	$(CC) $(CFLAGS) -I. -DMCS_HEADER='"$(MCS_CANDIDATE)"' tests/correctness/test_mcs_variance.c $(LDLIBS) -o tests/correctness/test_mcs_variance_candidate
	$(CC) $(CFLAGS) -I. -DMCS_HEADER='"$(MCS_CANDIDATE)"' tests/correctness/mcs_primitives.c $(LDLIBS) -o tests/correctness/mcs_primitives_candidate
	$(CC) $(CFLAGS) -I. -DMCS_HEADER='"$(MCS_CANDIDATE)"' tests/correctness/mcs_size_and_power.c $(LDLIBS) -o tests/correctness/mcs_size_and_power_candidate
	./tests/correctness/test_mcs_candidate
	./tests/correctness/test_mcs_variance_candidate
	./tests/correctness/mcs_primitives_candidate
	./tests/correctness/mcs_size_and_power_candidate
	rm -f tests/correctness/test_mcs_candidate tests/correctness/test_mcs_variance_candidate tests/correctness/mcs_primitives_candidate tests/correctness/mcs_size_and_power_candidate

MCS_CANDIDATE ?= inference/mcs.h
MCS_ARM_DEPS := inference/mcs.h dist/gauss.h dist/broadcast.h tests/performance/mcs_arm.h stats.h dist/chi_squared.h random/random.h special.h frame/frame.h linalg/mat.h

# fast_mcs() against mcs(): cost of one call from 8 to 1000 models, and
# how often the two disagree over replications of the paper's design.
# FAST_MCS_TABLE=<csv> FAST_MCS_SKIP_COLUMNS=<k> adds a real loss table.
# Results go to out/fast_mcs_against_mcs_report.txt. Not part of `test` or
# bench.sh.
bench-fast_mcs_against_mcs: tests/performance/fast_mcs_against_mcs.c $(FAST_MCS_DEPS) frame/csv.h
	$(CC) $(CFLAGS) -I. tests/performance/fast_mcs_against_mcs.c $(LDLIBS) -o tests/performance/fast_mcs_against_mcs
	./tests/performance/fast_mcs_against_mcs

# A candidate version of seri_mcs() against a baseline: every output of
# seri_mcs(), mcs() and fast_mcs() compared over a grid of datasets (the
# binary fails if any decision differs), then both timed alternately. Both
# are source trees of this library; the candidate defaults to the working
# tree. Results go to out/seri_mcs_candidates_report.txt. Not part of `test`
# or bench.sh.
#   git worktree add out/seri_mcs_baseline <commit>
#   make bench-seri_mcs_candidates SERI_MCS_BASELINE=out/seri_mcs_baseline
#   STRESS=1 make bench-seri_mcs_candidates SERI_MCS_BASELINE=...   (adds 8000 to 60000 models)
SERI_MCS_CANDIDATE ?= .
bench-seri_mcs_candidates: tests/performance/seri_mcs_candidates.c tests/performance/seri_mcs_arm.c tests/performance/seri_mcs_arm.h
	@test -n "$(SERI_MCS_BASELINE)" || { echo "set SERI_MCS_BASELINE to the source tree to compare against"; exit 1; }
	$(CC) $(CFLAGS) -I$(SERI_MCS_BASELINE) -DSERI_MCS_ARM_ENTRY=seri_mcs_arm_baseline -c tests/performance/seri_mcs_arm.c -o tests/performance/seri_mcs_arm_baseline.o
	$(CC) $(CFLAGS) -I$(SERI_MCS_CANDIDATE) -DSERI_MCS_ARM_ENTRY=seri_mcs_arm_candidate -c tests/performance/seri_mcs_arm.c -o tests/performance/seri_mcs_arm_candidate.o
	$(CC) $(CFLAGS) tests/performance/seri_mcs_candidates.c tests/performance/seri_mcs_arm_baseline.o tests/performance/seri_mcs_arm_candidate.o $(LDLIBS) -o tests/performance/seri_mcs_candidates
	rm -f tests/performance/seri_mcs_arm_baseline.o tests/performance/seri_mcs_arm_candidate.o
	./tests/performance/seri_mcs_candidates

# A candidate version of frame/npy.h and frame/npz.h against a baseline:
# every reader on .npy and .npz files of 1000 to 1000000 rows,
# df_read_npz_columns on 300-column archives, and df_read_npz on archives
# with a string column and row labels, through both trees (frame/gzip.h and
# frame/frame.h included), compared byte for byte and then timed in
# alternated batches, at the
# precision MAT_DOUBLE selects. Results go to
# out/npy_read_candidates_report_f32.txt or _f64.txt. Not part of `test` or
# bench.sh.
#   git worktree add out/npy_read_baseline <commit>
#   make bench-npy_read_candidates NPY_READ_BASELINE=out/npy_read_baseline
#   make MAT_DOUBLE=1 bench-npy_read_candidates NPY_READ_BASELINE=out/npy_read_baseline
NPY_READ_CANDIDATE ?= .
bench-npy_read_candidates: tests/performance/npy_read_candidates.c tests/performance/npy_read_arm.c tests/performance/npy_read_arm.h
	@test -n "$(NPY_READ_BASELINE)" || { echo "set NPY_READ_BASELINE to the source tree to compare against"; exit 1; }
	$(CC) $(CFLAGS) -I$(NPY_READ_BASELINE) -DNPY_READ_ARM_ENTRY=npy_read_arm_baseline -c tests/performance/npy_read_arm.c -o tests/performance/npy_read_arm_baseline.o
	$(CC) $(CFLAGS) -I$(NPY_READ_CANDIDATE) -DNPY_READ_ARM_ENTRY=npy_read_arm_candidate -c tests/performance/npy_read_arm.c -o tests/performance/npy_read_arm_candidate.o
	$(CC) $(CFLAGS) tests/performance/npy_read_candidates.c tests/performance/npy_read_arm_baseline.o tests/performance/npy_read_arm_candidate.o $(LDLIBS) -o tests/performance/npy_read_candidates
	rm -f tests/performance/npy_read_arm_baseline.o tests/performance/npy_read_arm_candidate.o
	./tests/performance/npy_read_candidates

# Where a full read of a 1000000-row stored .npz with a string column spends
# its time, stage by stage, and what freeing a million strings costs by which
# threads allocated and free them; see the file's header. Writes
# out/npz_read_stages_report.txt. Not part of `test` or bench.sh.
tests/performance/npz_read_stages: tests/performance/npz_read_stages.c frame/npz.h frame/npy.h frame/gzip.h frame/frame.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/npz_read_stages.c $(LDLIBS) -o tests/performance/npz_read_stages
bench-npz_read_stages: tests/performance/npz_read_stages
	./tests/performance/npz_read_stages

# seri_mcs() timing from 16 to 50000 models and from 200 to 100000
# observations, against the per-column moments it computes and against one
# row-major read of the same losses, with mcs() beside it on the small cases.
# Results go to out/seri_mcs_performance_report.txt. Not part of `test` or
# bench.sh.
bench-seri_mcs_performance: tests/performance/seri_mcs_performance.c $(SERI_MCS_DEPS)
	$(CC) $(CFLAGS) -I. tests/performance/seri_mcs_performance.c $(LDLIBS) -o tests/performance/seri_mcs_performance
	./tests/performance/seri_mcs_performance

# seri_mcs() against the authors' R code on the same losses, timed from R:
# their procedure, seri_mcs() through one .C() call, and seri_mcs() in a
# loop inside C. Results go to out/seri_mcs_against_authors_report.txt.
# Needs Rscript. Not part of `test` or bench.sh.
bench-seri_mcs_against_authors: libserimcs_f64.so libserimcs_f32.so
	Rscript tests/performance/seri_mcs_against_authors.R

bench-mcs_candidates: tests/performance/mcs_candidates.c tests/performance/mcs_arm.c $(MCS_ARM_DEPS) $(MCS_CANDIDATE)
	$(CC) $(CFLAGS) -I. -DMCS_ARM_HEADER='"inference/mcs.h"' -DMCS_ARM_ENTRY=mcs_arm_current -c tests/performance/mcs_arm.c -o tests/performance/mcs_arm_current.o
	$(CC) $(CFLAGS) -I. -DMCS_ARM_HEADER='"$(MCS_CANDIDATE)"' -DMCS_ARM_ENTRY=mcs_arm_candidate -c tests/performance/mcs_arm.c -o tests/performance/mcs_arm_candidate.o
	$(CC) $(CFLAGS) -I. -DMCS_ARM_CURRENT_HEADER='"inference/mcs.h"' -DMCS_ARM_CANDIDATE_HEADER='"$(MCS_CANDIDATE)"' tests/performance/mcs_candidates.c tests/performance/mcs_arm_current.o tests/performance/mcs_arm_candidate.o $(LDLIBS) -o tests/performance/mcs_candidates
	rm -f tests/performance/mcs_arm_current.o tests/performance/mcs_arm_candidate.o
	./tests/performance/mcs_candidates

# --- LAPACKE comparison targets (see LAPACKE_LIBS at the top of this file).
# Each pairs a routine this library now computes against CBLAS with the
# LAPACKE routine it replaced, checking they agree and timing them against
# each other. These are the only targets that link -llapacke, and they are
# deliberately absent from `test` and `bench.sh`.
tests/correctness/norm_blas_only: tests/correctness/norm_blas_only.c tests/lapacke_dispatch.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/norm_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/norm_blas_only

tests/performance/norm_lapack_removal: tests/performance/norm_lapack_removal.c tests/lapacke_dispatch.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/norm_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/norm_lapack_removal

tests/correctness/chol_blas_only: tests/correctness/chol_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/chol_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/chol_blas_only

tests/performance/chol_lapack_removal: tests/performance/chol_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/chol_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/chol_lapack_removal

tests/correctness/chol_solve_blas_only: tests/correctness/chol_solve_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/chol_solve_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/chol_solve_blas_only

tests/performance/chol_solve_lapack_removal: tests/performance/chol_solve_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/chol_solve_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/chol_solve_lapack_removal

tests/correctness/lu_blas_only: tests/correctness/lu_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/lu_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/lu_blas_only

tests/performance/lu_lapack_removal: tests/performance/lu_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/lu_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/lu_lapack_removal

tests/correctness/lu_solve_blas_only: tests/correctness/lu_solve_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/lu_solve_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/lu_solve_blas_only

tests/performance/lu_solve_lapack_removal: tests/performance/lu_solve_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/lu_solve_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/lu_solve_lapack_removal

tests/correctness/qr_blas_only: tests/correctness/qr_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/qr_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/qr_blas_only

tests/performance/qr_lapack_removal: tests/performance/qr_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/qr_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/qr_lapack_removal

tests/correctness/lstsq_blas_only: tests/correctness/lstsq_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/lstsq_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/lstsq_blas_only

tests/performance/lstsq_lapack_removal: tests/performance/lstsq_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/lstsq_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/lstsq_lapack_removal

tests/correctness/lstsq_rd_blas_only: tests/correctness/lstsq_rd_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/lstsq_rd_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/lstsq_rd_blas_only

tests/performance/lstsq_rd_lapack_removal: tests/performance/lstsq_rd_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/lstsq_rd_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/lstsq_rd_lapack_removal

tests/correctness/eig_blas_only: tests/correctness/eig_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/eig_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/eig_blas_only

tests/performance/eig_lapack_removal: tests/performance/eig_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/eig_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/eig_lapack_removal

tests/correctness/sysolve_blas_only: tests/correctness/sysolve_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/sysolve_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/sysolve_blas_only

tests/performance/sysolve_lapack_removal: tests/performance/sysolve_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/sysolve_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/sysolve_lapack_removal

tests/correctness/eigsym_blas_only: tests/correctness/eigsym_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/eigsym_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/eigsym_blas_only

tests/performance/eigsym_lapack_removal: tests/performance/eigsym_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/eigsym_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/eigsym_lapack_removal

tests/correctness/svd_blas_only: tests/correctness/svd_blas_only.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/correctness/svd_blas_only.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/correctness/svd_blas_only

tests/performance/svd_lapack_removal: tests/performance/svd_lapack_removal.c tests/lapacke_dispatch.h linalg/factor.h linalg/mat.h
	$(CC) $(CFLAGS) tests/performance/svd_lapack_removal.c $(LDLIBS) $(LAPACKE_LIBS) -o tests/performance/svd_lapack_removal

LAPACK_COMPARISON_TESTS := tests/correctness/norm_blas_only tests/correctness/chol_blas_only tests/correctness/chol_solve_blas_only tests/correctness/lu_blas_only tests/correctness/lu_solve_blas_only tests/correctness/qr_blas_only tests/correctness/lstsq_blas_only tests/correctness/lstsq_rd_blas_only tests/correctness/sysolve_blas_only tests/correctness/eigsym_blas_only tests/correctness/svd_blas_only tests/correctness/eig_blas_only
LAPACK_COMPARISON_BENCH := tests/performance/norm_lapack_removal tests/performance/chol_lapack_removal tests/performance/chol_solve_lapack_removal tests/performance/lu_lapack_removal tests/performance/lu_solve_lapack_removal tests/performance/qr_lapack_removal tests/performance/lstsq_lapack_removal tests/performance/lstsq_rd_lapack_removal tests/performance/sysolve_lapack_removal tests/performance/eigsym_lapack_removal tests/performance/svd_lapack_removal tests/performance/eig_lapack_removal

# Correctness only - fast, and what to run after touching a kernel.
lapack-comparison: $(LAPACK_COMPARISON_TESTS)
	for t in $(LAPACK_COMPARISON_TESTS); do STRESS=1 ./$$t || exit 1; done

# The same tests under AddressSanitizer and UndefinedBehaviorSanitizer.
# These kernels hand raw pointers and leading dimensions to BLAS, and a
# workspace sized for one call path but reused by another overruns it
# silently - a real one shipped here, an _larfb workspace sized for the
# right-hand sides and then used across the wider matrix. That failed as a
# heap corruption at exit, nowhere near the write, so the sanitizers earn
# their place as a separate gate rather than a nicety.
lapack-comparison-asan:
	for t in $(LAPACK_COMPARISON_TESTS); do \
	  $(CC) -Wall -Wextra -O1 -g -fsanitize=address,undefined $(OPENMP_CFLAGS) $(BLAS_CFLAGS) \
	    $(if $(MAT_DOUBLE),-DMAT_DOUBLE) $$t.c $(LDLIBS) $(LAPACKE_LIBS) -o $$t.asan || exit 1; \
	  STRESS=1 ./$$t.asan || exit 1; \
	  rm -f $$t.asan; \
	done

# ad.h's tape pools every op's forward value (not just the Node struct and
# gradient) whose value is a plain elementwise result or a small reduction -
# a Node carries val_pooled recording whether tape_free must mat_free its
# value or leave it to the block release. A bug in that bookkeeping (a value
# that should have been marked pooled but wasn't, or the reverse) is an
# invalid free or a heap-buffer-overflow, not a wrong number, so it would not
# show up as a failed assert in tests/correctness/test_ad.c or test_mlp.c -
# it needs a sanitizer to be caught at all. test_mlp.c is included because
# nn/mlp.h's mlp_fit is the real per-epoch tape-build/backward/free consumer,
# not just ad.h's own unit tests. test_tape_reset.c is included for the same
# reason on tape_reset specifically: a block chain that should have been
# reused but wasn't (or the reverse - reused when it should have grown) is
# also a memory-safety bug, not a wrong number.
AD_ASAN_TESTS := tests/correctness/test_ad tests/correctness/ad_tensor_gradients tests/correctness/test_tape_reset tests/correctness/test_mlp
ad-asan:
	for t in $(AD_ASAN_TESTS); do \
	  $(CC) -Wall -Wextra -O1 -g -fsanitize=address,undefined $(OPENMP_CFLAGS) $(BLAS_CFLAGS) \
	    $(if $(MAT_DOUBLE),-DMAT_DOUBLE) $$t.c $(LDLIBS) -o $$t.asan || exit 1; \
	  STRESS=1 ./$$t.asan || exit 1; \
	  rm -f $$t.asan; \
	done

# The timings as well. Each benchmark exits nonzero if its replacement is
# slower than the LAPACKE routine anywhere it measured, so this target
# failing is the signal that a kernel is not ready for production. They run
# at OpenBLAS's full thread count, since performance is
# measured at full capacity; each report records the count it ran with.
lapack-comparison-bench: $(LAPACK_COMPARISON_BENCH)
	for b in $(LAPACK_COMPARISON_BENCH); do ./$$b || exit 1; done

test: tests/correctness/poly_correctness tests/correctness/spline_design_correctness tests/correctness/spline_basis_correctness tests/correctness/spline_objects_correctness tests/correctness/test_mat tests/correctness/test_tensor tests/correctness/test_tensor_serial tests/correctness/cumsum_correctness tests/correctness/rolling_mean_correctness tests/correctness/hp_filter_correctness tests/correctness/hp_filter_recovery tests/correctness/hp_filter_causal_correctness tests/correctness/hp_filter_lambda_estimation tests/correctness/kalman_correctness tests/correctness/dynamic_factor_correctness tests/correctness/test_decomp tests/correctness/test_solver tests/correctness/band_chol_correctness tests/correctness/lstsq_rank_deficiency tests/correctness/chol_singularity tests/correctness/singularity_rule_comparison tests/correctness/ols_pseudo_inverse_fallback tests/correctness/ols_resampled_rows_correctness tests/correctness/ols_replication_bias_correctness tests/correctness/hac_covariance_correctness tests/correctness/ols_covariance_correctness tests/correctness/ols_covariance_recovery tests/correctness/lag_matrix_layout tests/correctness/rank_rule_consistency tests/correctness/test_special tests/correctness/test_stats tests/correctness/test_random tests/correctness/test_lhs tests/correctness/block_bootstrap_correctness tests/correctness/test_mcs tests/correctness/test_mcs_variance tests/correctness/mcs_primitives tests/correctness/mcs_size_and_power tests/correctness/fast_mcs_correctness tests/correctness/fast_mcs_size_and_power tests/correctness/seri_mcs_correctness tests/correctness/test_broadcast tests/correctness/test_gauss tests/correctness/chi_squared_tail_correctness tests/correctness/test_student tests/correctness/test_mvgauss tests/correctness/test_mvstudent tests/correctness/mvstudent_traced_agreement tests/correctness/test_matgauss tests/correctness/test_matgauss_recovery tests/correctness/mv_density_dispatch tests/correctness/test_ad tests/correctness/ad_tensor_gradients tests/correctness/test_tape_reset tests/correctness/test_adam tests/correctness/test_optimizer tests/correctness/test_cluster tests/correctness/test_mlp tests/correctness/test_frame tests/correctness/test_csv tests/correctness/csv_missing_values tests/correctness/test_txt tests/correctness/test_npy tests/correctness/test_npz tests/correctness/float32_file_widening tests/correctness/test_json tests/correctness/test_sql tests/correctness/test_join tests/correctness/gzip_inflate tests/correctness/gzip_deflate tests/correctness/hdf4_correctness tests/correctness/rdata_array_read tests/correctness/adf_correctness tests/correctness/kpss_correctness tests/correctness/dfgls_correctness tests/correctness/otto_correctness tests/correctness/hlt_union_correctness tests/correctness/hlt_break_correctness tests/correctness/hhlt_correctness tests/correctness/zivot_andrews_correctness tests/correctness/johansen_correctness tests/correctness/engle_granger_correctness tests/correctness/maki_correctness tests/correctness/qlr_test_correctness tests/correctness/kolmogorov_smirnov_correctness tests/correctness/sign_restrictions_correctness tests/correctness/lbfgs_correctness tests/correctness/brent_correctness tests/correctness/score_driven_location_correctness tests/correctness/score_driven_location_impulse_responses tests/correctness/qvarma_correctness tests/correctness/qvarma_analytic_agreement tests/correctness/qvarma_gaussian_limit tests/correctness/qvarma_identification tests/correctness/qvarma_fixed_parameter_fit tests/correctness/qvarma_float32_accuracy tests/correctness/var_correctness tests/correctness/var_recovery tests/correctness/lp_correctness tests/correctness/lp_recovery tests/correctness/lp_nl_correctness tests/correctness/lp_nl_recovery tests/correctness/lp_nl_causal_correctness tests/correctness/lp_bias_correctness $(INTEGRATION_TESTS)
	for t in $^; do ./$$t || exit 1; done

test-stress: tests/correctness/poly_correctness tests/correctness/spline_design_correctness tests/correctness/spline_basis_correctness tests/correctness/spline_objects_correctness tests/correctness/test_mat tests/correctness/test_tensor tests/correctness/test_tensor_serial tests/correctness/cumsum_correctness tests/correctness/rolling_mean_correctness tests/correctness/hp_filter_correctness tests/correctness/hp_filter_recovery tests/correctness/hp_filter_causal_correctness tests/correctness/hp_filter_lambda_estimation tests/correctness/kalman_correctness tests/correctness/dynamic_factor_correctness tests/correctness/test_decomp tests/correctness/test_solver tests/correctness/band_chol_correctness tests/correctness/lstsq_rank_deficiency tests/correctness/chol_singularity tests/correctness/singularity_rule_comparison tests/correctness/ols_pseudo_inverse_fallback tests/correctness/ols_resampled_rows_correctness tests/correctness/ols_replication_bias_correctness tests/correctness/hac_covariance_correctness tests/correctness/ols_covariance_correctness tests/correctness/ols_covariance_recovery tests/correctness/lag_matrix_layout tests/correctness/rank_rule_consistency tests/correctness/test_special tests/correctness/test_stats tests/correctness/test_random tests/correctness/test_lhs tests/correctness/block_bootstrap_correctness tests/correctness/test_mcs tests/correctness/test_mcs_variance tests/correctness/mcs_primitives tests/correctness/mcs_size_and_power tests/correctness/fast_mcs_correctness tests/correctness/fast_mcs_size_and_power tests/correctness/seri_mcs_correctness tests/correctness/test_broadcast tests/correctness/test_gauss tests/correctness/chi_squared_tail_correctness tests/correctness/test_student tests/correctness/test_mvgauss tests/correctness/test_mvstudent tests/correctness/mvstudent_traced_agreement tests/correctness/test_matgauss tests/correctness/test_matgauss_recovery tests/correctness/mv_density_dispatch tests/correctness/test_ad tests/correctness/ad_tensor_gradients tests/correctness/test_tape_reset tests/correctness/test_adam tests/correctness/test_optimizer tests/correctness/test_cluster tests/correctness/test_mlp tests/correctness/test_frame tests/correctness/test_csv tests/correctness/csv_missing_values tests/correctness/test_txt tests/correctness/test_npy tests/correctness/test_npz tests/correctness/float32_file_widening tests/correctness/test_json tests/correctness/test_sql tests/correctness/test_join tests/correctness/gzip_inflate tests/correctness/gzip_deflate tests/correctness/hdf4_correctness tests/correctness/rdata_array_read tests/correctness/adf_correctness tests/correctness/kpss_correctness tests/correctness/dfgls_correctness tests/correctness/otto_correctness tests/correctness/hlt_union_correctness tests/correctness/hlt_break_correctness tests/correctness/hhlt_correctness tests/correctness/zivot_andrews_correctness tests/correctness/johansen_correctness tests/correctness/engle_granger_correctness tests/correctness/maki_correctness tests/correctness/qlr_test_correctness tests/correctness/kolmogorov_smirnov_correctness tests/correctness/sign_restrictions_correctness tests/correctness/lbfgs_correctness tests/correctness/brent_correctness tests/correctness/score_driven_location_correctness tests/correctness/score_driven_location_impulse_responses tests/correctness/qvarma_correctness tests/correctness/qvarma_analytic_agreement tests/correctness/qvarma_gaussian_limit tests/correctness/qvarma_identification tests/correctness/qvarma_fixed_parameter_fit tests/correctness/qvarma_float32_accuracy tests/correctness/var_correctness tests/correctness/var_recovery tests/correctness/lp_correctness tests/correctness/lp_recovery tests/correctness/lp_nl_correctness tests/correctness/lp_nl_recovery tests/correctness/lp_nl_causal_correctness tests/correctness/lp_bias_correctness $(INTEGRATION_TESTS)
	for t in $^; do STRESS=1 ./$$t || exit 1; done

# built without -ffast-math so NaN/inf behavior is defined by IEEE 754
tests/correctness/test_mat_special: tests/correctness/test_mat_special.c linalg/mat.h
	$(CC) -Wall -Wextra -O1 -g $(OPENMP_CFLAGS) $(BLAS_CFLAGS) $(if $(MAT_DOUBLE),-DMAT_DOUBLE) tests/correctness/test_mat_special.c $(LDLIBS) -o tests/correctness/test_mat_special

test-special: tests/correctness/test_mat_special
	./tests/correctness/test_mat_special

# Install the core and model tiers.

# The recipes below are silenced with @ and print a summary instead. What a
# person needs after an install is where the headers went, how many, which
# pkg-config name to ask for and whether pkg-config will find it - not the
# install(1) and printf(1) invocations that put them there.

# Printed only when the tier was asked for directly, so `install-model` (which
# depends on install-core) shows one build line naming the model tier rather
# than two naming both.
CORE_IS_GOAL := $(filter install-core,$(MAKECMDGOALS))

# pkg-config searches a fixed list of directories; a prefix outside it needs
# PKG_CONFIG_PATH set or the .pc file is invisible however correctly it was
# written. Checked rather than guessed from whether PREFIX looks standard.
PC_SEARCH_PATH := $(shell pkg-config --variable pc_path pkg-config 2>/dev/null)
PKGCONFIG_IS_SEARCHED := $(filter $(PKGCONFIGDIR),$(subst :, ,$(PC_SEARCH_PATH)))

# $(call) splits its arguments on commas, so any comma inside one has to
# arrive as $(COMMA).
COMMA := ,

# One tier's summary. The header count is taken by the shell at recipe run
# time rather than by $(shell) at read time, which would count the directory
# as it was before the install and always report zero.
#   $(1) tier name   $(2) directories it installed   $(3) note under pkg-config
define tier_summary
	@n=$$(find $(addprefix $(INCDIR)/,$(2)) -maxdepth 1 -name '*.h' 2>/dev/null | wc -l); \
	printf '\net_al. $(VERSION) - $(1) tier installed\n'; \
	printf '  %-12s %s headers -> %s\n' "installed" "$$n" "$(INCDIR)"; \
	printf '  %-12s %s\n' "" "$(3)"; \
	printf '  %-12s et_al.-$(1).pc -> %s\n' "pkg-config" "$(PKGCONFIGDIR)"
endef

# How to compile against what was just installed, plus the one thing that
# silently breaks it.
define build_hint
	@printf '\n  build against it\n'
	@printf '    cc myproject.c $$(pkg-config --cflags --libs et_al.-$(1)) -o myproject\n'
	$(if $(PKGCONFIG_IS_SEARCHED),,@printf '\n  pkg-config does not search that directory$(COMMA) so export it first\n    export PKG_CONFIG_PATH=$(PKGCONFIGDIR)\n')
	@printf '\n'
endef

install-core:
	@install -d $(INCDIR) $(PKGCONFIGDIR)
	@install -m 644 $(CORE_HEADERS) $(INCDIR)/
	@for d in $(CORE_SUBDIRS); do install -d $(INCDIR)/$$d; install -m 644 $$d/*.h $(INCDIR)/$$d/; done
	@printf 'prefix=%s\nincludedir=$${prefix}/include/et_al.\n\nName: et_al.-core\nDescription: ET_AL. core - dense linear algebra, autodiff, and general-purpose statistics\nVersion: %s\nCflags: -I$${includedir} %s %s\nLibs: -lm %s %s\n' \
		"$(PREFIX)" "$(VERSION)" "$(OPENMP_CFLAGS)" "$(BLAS_CFLAGS)" "$(OPENMP_CFLAGS)" "$(BLAS_LIBS)" > $(PKGCONFIGDIR)/et_al.-core.pc
	$(call tier_summary,core,. $(CORE_SUBDIRS),$(words $(CORE_HEADERS)) at the root$(COMMA) the rest under $(addsuffix /,$(CORE_SUBDIRS)))
	@printf '  %-12s -lm %s\n' "links" "$(strip $(BLAS_LIBS))"
	$(if $(CORE_IS_GOAL),$(call build_hint,core))

install-model: install-core
	@for d in $(MODEL_SUBDIRS); do install -d $(INCDIR)/$$d; install -m 644 $$d/*.h $(INCDIR)/$$d/; done
	@printf 'prefix=%s\nincludedir=$${prefix}/include/et_al.\n\nName: et_al.-model\nDescription: ET_AL. model layer - model architectures with fitting APIs (nn/, sd/, varima/, lp/)\nVersion: %s\nRequires: et_al.-core\nCflags: -I$${includedir}\nLibs:\n' \
		"$(PREFIX)" "$(VERSION)" > $(PKGCONFIGDIR)/et_al.-model.pc
	$(call tier_summary,model,$(MODEL_SUBDIRS),under $(addsuffix /,$(MODEL_SUBDIRS)))
	@printf '  %-12s et_al.-core$(COMMA) so naming this alone pulls in both tiers\n' "requires"
	$(call build_hint,model)

# uninstall-core also removes model - a model install with no core underneath
# it is broken either way, so leaving it dangling is not a safer default.
uninstall-model:
	@for d in $(MODEL_SUBDIRS); do rm -rf $(INCDIR)/$$d; done
	@rm -f $(PKGCONFIGDIR)/et_al.-model.pc
	@printf 'et_al. - model tier removed ($(addsuffix /,$(MODEL_SUBDIRS)) and et_al.-model.pc)\n'

uninstall-core: uninstall-model
	@rm -f $(addprefix $(INCDIR)/,$(CORE_HEADERS))
	@for d in $(CORE_SUBDIRS); do rm -rf $(INCDIR)/$$d; done
	@rm -f $(PKGCONFIGDIR)/et_al.-core.pc
	@-rmdir $(INCDIR) 2>/dev/null || true
	@printf 'et_al. - core tier removed ($(INCDIR) and et_al.-core.pc)\n'

.PHONY: test-hdf4-reference hdf4-fixtures bench-hdf4 bench-hdf4_read_stages bench-hdf4_candidates seri-runs-npz bench-lp_bias_candidates bench-ols_bootstrap_cholesky_candidates test-mutations bench-npz_read_stages test-hp-state-space-python bench-band_chol_block_threshold bench-band_chol_solve_threshold test-band-chol-python test-brent-python bench-median_repeated_values bench-median_candidates bench-selection_dispatch_candidates bench-npy_read_candidates bench-lp_throughput bench-rolling_mean_threshold bench-cumsum_threshold bench-dargsort_threshold bench-tensor_omp_threshold bench-tensor_reduce_tile bench-tensor_batch_threads study-mcs_settings bench-mcs_candidates bench-fast_mcs_against_mcs bench-seri_mcs_performance bench-seri_mcs_candidates bench-seri_mcs_against_authors test-mcs-candidate test test-stress test-special test-npz-python test-cumsum-python test-rolling-mean-python test-hp-filter-python test-lp-python test-lp-nl-python test-ols-covariance-python test-fast-mcs-python test-seri-mcs-r test-gammainc-python test-csv-na-python test-lhs-r bench-lhs test-basis-r bench-basis test-integration test-integration-asan examples ad-asan study-qvarma_recovery study-qvarma_consistency_rate study-qvarma_parameter_space study-score_driven_location_invertibility_modes install-core install-model uninstall-core uninstall-model

# Where one evaluation of the Woodbury Kalman filter spends its time, stage by
# stage, on ss/dynamic_factor.h's systems; see the file's header. Writes
# out/kalman_woodbury_profile_report.txt. Not part of `test` or bench.sh.
tests/performance/kalman_woodbury_profile: tests/performance/kalman_woodbury_profile.c $(DYNAMIC_FACTOR_DEPS)
	$(CC) $(STAT_CFLAGS) tests/performance/kalman_woodbury_profile.c $(LDLIBS) -o tests/performance/kalman_woodbury_profile
bench-kalman_woodbury_profile: tests/performance/kalman_woodbury_profile
	./tests/performance/kalman_woodbury_profile

# The Kalman filter's correctness suites against a candidate rewrite of
# filter/kalman.h and ss/dynamic_factor.h instead of the shipped headers,
# the gate a candidate passes before its speed is worth reading:
#
#   make test-kalman-candidate KALMAN_CANDIDATE=filter/kalman_new.h DYNAMIC_FACTOR_CANDIDATE=ss/dynamic_factor_new.h
#   STRESS=1 make test-kalman-candidate ...
#
# A candidate sits beside the header it would replace, so its relative
# includes resolve. Built with a _candidate suffix and removed after, so a
# candidate run never leaves a binary where `make test` looks for one.
KALMAN_CANDIDATE ?= filter/kalman.h
DYNAMIC_FACTOR_CANDIDATE ?= ss/dynamic_factor.h
test-kalman-candidate:
	$(CC) $(STAT_CFLAGS) -I. -DKALMAN_HEADER='"$(KALMAN_CANDIDATE)"' tests/correctness/kalman_correctness.c $(LDLIBS) -o tests/correctness/kalman_correctness_candidate
	$(CC) $(STAT_CFLAGS) -I. -DDYNAMIC_FACTOR_HEADER='"$(DYNAMIC_FACTOR_CANDIDATE)"' tests/correctness/dynamic_factor_correctness.c $(LDLIBS) -o tests/correctness/dynamic_factor_correctness_candidate
	./tests/correctness/kalman_correctness_candidate
	./tests/correctness/dynamic_factor_correctness_candidate
	rm -f tests/correctness/kalman_correctness_candidate tests/correctness/dynamic_factor_correctness_candidate

# A candidate rewrite of ss/dynamic_factor.h and the filter/kalman.h it
# includes against the shipped headers, agreement first and time second;
# see tests/performance/kalman_candidates.c. With no KALMAN_ARM_CANDIDATE
# both arms are the shipped headers, the harness checking itself. Always
# rebuilt, since the candidate is a command-line variable. The two arms are
# linked twice, production first and candidate first, because where each
# arm's code lands in the binary moves its time by a few percent; the first
# binary runs the second for its timings. Exits nonzero when the arms
# disagree. Writes out/kalman_candidates_report.txt. Not part of `test` or
# bench.sh:
#
#   make bench-kalman_candidates KALMAN_ARM_CANDIDATE=ss/dynamic_factor_new.h
KALMAN_ARM_CANDIDATE ?= ss/dynamic_factor.h
bench-kalman_candidates: tests/performance/kalman_candidates.c tests/performance/kalman_arm.c tests/performance/kalman_arm.h
	$(CC) $(STAT_CFLAGS) -I. -DKALMAN_ARM_HEADER='"ss/dynamic_factor.h"' -DKALMAN_ARM_ENTRY=kalman_arm_production -c tests/performance/kalman_arm.c -o tests/performance/kalman_arm_production.o
	$(CC) $(STAT_CFLAGS) -I. -DKALMAN_ARM_HEADER='"$(KALMAN_ARM_CANDIDATE)"' -DKALMAN_ARM_ENTRY=kalman_arm_candidate -c tests/performance/kalman_arm.c -o tests/performance/kalman_arm_candidate.o
	$(CC) $(STAT_CFLAGS) -DKALMAN_ARM_CANDIDATE_NAME='"$(KALMAN_ARM_CANDIDATE)"' tests/performance/kalman_candidates.c tests/performance/kalman_arm_production.o tests/performance/kalman_arm_candidate.o $(LDLIBS) -o tests/performance/kalman_candidates
	$(CC) $(STAT_CFLAGS) -DKALMAN_ARM_CANDIDATE_NAME='"$(KALMAN_ARM_CANDIDATE)"' tests/performance/kalman_candidates.c tests/performance/kalman_arm_candidate.o tests/performance/kalman_arm_production.o $(LDLIBS) -o tests/performance/kalman_candidates_swapped
	rm -f tests/performance/kalman_arm_production.o tests/performance/kalman_arm_candidate.o
	./tests/performance/kalman_candidates ./tests/performance/kalman_candidates_swapped

# What the gradient part of one Woodbury Kalman evaluation is made of, piece
# by piece, on ss/dynamic_factor.h's systems; see the file's header. Writes
# out/kalman_derivative_profile_report.txt. Not part of `test` or bench.sh.
tests/performance/kalman_derivative_profile: tests/performance/kalman_derivative_profile.c $(DYNAMIC_FACTOR_DEPS)
	$(CC) $(STAT_CFLAGS) tests/performance/kalman_derivative_profile.c $(LDLIBS) -o tests/performance/kalman_derivative_profile
bench-kalman_derivative_profile: tests/performance/kalman_derivative_profile
	./tests/performance/kalman_derivative_profile

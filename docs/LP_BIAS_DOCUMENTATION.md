# lp/lp_bias.h - the finite-sample bias of local projection responses

## Overview

**Installation tier:** model (see [Installation tiers](CONTRIBUTING.md#installation-tiers) in `docs/CONTRIBUTING.md`). It is post-estimation of `lp/lp.h`, `lp/lp_nl.h` and `lp/lp_nl_causal.h`, and builds on the resampled-row least squares of `regression.h` and on `random/block_bootstrap.h`.

The impulse responses a local projection estimates are biased in finite samples. This header estimates that bias for the responses of `lp_lin` and of both states of the state-dependent model, in two ways:

- the **simulation bias**, from `M` independent replications of a model at the sample length, for a configuration that can be simulated;
- the **bias of one series**, `b_d`, from that series alone by the circular block bootstrap, for data with no replications.

References:

- "Bias-corrected IRF matching in the Model Confidence Set", `docs/bias_expansion_requirements.md` of the scoredriven_validation project, revision of 2026-11-28, Sections 5 and 6. This is the procedure implemented here, and the names `b_d`, `beta_d`, `L*`, `W`, `l`, `B` and `H_T` are its own.
- P. Rilstone, V. K. Srivastava and A. Ullah, "The second-order bias and mean squared error of nonlinear estimators", *Journal of Econometrics* 75(2), 1996, 369-395; and Y. Bao and A. Ullah, "The second-order bias and mean squared error of estimators in time-series models", *Journal of Econometrics* 140(2), 2007, 650-669, for the second-order bias.
- S. N. Lahiri, *Resampling Methods for Dependent Data*, Springer, 2003, Sections 4.3 and 5, for the block bootstrap of an M-estimator and of its bias; D. N. Politis and H. White, "Automatic block-length selection for the dependent bootstrap", *Econometric Reviews* 23(1), 2004, 53-70, for the block length (see `docs/BLOCK_BOOTSTRAP_DOCUMENTATION.md`).

## The two estimates

At horizon `h >= 1` the response of variable `k` to shock `j` in state `s` is `sum_m beta_h[first lag of m in s][k] d[m][j]`: the first-lag coefficients of that horizon's regression times the shock matrix `d`. At horizon 0 it is `d` itself. Write `g` for this map from coefficients to responses. Section 1 of the procedure takes each response to be a function of its own horizon's coefficients only, so `d` is held as given. Then `g` is linear, no derivative is needed, the bias at horizon 0 is 0, and the bias of `d`, and of the response through `d`, is not estimated.

**Simulation bias** (Section 5). For each horizon, `ols_replication_bias` (`regression.h`) takes the `M` replications' `H_T = x'x / T_h`, the Jacobian of the least squares estimating equation on that horizon's `T_h` rows, and their coefficients, and returns the coefficients' bias `b_beta = -H_hat^-1 C_hat`. `H_hat` is the mean of the replications' `H_T`, and `C_hat` the sample covariance between `H_T` and the coefficients written out in `docs/REGRESSION_DOCUMENTATION.md`; this is eq. (5.10) in the least squares case, where the second derivative of the estimating equation is zero. The response bias is `g` applied to `b_beta`, with `d` at `d_bar`, the mean of the replications' `d`.

**Bias of one series** (Section 6, eqs. (6.1) and (6.2)). `beta_d` denotes the coefficients fitted on the series.

1. Every horizon's regression is fitted again by `ols`, on exactly the rows the bootstrap resamples, keeping its residuals `u` and the rows of `(x'x)^-1` of the first-lag coefficients (`regression.h`'s `OlsBootstrap`). The state-dependent model's weight is the fit's `fz`, computed once on the series and carried with each row.
2. The block length `l` is the median, a half rounded up, of the Politis-White length (`politis_white_circular_block_length`) of every series `q_(t,a) = x_(t,a) (x_t' beta_d - y_(t,k)) = -x_(t,a) u_(t,k)`, the contribution of row `t` to the estimating equation of coefficient `a` in equation `k`. It runs over every horizon, every equation and every first-lag coefficient, each series on its horizon's rows. A series with no variance is left out; if all are, `l = 1`.
3. A draw is a circular block bootstrap sample of the rows at length `l`, described by `W`, the diagonal matrix of how many times it takes each row. It gives the draw's coefficients `beta*` and its first-order term `L* = beta_d + (x'x)^-1 x' W u`. The summand of eq. (6.2), `g(beta*) - g(L*)`, is `g` applied to their difference, since `g` is linear. A draw whose `x' W x` has no Cholesky factor is drawn again and counted in `redrawn`.
4. `b_d` is the mean of the summand over `B` draws. `B` starts at `options.step` and grows by `options.step` until, for every response, the Monte Carlo standard error `r / sqrt(B)` is at most `options.tolerance` times `s`, or `B` reaches `options.max_draws`. Here `r` is the standard deviation of the summand over the draws and `s` that of `g(beta*)`, both with divisor `B - 1`. `rule_met` records which of the two ended it. The procedure sets no largest `B`; the default cap is 100,000.

The subtracted term `g(L*) - g(beta_d)` has bootstrap mean exactly zero, so it lowers the variance of the estimate without changing its mean. This needs the two conditions of Section 6: every row's expected count is 1, which the circular block bootstrap gives, and `beta_d` is the least squares fit on exactly the rows resampled, which step 1 gives.

## Which rows

`LpSpec.rows` (`lp/lp.h`) chooses the rows of every horizon for the fits, the regressions and the bootstrap alike:

- `LP_ROWS_PER_HORIZON`, 0, the default and `lpirfs`' convention: horizon `h` uses every period whose target exists, `T - p - h + 1` rows. The bootstrap draws each horizon separately on its own rows, the horizons one after another from the same random stream.
- `LP_ROWS_COMMON`: every horizon uses the last horizon's `T - p - hor + 1` rows, and the VAR behind `d` uses those rows too, `y` up to period `T - hor`. One draw serves every horizon, as Section 6 states it, through `ols_bootstrap_draw_rows`, which computes only the first-lag rows and never forms `x' W u` for the `K hor` targets.

On common rows the last horizon's regression is the same as on its own rows, since the rows coincide.

## API reference

```c
typedef struct { double tolerance; int step; int max_draws; int max_redrawn; } LpBootstrapOptions;
LpBootstrapOptions lp_bootstrap_default_options(void); /* 0.01, 500, 100000, 1000 */

typedef struct { int status; Tensor irf_lin_bias; } LpLinSimulationBias;
typedef struct { int status; Tensor irf_s1_bias, irf_s2_bias; } LpNlSimulationBias;
typedef struct { int status; Tensor irf_lin_bias; int l, B, redrawn, rule_met; } LpLinBootstrapBias;
typedef struct { int status; Tensor irf_s1_bias, irf_s2_bias; int l, B, redrawn, rule_met; } LpNlBootstrapBias;

LpLinSimulationBias lp_lin_simulation_bias(const LpRegressions *replications, int M, LpSpec spec);
LpNlSimulationBias lp_nl_simulation_bias(const LpRegressions *replications, int M, LpNlSpec spec);
LpLinBootstrapBias lp_lin_bootstrap_bias(Mat y, LpSpec spec, Mat d, Rng *rng, LpBootstrapOptions options);
LpNlBootstrapBias lp_nl_bootstrap_bias(Mat y, Mat fz, LpNlSpec spec, Mat d, Rng *rng, LpBootstrapOptions options);
void lp_lin_simulation_bias_free(LpLinSimulationBias *bias); /* and one for each of the other three types */
```

Every bias tensor is `K x (hor + 1) x K`, indexed `[response][horizon][shock]` like the fit's `irf_lin_mean`, `irf_s1_mean` and `irf_s2_mean`, so a response less its bias is an element-wise difference.

- The simulation bias takes each replication's `LpRegressions`, from `lp_lin_regressions(y_r, spec)` or `lp_nl_regressions(y_r, fit_r.fz, spec)`, which carries its own `d`; nothing else from a replication's fit is needed. Each must have status 0 and a `d`. `status` is 0, or the first horizon at which some replication's regression was not of full rank or `H_hat` had no Cholesky factor.
- The bootstrap takes the series, the spec, the fit's `d` and, for the state-dependent model, the fit's `fz`, together with the random stream `rng` that every draw comes from, so an estimate is reproducible from its seed. `status` is 0; -1 for a NaN or an infinity in the data; `k > 0` when column `k` of the data design is numerically dependent on the earlier columns at some horizon; -2 when more than `options.max_redrawn` draws had no Cholesky factor.
- When `status` is not 0 the tensors are empty.

`examples/lp_bias_example.c` (`make examples/lp_bias_example`) computes both estimates for both models and both row conventions on simulated data and writes `examples/out/lp_bias_example_report.txt`.

For this header, `lp/lp.h` and `lp/lp_nl.h` also gained the rows convention and the regressions of every horizon in full:

```c
typedef enum { LP_ROWS_PER_HORIZON = 0, LP_ROWS_COMMON = 1 } LpRows; /* the last field of LpSpec, rows */
typedef struct { int status; Tensor beta, H_T; Mat d; int *ols_status; } LpRegressions;
LpRegressions lp_lin_regressions(Mat y, LpSpec spec);
LpRegressions lp_nl_regressions(Mat y, Mat fz, LpNlSpec spec); /* lp/lp_nl.h */
Mat lp_regressions_beta(const LpRegressions *regressions, int h); /* n x K view of horizon h */
Mat lp_regressions_H_T(const LpRegressions *regressions, int h); /* n x n view */
void lp_regressions_free(LpRegressions *regressions);
```

`LpRegressions` holds every coefficient of every equation at every horizon, `beta` (`hor x n x K`), and `H_T` (`hor x n x n`, computed from the triangular factor `R` the fit already holds, since `R' R = x'x`). Both come from the same `_lp_horizons` call the fit makes, so the fit's first-lag blocks are rows of `beta`. The fit's cache file records `rows`; a file written before the field existed loads as `LP_ROWS_PER_HORIZON`, which is what every such file holds.

## Testing

`tests/correctness/lp_bias_correctness.c`, float64. Measured values:

- Regressions, both models and both row conventions, on 3 AR(1) series with coefficient 0.7 over 120 periods (`random_walks` of `lp_long_double_reference.h`, `rng_new(20261220, 0)`), 2 lags, 6 horizons. Every coefficient agrees with that header's long double least squares on the same rows to `6.6e-16` of the largest coefficient of its horizon; `H_T` with its long double value to `8.2e-16`; the first-lag rows times `d` with the fit's responses to `9.7e-17`. On common rows, the last horizon equals the per-horizon one exactly, and `d` equals `var_fit`'s on `y` up to period `T - hor` to `4.9e-17`, for `lp_lin` and for `lp_nl` fitted alone.
- The cache: a common-rows fit is refused for a per-horizon spec; a file with its `rows` field removed loads for a per-horizon spec and is refused for a common-rows one.
- Simulation bias against the empirical bias of a VAR(1) in 2 variables with coefficient matrix `A = [0.5 0.1; 0 0.4]` and standard normal errors, 100 periods after 50 of burn-in, 10,000 replications (`rng_new(20261221, r)` for replication `r`). The model is `lp_lin` with 1 lag and 3 horizons, whose first-lag block at horizon `h` has the pseudo-true value `A^h`. The empirical bias is the mean over replications of the first-lag block times `d_bar`, minus `A^h d_bar`; the formula is evaluated on 10 batches of 1,000. For the response of variable 1 to shock 1 at horizon 1, the formula gives `-0.02858` (standard error `0.00020`) against an empirical `-0.02780` (`0.00090`). The tolerance is 4 combined standard errors plus 10 per cent of the empirical bias; the largest gap over all responses is 0.37 of it.
- The state-dependent simulation bias equals `ols_replication_bias` composed by hand to `2.5e-18`, on 60 replications with the causal weight, and the regressions' `d` equals the fits' to `5.6e-17`.
- The bootstrap against a brute-force implementation written in the test: the same draws from the same seed, each draw's rows gathered and solved in long double, `L*` computed in long double, `B = 40`. For `lp_lin` on each horizon's own rows and `lp_nl_causal` on common rows, with 2 variables, 1 lag, 3 horizons and 80 periods, both give the same block length, 2, and `b_d` agrees to `8.6e-16` and `1.5e-15` of its largest entry.
- Properties, on 2 variables, 2 lags, 4 horizons and 200 periods with step 200 and tolerance 0.05: horizon 0 is 0, `B` is a multiple of the step, and the rule is met at `B = 200`, on both row conventions. A strided view of `y` gives the same estimate. A NaN gives status -1 and two proportional variables a positive status. A variable that is zero except in one period makes 326 draws fail over 50 draws of every horizon, all redrawn, and gives status -2 when `max_redrawn` is 0.

Not tested: whether `b_d` is close to the true bias of a series, which needs a study over many series rather than a pass/fail check; and anything at float32.

## Speed

`make bench-lp_bias_candidates LP_BIAS_BASELINE=<tree>` times this header's bootstrap from a candidate source tree against a baseline one, after comparing every estimate byte for byte; the setup and the changes measured with it are in `docs/REGRESSION_DOCUMENTATION.md`, "Speed of the resampled-row functions". On that setup (16 threads on an AMD Ryzen 7 4800H, each bootstrapping its own series of 5 variables over 400 periods with 4 lags and 15 horizons, float64, 2026-11-29), one draw of every horizon took, per thread:

- `lp_lin`, each horizon on its own rows: 0.60 to 0.63 ms;
- `lp_nl_causal`, own rows: 1.7 to 1.8 ms;
- `lp_lin`, common rows: 0.12 ms;
- `lp_nl_causal`, common rows: 0.29 to 0.30 ms.

These are wall times of the whole parallel region divided by the number of draws, so they include each series' fit, block length and setup; in a profile of the code before the speed changes of 2026-11-29 those took 1 to 5 per cent of the total. Common rows cost about a fifth of own rows because one draw serves all 15 horizons.

## Structure

The bootstrap is one internal workspace, `_LpBootstrap`, and a function per step: `_lp_bootstrap_new` fits every horizon's regression (one `OlsBootstrap` per horizon, or one for all on common rows), `_lp_bootstrap_block_length` chooses `l`, `_lp_bootstrap_draw` makes one draw of one fit, redrawing while `x' W x` has no Cholesky factor, and adds its summands to the running sums, `_lp_bootstrap_rule_met` applies the stopping rule, and `_lp_bootstrap_bias` runs them in that order. The workspace records, for each listed first-lag coefficient, its row in a draw's output (all of `beta* - beta_hat` on each horizon's own rows, only the listed rows on common rows), so the summand loop is the same for both row conventions.

Review of 2026-11-29, against the code as first integrated. Every output of every public function of this header, `regression.h`'s resampled-row functions, `random/block_bootstrap.h` and the `lp/` functions it calls was compared byte for byte, at both precisions, in a build without `-ffast-math`, where equal bytes mean the same arithmetic in the same order; all were identical. In the default build the bootstrap estimates differ by up to `6.4e-15` of each series' largest entry, from where the compiler fuses multiply-adds and replaces divisions by reciprocals. `make bench-lp_bias_candidates` against the code before gave 0.95 to 1.03 in every pair, no change.

- Changed: the single 120-line bootstrap function became the workspace and the five functions above, with locals instead of pointer outputs as counters, and the row of the draw's output looked up rather than chosen by a test inside the innermost loop.
- Changed: `_lp_simulation_bias` checks each horizon's ranks in the loop that collects its views, with one exit.
- Changed: `lp_lin_regressions` and `lp_lin_with_bands` build the VAR behind `d` from the horizon-1 regression through one helper, `_lp_var_from_horizon_one` (`lp/lp.h`); `lp_nl_regressions` and `lp_nl_bootstrap_bias` share their checks through `_lp_nl_data_is_finite`, the linear functions through `_lp_lin_data_is_finite`, and `_lp_shocks` (`lp/lp_nl.h`) chooses the common-rows sample itself instead of each caller, and no longer returns a value nobody read.
- Changed: `politis_white_circular_block_length` fills its autocovariances up to the largest lag read with one counter, in place of an array of flags; `OlsBootstrap`'s solve scratch is sized for the `f` columns it holds rather than for `max(f, q)`.
- Kept: four result types, one per estimate and model, so that each holds only fields that are data for it, named like the fits' responses.
- Kept: `OlsBootstrap` computes `first_x` for every fit although only `ols_bootstrap_draw_rows` reads it; computing it there per drawn row would add `n f` operations to every row of every draw on common rows.
- Kept: `ols_replication_bias` solves through `mat_chol` rather than the file's own scaled Cholesky loops; switching would remove a second factorization path but changes its output in the last bits, and in a float32 build would move the solve from float32 to double.

## Known limitations

- `d` is held fixed, as Section 1 of the procedure takes it; the bias of `d`, and of the response through `d`, is not estimated.
- The sensitivity check of the procedure, `b_d` reported at block lengths `l - 2` to `l + 2`, is not implemented. It needs the bootstrap at a given block length, which the API does not offer: `l` is always the rule's.
- Built and tested at float64 only (`STAT_CFLAGS`), like the other `lp/` suites. The sums are accumulated in double whatever `mreal` is, but the outputs of each draw are `mreal`.
- The block length rule needs at least 8 rows at every horizon.
- With each horizon on its own rows, the bootstrap keeps one copy of the design, which every horizon's regression reads through a view of its leading rows, and one set of residuals and draw buffers per horizon. On common rows it keeps one of each.

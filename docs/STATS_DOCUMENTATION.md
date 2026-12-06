# stats.h - sample statistics

## Overview

**Installation tier:** core (see [Installation tiers](CONTRIBUTING.md#installation-tiers) in `docs/CONTRIBUTING.md`) — a general-purpose statistical tool with no model implementation in it, the analogue of `numpy`'s `mean`/`var`/`corrcoef` plus `statsmodels`' `acovf` family.

`stats.h` computes descriptive statistics of observed data: sample mean, variance, Pearson correlation, autocorrelation, per-column (vector) means, lag-k autocovariance matrices, and the HAC (Newey-West) long-run variance. It is a standalone root-level header directly above `linalg/mat.h` — the same "extend upward" move as every other layer, needing only the `Mat` type and views, no factorizations. For the matrix-valued statistics, rows are observations and columns are components, matching `dist/mv/`'s convention.

Its first concrete consumer is the test suite's independence checks on `random/random.h` and the `dist/` samplers (see Testing below), but the functions are ordinary econometrics primitives — the empirical moments any method-of-moments estimator, residual diagnostic, or Ljung-Box-style serial-correlation check starts from.

## API reference

```c
mreal stats_mean(Mat x);              /* sample mean over all elements */
mreal stats_var(Mat x);               /* population (1/n) variance over all elements */
void  stats_dcol_mean_var(Mat x, double *mean, double *var); /* every column's mean and 1/n variance, in double, two row-major passes */
void  stats_dargsort(const double *x, int n, int *order);    /* indices sorting x ascending, stable */
mreal stats_corr(Mat x, Mat y);       /* Pearson correlation, elementwise pairing */
mreal stats_autocorr(Mat x, int lag); /* vector only; lag in [1, n-2] */
int   stats_series_length(Mat series);       /* 1 x n or n x 1, either orientation */
mreal stats_series_at(Mat series, int t);    /* the same, element t */
void  stats_running_mean_var(Mat series, double *mean, double *var); /* mean and 1/n variance of x_1..x_{t+1} for every t, one pass */
typedef struct { double statistic; int lags; double p_value; } StatsLjungBox;
StatsLjungBox stats_ljung_box(Mat x, int lags);  /* vector only; 1 <= lags <= n-2 */
mreal stats_median(Mat x);            /* over all elements, on a copy */
mreal stats_quantile(Mat x, mreal p); /* over all elements, on a copy */
mreal stats_quantile_inplace(mreal *values, int n, mreal p); /* permutes values */
Mat   stats_vec_mean(Mat x);          /* n x d -> 1 x d column means */
Mat   stats_autocov(Mat x, int lag);  /* n x d -> d x d; lag 0 = covariance matrix */
Mat   stats_autocov_f32(Mat x, int lag); /* same, but float accumulation - see below */
typedef enum { STATS_HAC_BARTLETT, STATS_HAC_RECTANGULAR } StatsHACKernel;
mreal stats_hac_var(Mat x, int lag_max, StatsHACKernel kernel);  /* vector only */
double stats_hac_var_centered(const double *xc, int n, int lag_max, StatsHACKernel kernel);
Mat   stats_hac_cov(Mat x, int lag_max, StatsHACKernel kernel);  /* n x d -> d x d */
```

All functions are stride-aware and accept views (`mat_slice` output works directly). The two `Mat`-returning functions allocate; caller must `mat_free()`. `stats_dmean` also appears in the header but is the internal double-accumulating core the others share, not API.

Contracts, enforced by `assert` per the project's fail-loudly principle:

- `stats_corr` requires same-shape inputs with at least two elements, neither constant — correlation of a zero-variance series is mathematically undefined, and this project aborts rather than returning NaN.
- `stats_autocorr` requires a vector (`n x 1` or `1 x n`) and `1 <= lag <= n-2`, so at least two overlapping pairs exist.
- `stats_autocov` requires `0 <= lag < n`. A single-row sample at lag 0 returns the all-zero matrix (one observation has no scatter), not an error.
- `stats_quantile`/`stats_quantile_inplace` require `0 <= p <= 1` and at least one element.
- `stats_ljung_box` requires a vector and `1 <= lags <= n-2`, the limit `stats_autocorr` imposes at the largest lag it is asked for.
- `stats_series_length`/`stats_series_at` require a vector; a general `r x c` matrix is a contract violation rather than being silently flattened.
- `stats_hac_cov` requires at least one row and one column and `0 <= lag_max <= n-1`.
- `stats_hac_var` requires a vector and `0 <= lag_max <= n-1`. Callers who compute `lag_max` from a rule of thumb clamp it themselves; the function does not silently shrink an out-of-range argument.

## Conventions

**Double accumulation, mreal results.** All internal accumulation is in `double` regardless of the `mreal` build — the same policy as `special.h` and `random/random.h`, and for the same reason: summing 1e5+ `float` values in `float` loses digits the statistics actually need, and double accumulation makes a statistic of the same data agree across both precision builds up to the storage rounding of the inputs. `mat.h`'s `mat_mean` remains the core's `mreal` arithmetic reduction; `stats_mean` is the statistical counterpart built on this file's accumulation policy, not a competing implementation (the "do not duplicate a lower layer" pitfall is about hot kernels with one right answer; here the two contracts genuinely differ, and the test suite checks they agree to `mreal` tolerance).

**Population normalization.** Variance and autocovariance divide by the number of terms (`n`, or `n-lag` for lagged pairs), never `n-1` — NumPy's `var`/`cov` default and the convention the maximum-likelihood formulas in `dist/` correspond to. Callers wanting the unbiased variant rescale by `n/(n-1)` themselves.

**Autocorrelation definition.** `stats_autocorr(x, lag)` is the Pearson correlation of the lagged pair series `(x_i, x_{i+lag})`, each side centered by its own mean, computed over two zero-copy `mat_slice` views. It is therefore exactly bounded in `[-1, 1]` and exactly `1` on a linear ramp. The classical ACF estimator (overall mean and overall variance in the normalizer) differs by `O(lag/n)`; the two agree asymptotically, and for the independence-testing use case the distinction is far below the sampling noise.

**Autocovariance centering.** `stats_autocov` centers both sides of every lagged product by the full-sample column means (computed once over all `n` rows), then averages over the `n-lag` available row pairs: `out[a][b] = mean_i (x[i][a] - mu[a]) * (x[i+lag][b] - mu[b])`. Lag 0 is the ordinary population covariance matrix and is exactly symmetric; lag ≥ 1 is generally not symmetric, and no symmetry is imposed.

**`stats_autocov_f32`.** Same formula, same centering, same gemm-based construction as `stats_autocov`'s own `d >= STATS_AUTOCOV_GEMM_MIN_D` path — but accumulates in `float` throughout (`cblas_sgemm`, not `cblas_dgemm`), a deliberate, explicit exception to this file's "always double" policy stated above, opted into via a separate function name rather than a flag so the trade-off is visible at the call site. `stats_autocov`'s double-precision gemm path is inherently ~2-3.5x slower than the same computation in float32 (measured directly, see Benchmark results / `docs/PERFORMANCE_BACKLOG.md` item 4) — enough that it trails NumPy's own (float32) reference implementation by ~2.6-2.9x at `d` >= 32, where `stats_autocov_f32` instead beats it (~0.70-0.80x of NumPy's time). Use `stats_autocov_f32` when that speed matters more than `stats_autocov`'s double-precision guarantee, for data whose scale doesn't approach float32's own limits. Unlike `stats_autocov`, there is no small-`d` loop fallback — it always uses the gemm formulation, since it exists specifically for the large-`d` case the loop already loses at (still correct, just not specially optimized, for small `d`).

**Series orientation.** A one-dimensional series reaches this library as either a `1 x n` row or an `n x 1` column, depending on how it was loaded, and that is an accident rather than a modelling choice. `stats_series_length`/`stats_series_at` accept both, and every function here that takes a single series uses them rather than making the caller transpose. They are the accessors `inference/unit_root.h` and `inference/cointegration.h` are written against throughout.

**Running moments.** `stats_running_mean_var(series, mean, var)` writes the mean and the population variance of `x_1..x_{t+1}` to `mean[t]` and `var[t]` for every `t`, into two caller-owned arrays of `n` doubles: pandas' `expanding().mean()` and `expanding().var(ddof=0)`. `var[0]` is 0 and the last entries are the whole sample's. Both come from Welford's update, one observation at a time, `O(n)` where a two-pass variance of every prefix would be `O(n^2)`. Its relative error is bounded by `n kappa u` with `kappa = sqrt(1 + mean^2 / var)` (Chan, Golub and LeVeque 1983), larger than the two-pass formula's `n u` and smaller than the `n kappa^2 u` of the sum of squares less `n` times the squared mean. It is accumulating, so a NaN or an infinity makes every later entry NaN or infinite and none before it. Its caller is `lp/lp_nl_causal.h`, which standardises a cycle at `t` with the moments of the cycle up to `t`.

**Quantile definition.** `stats_quantile(x, p)` interpolates linearly between the two order statistics bracketing position `p*(n-1)` — NumPy's `np.quantile` default and R's type 7. It is `stats_median` with `p` free, and agrees with it exactly at `p = 0.5` for both odd and even counts. One quickselect, not two: selecting the lower order statistic already leaves every element to its right no smaller than it, so the upper one is that part's minimum in one more `O(n)` pass. `stats_quantile_inplace` is the same computation on a caller-owned buffer it is allowed to permute, for a caller asking several quantiles of one scratch array — `sd/qvarma.h`'s impulse response confidence bands, which take three quantiles per horizon per component; `stats_quantile` is the copying wrapper over it, so there is one implementation rather than two.

**Ljung-Box.** `stats_ljung_box(x, lags)` is `Q = T(T+2) sum_k rho_k^2 / (T-k)` with `rho_k` from `stats_autocorr` above, and a p-value from `dist/chi_squared.h`'s `chi_squared_sf` on `lags` degrees of freedom. No adjustment is made for estimated parameters: `lags` is a plain argument rather than something derived from a model's degrees of freedom, because the question asked is "is there autocorrelation left in the first `lags` lags", which is the same question however many parameters produced the residual, and a caller comparing specifications with different parameter counts wants the same fixed number of lags for all of them.

**HAC long-run variance.** `stats_hac_var(x, lag_max, kernel)` is the heteroskedasticity- and autocorrelation-consistent estimate

```
s = gamma_0 + 2 * sum_{k=1..lag_max} w(k) * gamma_k
gamma_k = (1/n) * sum_{t=0..n-1-k} (x_t - xbar) * (x_{t+k} - xbar)
```

with `lag_max = 0` reducing exactly to `stats_var` under either kernel. Every `gamma_k` divides by `n`, not by the `n-k` pairs that actually contribute: that is the normalization the Bartlett non-negativity guarantee below is stated for, and the one Diebold and Mariano's spectral density estimate uses. Dividing by `n-k` gives an unbiased `gamma_k` and forfeits both.

Two lag windows, because two callers want different things:

- **`STATS_HAC_BARTLETT`** — `w(k) = 1 - k/(lag_max+1)`, the Newey-West (1987) choice. Its spectral window is the non-negative Fejér kernel, so `s >= 0` for any series and any `lag_max`, at the cost of needing `lag_max` to grow with the sample for consistency, and of a downward bias at any finite `lag_max`. This is what `inference/mcs.h`'s Model Confidence Set uses: it divides thousands of bootstrap statistics by `sqrt(s)`, and a negative `s` there has no square root to take.
- **`STATS_HAC_RECTANGULAR`** — `w(k) = 1` for every included lag. Right when the series is known to be `m`-dependent and `lag_max` is that `m`, because the excluded autocovariances are then zero in population and the unit weights leave the included ones unshrunk. Its spectral window is the Dirichlet kernel, which dips below zero, so `s` is **not** guaranteed non-negative and the caller decides what a negative estimate means. This is what `inference/mcs.h`'s `dm_test` uses at `lag_max = h-1`, following Diebold and Mariano (1995) directly — see `docs/MCS_DOCUMENTATION.md`.

`stats_hac_var_centered` returns a negative rectangular-window estimate as computed rather than clamping it; clamping is a decision about the test being run, not about the estimator.

The **long-run variance** is what this returns; the variance of the *sample mean* of the same series is that value divided by `n`. The division is left to the caller, since the long-run variance is the object with a standard name and the caller knows which of the two they want — `inference/mcs.h`'s t-statistics and `dm_test` are the current callers, and both want the second.

`stats_hac_var_centered` is the same computation over a plain, already-centered `double` buffer. It is the one function in this file that does not take a `Mat`, and the reason is that `inference/mcs.h`'s bootstrap evaluates it once per resampled series per replication — thousands of times per round on scratch it already owns — and this project does not allocate inside a hot loop. `stats_hac_var` is the `Mat` entry point everyone else uses, and is implemented on top of it. Passing an uncentered buffer makes `gamma_0` a raw second moment rather than a variance; that is a contract, not something the function checks.

**HAC long-run covariance matrix.** `stats_hac_cov(x, lag_max, kernel)` is the matrix form of `stats_hac_var`, for an `n x d` sample whose rows are observations:

```
S = Gamma_0 + sum_{k=1..lag_max} w(k) * (Gamma_k + Gamma_k^T)
Gamma_k = (1/n) * sum_{t=0..n-1-k} (x_{t+k} - xbar) (x_t - xbar)^T
```

with the same windows, the same centering and the same divisor `n` at every lag, so a one-column `x` gives exactly `stats_hac_var`'s value and `lag_max = 0` gives the population covariance matrix, `stats_autocov(x, 0)`. `S` is symmetric by construction. Under the Bartlett window it is positive semi-definite for any sample; under the rectangular window it need not be, and it is returned as computed. It is what `regression.h`'s HAC coefficient covariance uses; see `docs/REGRESSION_DOCUMENTATION.md`.

It is computed without a product per lag. The weighted sum of the lagged products is `xc^T B xc / n`, with `xc` the centered sample and `B` the `n x n` banded Toeplitz matrix whose entry `(s, t)` is `w(|s - t|)` for `|s - t| <= lag_max`. `B xc` is built one lag at a time, each lag two updates of the contiguous centered buffer shifted by `k` rows in each direction, which is `O(n d lag_max)`. One `cblas_dgemm` then gives `xc^T (B xc)`. The product is symmetric in exact arithmetic, and its rounding asymmetry is removed by averaging it with its transpose. Accumulation is in double whatever the `mreal` build, as for `stats_autocov`.

## Testing

`tests/correctness/test_stats.c` checks hand-computed known values (mean/variance of `[1,2,3,4]`; `corr = 1/2` on a 3-point example worked by hand; a linear ramp's autocorrelation exactly 1 at every lag and an alternating series' exactly −1; a 2×2 sample's lag-0 and lag-1 autocovariance matrices fully by hand); invariants (`corr(x,x) = 1`, shift/scale invariance of correlation, lag-0 autocovariance symmetric with the column variances on its diagonal, `d=1` autocovariance collapsing to `stats_var`, agreement with `mat_mean` to `mreal` tolerance, row-vector/column-vector autocorrelation agreement); every function through a non-contiguous view against its contiguous twin; adversarial inputs (magnitudes at `1e6`/`1e-6`, a near-constant series, single-element variance, the minimum-legal `lag = n-2`, a single-row sample); and 200 fixed-seed randomized runs comparing every function against independent double reference implementations written from the definitions over plain buffers, always through a strided interior view so the strided path is what's exercised. `STRESS=1` raises that to 400 runs at larger sizes.

`stats_dcol_mean_var` is checked on a 3 x 2 matrix worked by hand. A 33 x 8 strided view of a 37 x 11 parent is then checked three ways: against its contiguous copy bit for bit, against the double references column by column (relative tolerance `1e-12`), and against `stats_dmean` and `stats_var` on each column slice. The view includes a column of eighths around 4096, whose spread must survive the large mean, and a constant column. A single row (every variance exactly 0) and a single strided column are checked too. On 500 x 60 normal draws, the means equal `stats_dmean` on each column slice bit for bit and the variances equal a strictly in-order sum of squared deviations bit for bit; `stats_var` on the same slices, which reorders its sum under `-ffast-math`, is within `2e-15` relative in the double build.

`stats_running_mean_var` is checked on `[1, 2, 3, 4]` by hand (means 1, 1.5, 2, 2.5; variances 0, 1/4, 2/3, 5/4), on one observation, and on 50 equal values, where every variance must be exactly 0. A strided column of a 60 x 5 parent and the same numbers as a row give a contiguous copy's results bit for bit, and the last entries agree with `stats_dcol_mean_var` (`1e-14` relative for the mean, `1e-13` for the variance). On 400 observations at a level of 1e4 with normal deviations of standard deviation 1 (`rng_new(77, 0)`), every prefix is compared with a two-pass computation in long double: the variance must be within the `n kappa u` bound above. Measured, as the largest relative error: 4.3e-11 in the float64 build, 0.41 of the bound, and 1.6e-12 in float32, 0.13 of it; the sum of squares formula on the same data, 2.8e-5 and 4.6e-7. A NaN at position 21 must leave positions 1 to 20 finite and every later one NaN.

`stats_dargsort` sorts by insertion below `STATS_DARGSORT_INSERTION_MAX` elements (96) and by a radix sort of the bits of each double above. It is checked against `qsort` over (value, index) pairs, which breaks ties by index. The check runs at 0, 1, 2, 3 elements, either side of the switch, and up to 50000 elements, on six kinds of array: spread values, heavy ties, `-0.0` beside `0.0` and subnormals (which tie with zero, as a `-ffast-math` build compares them), magnitudes from `1e-300` to `1e300`, all-equal arrays, and arrays differing only in their lowest byte. `make bench-dargsort_threshold` writes `out/dargsort_threshold_report.txt`, timing both paths and `qsort` on the same arrays. Measured 2026-10-13:
- **Where the switch sits.** On means near one the radix sort is faster from 80 elements; on values spread over `[-1000, 1000]`, from 96 to 112.
- **Against `qsort`.** At 50000 elements the radix sort takes 1.06 ms and `qsort` 6.67 ms.

`stats_hac_var` is checked against hand-computed Bartlett values on `[1,2,3,4]` at `lag_max = 0,1,2` (worked out term by term from the definition: `1.25`, `1.5625`, `1.25 + (4/3)(0.3125) - 0.25`) and the matching rectangular values (`1.875`, `1.125`), against `stats_var` at `lag_max = 0` where both kernels must also agree with each other, and for row-vector/column-vector agreement; invariants (a constant series gives 0 at every lag, shift invariance, scaling by `c^2`, and — the property the estimator exists for — an AR(1) with `rho = 0.7` over 4000 observations giving a lag-12 estimate more than 1.5x its own sample variance while `rho = -0.7` gives less than 0.7x, both landing within a 0.6-1.4x band of the theoretical `1/(1-rho)^2`); strided column and row views against contiguous copies; adversarial inputs (a single observation, the two-observation minimum, an exactly alternating series where every odd autocovariance is maximally negative, on which Bartlett must stay non-negative at all 64 legal lags while the rectangular estimate must actually go negative — hand-computed as exactly `-0.96875` at `lag_max = 1` for `n = 64`, the case `dm_test`'s `DM_NEGATIVE_VARIANCE` path exists for; and magnitudes at `1e6`/`1e-6`); and 300 fixed-seed randomized runs through a strided interior view against an independent double reference written from the definition, alternating between the two kernels run to run, each run also cross-checking `stats_hac_var_centered` against `stats_hac_var` on the same data. `STRESS=1` raises that to 600 runs at `n` up to 400.

`stats_autocov`'s gemm path (`d >= STATS_AUTOCOV_GEMM_MIN_D`) gets its own dedicated coverage beyond the general fuzzer above, which never reaches `d >= 16`: known values, a strided view, and randomized runs against the same independent double reference at `d` at/just above/well above the threshold, plus a same-seed pass at `n=50,000` under `STRESS=1` (the sizes the benchmark itself uses). A dedicated instrumentation-based test (`test_autocov_gemm_single_centering_pass`, gated behind `STATS_TEST_INSTRUMENT`) checks that the gemm path centers the input exactly once (`n*d` writes), guarding against a real, if short-lived, performance defect found during development (see `docs/PERFORMANCE_BACKLOG.md` item 4) where an early version centered two overlapping buffers separately - never a wrong-output bug (both versions gave identical results), so only a check on the algorithm's actual work, not its output, could catch it. `stats_autocov_f32` gets the same known-value/view/randomized coverage, but the randomized comparison against the double reference uses a looser, combined absolute+relative tolerance appropriate for float32 accumulation (`1e-3` both) instead of this file's usual `1e-5f` - the larger discrepancy there is the accepted precision cost of that function, not a bug.

`stats_hac_cov` has its own file, `tests/correctness/hac_covariance_correctness.c`, in `make test`, passing in both precisions:

- **Known values:**
  - `lag_max = 0` against `stats_autocov(x, 0)`;
  - one column against `stats_hac_var` at every seventh lag and both windows;
  - a two-column series worked by hand at lag 1, `S = [1.5625 1.5625; 1.5625 3.25]`.
- **Invariants:**
  - exact symmetry;
  - Bartlett positive semi-definite (smallest eigenvalue above `-64 u` times the largest entry) at lags 0 to 20;
  - an alternating series, positive semi-definite under Bartlett at all 64 lags, while its rectangular estimate is `-0.96875` in that column at lag 1 and not positive semi-definite;
  - shift invariance, scaling column `j` by `c_j` scaling entry `(a, b)` by `c_a c_b`, and a column permutation permuting `S`.
- **Views and adversarial inputs:**
  - a strided view against its copy, bit for bit;
  - one observation (zero);
  - a constant column (a zero row and column);
  - `lag_max = n - 1`;
  - magnitudes of `1e6` and `1e-6`.
- **A long double reference from the definition,** on 200 fixed-seed samples (2000 under `STRESS=1`) from `rng_new(47, r)`:
  - `d` from 1 to 6, `n` from 2 to 300, `lag_max` anywhere in `[0, n - 1]`, both windows;
  - in every third sample one column nearly equal to another.

  The tolerance is `(8 u + 64 n (lag_max + 1) u_double) sqrt(Gamma_0(a, a) Gamma_0(b, b)) (1 + 2 lag_max)`, a bound on the sum of the absolute terms: a scale read off `S` itself does not work for the rectangular window, whose diagonal can cancel to nearly zero, and the first version of the test failed on exactly that.

Mutations run against it:

| mutation | failing checks |
|---|---|
| each lag added in one direction only | 224 |
| divisor `n - 1` | 230 |
| the Bartlett weight of `lag_max + 1` | 131 |
| the shifted update one entry off | 154 |

`stats_quantile` is checked against hand-computed interpolations on `1..5` where every order statistic is its own rank; against `stats_median` at `p = 0.5` for both odd and even counts; on a strided column view of a wider matrix; on the degenerate samples (one element, every element equal); on the invariant that the copying form does not disturb its input; and against a full-sort reference over 200 fixed-seed random samples of length 1 to 60 at 21 probabilities each, drawn from a small integer alphabet so ties are common — a selection that mishandles equal keys goes wrong there and never would on uniform noise. `stats_quantile_inplace` is checked against the same reference on the same data.

`test_selection_long_runs` checks `stats_median` and `stats_quantile` against the full-sort references on 120 samples of up to 3,000 elements from 1 to 4 distinct values, in random, ascending and descending order, some with a single value below or above every run so the run is not the sample's minimum. Those are the inputs on which the selection's equal-pivot step runs: the middle index inside a long run, and a pivot equal to the one before it.

`stats_ljung_box` is checked against an independently written reference that computes `Q` from the definition over a plain buffer with its own autocorrelation, at every lag from 1 to 12 on an AR(1) series; on the identity that its p-value is exactly `chi_squared_sf(statistic, lags)`; on row, column and strided-view forms of the same series giving the same statistic; on an AR(1) at `rho = 0.6` over 300 periods being rejected outright; and on 40 white-noise draws at `n = 400` being rejected at the 5 per cent level no more than 8 times, a count rather than a single draw since one unlucky series proves nothing either way.

The statistics' detection power was verified by mutation when they were introduced (as test-local helpers, before being promoted here): an AR(1)-filtered stream with `rho = 0.05` and a Student t stream with a mixing chi-square shared across draws both fail the independence tolerances that iid streams pass — see `docs/RANDOM_DOCUMENTATION.md`'s Testing section, where those independence tests are described.

## Benchmark results

`tests/performance/bench_stats.py` (wrappers in `bench_stats.c`) vs NumPy, float32 data. Scalar statistics on long vectors are well ahead: `stats_mean` at ~0.5x of `np.mean`'s time, `stats_var` at ~0.1-0.3x of `np.var` (both compared against NumPy called with `dtype=np.float64`, i.e. double accumulation on both sides), `stats_autocorr`/`stats_corr` both at ~0.03-0.05x of the `np.corrcoef` route (which allocates a 2x2 matrix pipeline per call). The lag-k autocovariance comparison against NumPy's gemm formulation (`centered X0.T @ X1 / (n-k)`) directly answers this file's design question: the hand-rolled `O(n d^2)` loop wins below d~8 (0.3-0.7x of NumPy's time), crosses over around d~16-32 (2.8x slower at d=32), and loses badly at d=128 (9x) - see the limitation below for the gemm fix, and note that unlike the scalar statistics above, this comparison is NOT double-vs-double: NumPy's `x.mean(axis=0)`/`xc.T @ xc` here stay in float32 throughout (no `dtype=np.float64` requested), while `stats_autocov` deliberately accumulates in double per this file's own policy - a real, permanent, ~2-2.5x cost this file accepts for numerical robustness, not something the gemm fix below removes. `stats_autocov_f32` is measured in the same benchmark run, back-to-back with `stats_autocov` and NumPy on identical data: at n=200,000/d=32 it runs at 0.70x of NumPy's time (vs. `stats_autocov`'s 2.73x slower in the same run) and at n=50,000/d=128 at 0.80x (vs. 2.66x slower) - genuinely beating NumPy's own float32 reference, since the two are now doing the same precision of arithmetic and `stats_autocov_f32` pays no Python/array-temporary overhead on top of it.

`stats_hac_cov` against the same computation with one `cblas_dgemm` per lag, the two builds alternated three times in each order, float64, 16 threads, a Gaussian sample from `rng_new(4, 0)`, best of 5 batches of at least 20 ms. Time with the banded product over the time with a product per lag, the two orders:

| `n x d`, lag | per lag | banded | ratio |
|---|---|---|---|
| 200 x 21, 4 | 35.6 us | 14.7 us | 0.41, 0.41 |
| 200 x 21, 15 | 107 us | 28.2 us | 0.26, 0.26 |
| 200 x 41, 15 | 277 us | 58.7 us | 0.21, 0.21 |
| 1000 x 21, 4 | 176 us | 161 us | 0.92, 0.91 |
| 1000 x 21, 15 | 541 us | 231 us | 0.43, 0.43 |
| 10000 x 5, 15 | 906 us | 664 us | 0.73, 0.74 |
| 500 x 1, 10 | 13.9 us | 4.2 us | 0.30, 0.30 |
| 2000 x 3, 50 | 593 us | 111 us | 0.19, 0.19 |

A first banded version walked the band row by row, `2 lag_max + 1` short updates of `d` entries per row. It won at 21 and 41 columns but lost at few columns, 1.55 times slower at `10000 x 5` and 1.8 at one column, because a loop of `d` entries does not vectorise when `d` is small. The version kept makes each lag two long contiguous updates instead.

The prediction-quality metric family (added in the two most recent commits, previously untimed) is measured at n=100k/1M/10M against straightforward NumPy formulas: `stats_mae`/`stats_mse`/`stats_rmse`/`stats_r2`/`stats_huber_loss` are all comfortably ahead (0.04-0.30x of NumPy), `stats_mape` fastest of all (~0.02-0.06x), `stats_rmsle` closer to parity (0.3-0.9x, the extra `log()` per element per side narrows the gap). `stats_rank`/`stats_spearman` (vs `scipy.stats.rankdata`, average-tie method) are roughly at parity to slightly ahead (0.5-1.1x). `stats_median`/`stats_medae` used to be the one clear loss here - both `qsort`-based full sorts, 8-16x *slower* than NumPy's/SciPy's partition-based (introselect) median, an `O(n log n)` vs. `O(n)` gap. `stats_median` now selects the middle element(s) via quickselect (median-of-three pivot, no full sort) instead of `qsort`ing the whole array; `stats_medae` calls `stats_median` internally so it inherits the fix for free. Re-measured via `bench_stats.py` itself at n=100,000/1,000,000/10,000,000: `stats_median` runs at 0.88x/1.06x/0.71x `np.median`'s time (ahead at the small and large ends, essentially tied at 1M) and `stats_medae` at 0.92x/1.00x/0.93x - both a full reversal from 8-16x behind, with `max err` exactly `0` at every size (confirming the selection is exact, not just close). `stats_rank` is unaffected (correctly - see the limitation below for why a partition-based approach doesn't apply there).

## Known limitations and future work

- No weighted variants, no NaN-skipping variants — callers with missing data clean it first (`frame/` is the layer for that), and `mat_all_finite` (`linalg/mat.h`) is the check. What a `NaN` does on the way through this file is fixed by rule rather than by function: the accumulating functions let it reach the answer, and everything that sorts or produces a verdict asserts instead - the verdict half covering `inference/unit_root.h`, `inference/cointegration.h` and `inference/mcs.h` as well as this file. The reasoning and the full table are in `docs/FRAME_DOCUMENTATION.md`'s note on missing values; `tests/integration/join_missing_values.c` holds it in place. The short version is that a sort cannot carry a `NaN` — every comparison against one is false, so the partition is not an ordering — and before the guard `stats_median` returned 59.5 on a sample whose complete-case median was 49.5, with nothing in the return value to say so.

  What the guards cost, the same source built with and without `NDEBUG`, 41 rounds of a Gaussian sample, float64, `-O3 -march=native -ffast-math`, `OPENBLAS_NUM_THREADS=1` (best and median-of-rounds agreed within 3%):

  | n | `stats_median` guarded | unguarded | overhead |
  |---|---|---|---|
  | 200 | 0.486 us | 0.373 us | +30% |
  | 2,000 | 20.08 us | 18.70 us | +7% |
  | 20,000 | 155.8 us | 149.8 us | +4% |
  | 200,000 | 1497 us | 1418 us | +6% |

  The fixed part of the check dominates at n=200 and the selection dominates above it. `stats_median` and `stats_quantile` fold the test into the copy loop they already run rather than making a second pass over the scratch buffer, which is worth 17% at n=2,000 and 38% at n=100,000 over copy-then-scan. `adf`, `kpss` and the other verdict-returning functions absorb their check entirely — it measured within noise of zero against the regression each of them runs (27.6 us against 28.3 us at n=200, 1382 against 1395 at n=2,000). `stats_quantile_inplace` deliberately does not check, so a caller taking several quantiles of one buffer pays once rather than once per quantile; `sd/qvarma.h`'s impulse bands are that caller.
- `stats_autocov` used a hand-rolled `O((n-lag) * d^2)` loop for every `d`; the loop wins below d~8 but lost ~3x at d=32, ~9x at d=128 (see Benchmark results). **Fixed**: for `d >= STATS_AUTOCOV_GEMM_MIN_D` (16), it now centers the full `n x d` sample once into a double buffer and calls `cblas_dgemm` directly on two offset views into that one buffer (rows `0..n-lag-1` and rows `lag..n-1` - they overlap for all but `lag` rows, so centering them separately, as a first attempt at this fix did, roughly doubles the centering cost for nothing; NumPy's own `xc[:n-lag]`/`xc[lag:]` are views into one centered array for the same reason). `cblas_dgemm` (not `MBLAS(gemm)`) is called explicitly so this keeps the file's "double accumulation regardless of the mreal build" policy exactly as the loop did. Re-measured via `bench_stats.py`: 200,000x32 now runs at 2.96x slower (down from 3.28x), 50,000x128 at 2.61x slower (down from 11.03x). The remaining gap is not a bug: NumPy's own autocovariance benchmark here computes entirely in float32 (no `dtype=np.float64` requested), while `stats_autocov` accumulates in double throughout - confirmed directly with an isolated profiling harness that NumPy's own single-threaded float32 gemm path takes about half the time of an equivalent double-precision centering-plus-`dgemm` path on the same data, which is the real, permanent, and deliberate cost of this file's precision policy, not something a faster implementation could remove.
- `stats_median` (and `stats_medae`, built on it) used to be 8-16x slower than NumPy's/SciPy's partition-based (`O(n)`) median via a full `qsort` (`O(n log n)`) - now fixed with a quickselect (see Benchmark results): median-of-three pivot rather than a random one, deliberately, so the algorithm stays free of libc's global `rand()` state (the same reason this project has its own `random/random.h` instead of relying on it elsewhere). `stats_rank` is a genuinely different problem - it needs every element's rank, not just a middle one or two, so a full sort is actually required there; it was already at parity with `scipy.stats.rankdata` (0.5-1.1x) and is unaffected by this change.
- `stats_quickselect`, the selection behind `stats_median`, `stats_quantile`, `stats_quantile_inplace` and `stats_medae`, used to be quadratic in the length of a run of equal values containing the middle index: 2,024 s for the median of 2,000,000 equal values against 30 ms for 2,000,000 distinct ones in the same run, 4 threads, float32. **Fixed** by the equal-pivot step of pdqsort (`stats_gather_equal`): after moving right past a pivot, a next pivot equal to it gathers the run in one pass. Measured on the shipped build in one run (run 7 of the file below): that median went from 2,024 s to 13.2 ms, distinct values in random order are within noise, and input already sorted is slower, 7% to 18% descending and up to 11% ascending, a cost accepted for removing the collapse. Two alternatives were measured and not shipped: a three-way partition on every pass (up to 36% slower on distinct values in random order) and the shipped step without a branch on the comparison (about twice as fast on distinct values in random order, 7% to 29% slower on input sorted ascending). Every version, run and table is in `docs/STATS_PERFORMANCE_DOCUMENTATION.md`; combining the branch-free version's gain with the shipped one's behaviour on sorted input is item 23 of `docs/PERFORMANCE_BACKLOG.md`.
- `stats_hac_var` and `stats_hac_cov` support the Bartlett and rectangular windows only. Parzen and quadratic-spectral are each a different weight sequence over the same autocovariances (`stats_hac_weight` is the one place to add one), added when something concretely needs them.
- `stats_hac_var` has no automatic bandwidth selection (`lag_max` is always the caller's). The usual rules of thumb (`floor(4*(n/100)^(2/9))`, or Andrews' data-driven bandwidth) belong here when a caller needs one rather than having its own reason for a specific lag — `inference/mcs.h` ties the lag to its block length instead.
- `stats_hac_var` is `O(n * lag_max)` by direct summation. An FFT-based autocovariance would be `O(n log n)` and independent of `lag_max`, which the reference Python implementation this was translated from does use; at the lags a block bootstrap implies (single digits) the direct loop is the faster of the two, and there is no FFT in this project to reach for anyway.
- No higher-order sample moments (skewness, kurtosis) yet — each is a few lines on this file's accumulation pattern, added when something concretely needs them (the RNG tests currently compute raw moments inline where needed).
- No cross-covariance of two different matrix samples (`stats_autocov` is one sample against its own lagged self) — add `stats_cross_cov(Mat x, Mat y, int lag)` when a concrete consumer appears.

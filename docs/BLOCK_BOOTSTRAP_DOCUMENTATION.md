# random/block_bootstrap.h - the circular block bootstrap and its block length

## Overview

**Installation tier:** core (see [Installation tiers](CONTRIBUTING.md#installation-tiers) in `docs/CONTRIBUTING.md`). A resampling scheme and a rule for its one parameter, with no model in either, the analogue of `arch.bootstrap.CircularBlockBootstrap` and `arch.bootstrap.optimal_block_length`.

`random/block_bootstrap.h` draws the indices of one circular block bootstrap sample of a dependent series, and chooses the block length by the rule of Politis and White. It lives in `random/` beside `random/random.h`, whose `rng_below` draws the block starts, and `random/lhs.h`: like a Latin hypercube it is a sampling scheme over indices whose draws are dependent by construction, not a probability law of a random vector, so it is not a `dist/` file. It sits above `stats.h`, through which it reads a series in either orientation. `lp/lp_bias.h` is its caller.

References:

- D. N. Politis and J. P. Romano, "A circular block-resampling procedure for stationary data", in R. LePage and L. Billard (eds.), *Exploring the Limits of Bootstrap*, Wiley, 1992, 263-270, for the draw.
- D. N. Politis and H. White, "Automatic block-length selection for the dependent bootstrap", *Econometric Reviews* 23(1), 2004, 53-70, Section 3.3, eq. (14), for the block length.
- A. Patton, D. N. Politis and H. White, "Correction to Automatic block-length selection for the dependent bootstrap", *Econometric Reviews* 28(4), 2009, 372-375, which changes the stationary bootstrap's constant only.
- S. N. Lahiri, *Resampling Methods for Dependent Data*, Springer, 2003, Section 4.3, eq. (4.21), for why the circular scheme centres at the original estimate.

## API reference

```c
void circular_block_bootstrap_rows(Rng *rng, int n, int block_length, int *rows);
int politis_white_circular_block_length(Mat z, int max_length);
```

`circular_block_bootstrap_rows` writes the `n` item indices of one draw into `rows`, with block length `l = block_length`, which must lie in `[1, n]`. The items are wrapped on a circle, item 0 following item `n - 1`; `ceil(n / l)` block starts are drawn independently and uniformly from `0..n-1`; the block starting at `I` is `I, I + 1, ..., I + l - 1` modulo `n`; the blocks are concatenated and the first `n` indices kept. It draws `ceil(n / l)` numbers from `rng` and allocates nothing.

Every kept position holds an item drawn uniformly from the circle, so each item appears once per draw on average. In matrix form, with `W` the diagonal matrix of how many times a draw takes each item and `E*` the expectation over draws given the data, `E*[W] = I`. This is what centres the bootstrap of an estimator at the estimate on the original items. The moving block bootstrap, which does not wrap, draws the first and last `l - 1` items less often than the others and lacks the property.

`politis_white_circular_block_length` returns the block length the rule chooses for the series `z` of `N` points, `N x 1` or `1 x N`, possibly a strided view. For `Z_1..Z_N` with mean `Z_bar`:

1. `R(k) = (1/N) sum_{t=1}^{N-|k|} (Z_t - Z_bar)(Z_{t+|k|} - Z_bar)`, `rho(k) = R(k) / R(0)`.
2. `q` is the smallest positive integer with `|rho(q + j)| < 2 sqrt(log10(N) / N)` for `j = 1..K_N`, `K_N = max(5, ceil(sqrt(log10 N)))`. Politis and White's footnote c (p. 59) gives `max(5, sqrt(log10 N))`; `K_N` counts lags, so it is rounded up. When no `q` with `q + K_N <= N - 1` qualifies, `q = N - 1 - K_N`.
3. `kappa = min(2 q, N - 1)`, and the flat-top window `lambda(t) = 1` for `|t| <= 1/2`, `2 (1 - |t|)` for `1/2 < |t| <= 1`, 0 beyond.
4. `g0 = sum_{k=-kappa}^{kappa} lambda(k / kappa) R(k)`, the flat-top estimate of the long-run variance (`2 pi` times the spectral density at frequency zero), and `G = sum_{k=-kappa}^{kappa} lambda(k / kappa) |k| R(k)`.
5. `D_CB = (4/3) g0^2`.
6. `l = round((2 G^2 / D_CB)^(1/3) N^(1/3))`, a half rounded up, then 1 below 1 and `max_length` above it; `D_CB = 0` gives `max_length`.

It returns 0 for a series with no variance, `R(0) = 0`, for which the rule is undefined. `N > K_N + 2`, 8 points for any `N` below `10^25`, is required, and a NaN or an infinity in `z` is a contract violation. The series is centred once and `R(k)` is computed only for the lags the rule reads, so a series with short memory costs a few times `N` operations rather than `N^2`; the reference in the test, which computes every `R(k)`, is the `N^2` version.

The rule is derived for the variance of a scalar sample mean, where `l` of order `N^(1/3)` is optimal; for other statistics it gives the right order but not the right constant. A series whose autocorrelations alternate in sign at every lag, such as `+1, -1, +1, ...`, has a spectral density near zero at frequency zero, `g0` near 0, and the rule returns `max_length`.

## Testing

`tests/correctness/block_bootstrap_correctness.c`, both precisions, measured:

- On 500 Gaussian AR(1) series of 379 points with coefficient `rho` drawn uniformly from `[-0.5, 0.95]` (`rng_new(20261202, i)` for series `i`; 2000 series under `STRESS=1`), the block length equals that of a second implementation, written in the test, which computes every autocovariance up front. Lengths ranged from 1 to 74.
- On an AR(1) with `rho = 0.5` and `N = 100,000` (`rng_new(20261202, 1000)`) the rule gives 65. Its population counterpart, step 6 with `G` and `g0` replaced by their values for an AR(1), is `6^(1/3) (rho / (1 - rho^2))^(2/3) N^(1/3) = 64.4`. Pass: within 15 per cent.
- Multiplying a series by `2^60` or `2^-60`, which is exact in floating point, leaves the length unchanged on 20 series; a strided column view and a `1 x N` row give the length of the contiguous column.
- A constant series gives 0; the shortest accepted series, 8 points, gives the reference's length; an alternating series gives 379, `max_length`; one spike in zeros gives 1; `max_length` 3 and 1 clamp a series with `rho = 0.95`.
- The draw at `n = 379`: every index in `[0, n)`, consecutive modulo `n` within each block, and over 20,000 draws every index's mean count within 5 standard errors of 1, at `l = 6` (largest gap 0.0196, bound 0.0356) and at `l = 1` (0.0262, bound 0.0354). `n = 1` gives index 0; `l = n` gives a rotation of `0..n-1` on 50 draws.

## Known limitations

- Only the circular block bootstrap. The stationary bootstrap, whose block lengths are geometric, also has `E*[W] = I` and would need its own draw and the constant `D_SB = 2 g0^2`.
- One series at a time. Combining the lengths of many series is the caller's decision; `lp/lp_bias.h` takes their median.
- The block length is not tested against another package's implementation, only against the rule written out a second time and against its population counterpart.

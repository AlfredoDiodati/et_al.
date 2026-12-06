# special.h - scalar special functions

## Overview

**Installation tier:** core (see [Installation tiers](CONTRIBUTING.md#installation-tiers) in `docs/CONTRIBUTING.md`) — a general-purpose math utility, usable independently of any distribution or model, the analogue of `scipy.special`.

`special.h` holds scalar special functions: general math tools that are not linear algebra (so they don't belong in `linalg/`) and not tied to any one distribution (so they don't belong in a `dist/` file). It is a standalone root-level header like `json.h` — it includes only `<assert.h>` and `<math.h>`, with no dependency on `linalg/mat.h` — and follows the root-header naming pattern (`<noun>.h`, functions prefixed `special_`). It currently contains seven entry points: digamma, added because `dist/student.h`/`dist/mv/student.h` needed it for their `_dlogpdf_nu` scores; `special_lgamma_diff` and `special_digamma_diff`, the two *differences* those same distributions need at a light tail, added when the plain subtractions they replace were found to return no correct digits at a `nu` a fit actually reaches; `special_log1p`; `special_log1p_sum`, a running sum of `log1p` terms with one logarithm per block, added for the per-period kernel of the Student-t filters in `sd/score_driven_location.h` and `sd/qvarma.h`; and the regularized incomplete gamma function `P` and its complement `Q`, which `dist/chi_squared.h`'s tail is built on. The standard normal CDF and the chi-squared tail lived here too and are now `dist/gauss.h`'s `gauss_standard_cdf` and `dist/chi_squared.h`'s `chi_squared_sf`: a function that is one distribution's CDF or tail belongs with that distribution, and this file keeps the general functions those are built from. Future special functions (trigamma, incomplete beta, ...) belong here when something concretely needs them, not before.

## Differences, not terms

Two of the entry points here return a *difference* of special functions rather than a special function, and that is the point of them rather than a convenience.

`log Gamma(x)` grows like `x log x`. A Student-t log-normalization needs `lgamma((nu+d)/2) - lgamma(nu/2)`, which is of size `(d/2) log(nu)` — so at `nu = 1e14, d = 5` the two operands are about `5e15` and the answer is about `82`. A double carries roughly sixteen digits, so the answer is smaller than the last bit of either operand. Measured: `lgamma(x+1) - lgamma(x)` at `x = 5e14` returns exactly `34.0` where `log(x)` is `33.8456292144`, and it has already lost nine digits by `x = 1.5e6`. The same holds one derivative up: `psi(x+a) - psi(x)` is about `a/x` while each term is about `log(x)`, so at `x = 1e14` the subtraction returns `2.13e-14` where the answer is `2.50e-14`, and `special_digamma`'s own series is truncated at a first omitted term of ~1e-11, larger than the whole difference well before that.

Evaluating in double is necessary and not sufficient. `special_lgamma_diff` and `special_digamma_diff` restructure the arithmetic so the two terms are never formed: see their API entries below. This was found through `sd/qvarma.h`, whose fits reached `nu` above `1e10` on real data and reported log-likelihoods of `8.6e37`.

## Double precision by design

Everything in this file is **double-in/double-out regardless of the library's `mreal` build** — the same deliberate exception to the `MEXP`/`MLOG` macro discipline as `dist/student.h`'s double `lgamma`, made for the same reason: special functions of this kind exist to be combined into differences that nearly cancel. The motivating case is the digamma difference in a t score with respect to `nu`, `psi((nu+1)/2) - psi(nu/2)`, where each term is `~log(nu)` but the difference is `~1/nu`: at `nu = 1e6` a float evaluation of the two terms (each ~7, float eps ~6e-8 relative) leaves the `1e-6`-sized difference with no correct digits at all. The macro discipline exists to keep files correct under both precision builds; double unconditionally is correct under both. Callers combine in double and cast the final result to `mreal` — see `student_dlognorm_dnu`/`mvstudent_dlognorm_dnu` for the pattern.

## API reference

```c
double special_digamma(double x)                /* psi(x) = d/dx log(Gamma(x)), x > 0 */
double special_lgamma_diff(double x, double a)  /* log Gamma(x+a) - log Gamma(x), x > 0, a >= 0 */
double special_digamma_diff(double x, double a) /* psi(x+a) - psi(x), x > 0, a >= 0 */
double special_log1p(double x)                  /* log(1 + x), x > -1 */
SpecialLog1pSum special_log1p_sum_new(void)     /* an empty sum of log1p terms */
void   special_log1p_sum_add(SpecialLog1pSum *a, double x)   /* add log1p(x), x >= 0 */
double special_log1p_sum_total(const SpecialLog1pSum *a)     /* the sum so far */
double special_gammainc_p(double a, double x)   /* P(a,x), regularized lower incomplete gamma */
double special_gammainc_q(double a, double x)   /* Q(a,x) = 1 - P(a,x) */
```

### `special_digamma`

The digamma function, the logarithmic derivative of the gamma function — the missing piece the C standard library doesn't provide (`lgamma` exists in libm; its derivative does not). `x <= 0` is a contract violation (`assert`), the usual convention: the reflection formula for negative arguments is deferred until something concrete needs it.

Implementation is the standard two-step evaluation:

1. **Upward recurrence** `psi(x) = psi(x+1) - 1/x` pushes the argument up to `x >= 6` (at most 6 iterations — there is no accuracy/speed cliff to tune).
2. **Asymptotic series** there:
   `psi(x) ~ log(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - 1/(252x^6) + 1/(240x^8) - 1/(132x^10)`
   (the Bernoulli-number series), evaluated as a nested polynomial in `1/x^2`. Truncated at the `x^-10` term, the first omitted term at the `x = 6` threshold is ~1e-11 — below what any caller of a score function can observe.

### `special_lgamma_diff`

`log Gamma(x + a) - log Gamma(x)`, for `x > 0` and `a >= 0`, computed without forming either term. Out-of-domain arguments return NaN rather than aborting — the `special_gammainc_p` convention rather than the `special_digamma` one, because this is reached from a log-density whose `nu` an optimizer supplies and probes, and `dist/student.h`'s contract is that a `nu` of zero yields NaN and no crash.

Same two-step shape as `special_digamma`:

1. **Upward recurrence** `D(x, a) = D(x+1, a) - log1p(a/x)` pushes `x` to `SPECIAL_ASYMPTOTIC_FLOOR` (32). The step is a `log1p`, not a difference of two logs.
2. **Stirling's series** there, with the leading part written as

   `(x - 1/2) log1p(a/x) + a log(x + a) - a`

   rather than the algebraically identical `(y - 1/2) log y - (x - 1/2) log x - a`, which subtracts two quantities of size `x log x` to reach one of size `a log x`. The Bernoulli corrections are differences of reciprocal powers, each taken through `_special_reciprocal_power_difference` — `yi^n - xi^n` factored as `(yi - xi) * sum_j yi^j xi^(n-1-j)`, with `yi - xi` supplied exactly as `-a/(x(x+a))`, since for `a` small beside `x` the two reciprocals are the same double and their difference is zero while the true value is not.

At the floor of 32 the first omitted Stirling term is under 1e-16 relative, and the recurrence runs at most 32 times.

### `special_digamma_diff`

`psi(x + a) - psi(x)`, the `x`-derivative of `special_lgamma_diff`, for `x > 0` and `a >= 0`; NaN outside that domain for the same reason. Recurrence `psi_diff(x, a) = psi_diff(x+1, a) + a/(x(x+a))` — the shifted form of `psi(x) = psi(x+1) - 1/x`, written so the two reciprocals never subtract — then the same asymptotic series `special_digamma` uses, with every reciprocal power taken as a difference through the same helper. `a = 0` returns exactly zero, term by term.

Not built from two `special_digamma` calls: besides the cancellation, that function's own series is truncated at ~1e-11, which exceeds the whole difference for `x` past about `1e10`.

### `special_log1p`

`log(1 + x)` for `x > -1`, computed without the cancellation that forming `1 + x` introduces when `x` is small. libm has `log1p` and it is the more accurate of the two; this exists for speed, and only because an in-context measurement said so.

In the per-period loop of `sd/qvarma.h`'s filter, on an AMD Ryzen 7 4800H at `-O3 -march=native -ffast-math`, reaching libm through `log` rather than `log1p` recovered about half of an 8% regression on value-and-gradient and rather more of a 17% one on the value pass. No isolated benchmark reproduces that gap — `log1p`'s throughput measured 1.95 ns against `log`'s 3.54, and their serial-dependency latencies were 15.40 against 15.45 ns — so the cost is something about the call in context, and the in-context number is the one that decided.

The method is Kahan's: `1 + x` rounds to some `u`, and the rounding error is undone by rescaling with `x / (u - 1)`, the ratio of the increment wanted to the increment got. Where `u` rounds to exactly `1`, the whole of `x` is the answer.

**The `volatile` is load-bearing.** Under this project's `-ffast-math` the compiler may simplify `(1 + x) - 1` back to `x` and cancel the correction to nothing: measured, an unguarded version returns `0` at `x = 1e-20` where the answer is `1e-20`. Forcing the sum through memory stops it — the same defence `linalg/mat.h`'s `MISNAN`/`MISINF` make against the same flag. One `volatile` suffices; a second on `u - 1.0` changed neither the result nor the time.

Accuracy against libm's `log1p`, over 600,000 log-uniform magnitudes from `1e-18` to `1e2` of both signs: **worst 2 ulps**. A crossover-plus-Mercator-series alternative was measured beside it at 8 ulps and slower, and was not adopted.

### `special_log1p_sum`

The sum of `log1p(x_i)` over a stream of `x_i >= 0`, with one logarithm per `SPECIAL_LOG1P_SUM_BLOCK = 16` terms. Within a block it carries `y = prod (1 + x_i) - 1` by `y <- y + x (1 + y)`, which never forms `1 + x` and so keeps a term of `1e-20` that a naive product would round away, and adds `special_log1p(y)` to the sum when the block fills. A term above `1e100` goes through `special_log1p` on its own and a block closes early once `y` passes `1e100`, so the product stays below `1e201`. A negative `x` is outside the domain and is not checked; a NaN propagates.

It exists for the per-period log kernel of a Student-t filter, where the logarithm is a large share of a period's work. In `sd/score_driven_location.h`'s forward pass it made one value-and-gradient evaluation 18% faster at `K = 2, T = 400` and 7% at `K = 5, T = 1000` (Intel i5-7400, the measurement in that model's documentation). Block lengths of 4, 8, 16 and 32 measured ratios to the per-term version of `0.85`, `0.82`, `0.80` and `0.79` at `K = 2`; 16 was taken, the gain past it being within noise and the product's range growing with the length.

The block close and a lone term above `1e100` go through `_special_log1p_sum_close`, kept out of line (`noinline`), so that what is inlined into a caller's per-period loop is one multiply-add, a counter and two compares. Inlined whole, the close made `sd/qvarma.h`'s value and gradient 3% slower at `K = 12`, `T = 400` in float64, against a noise floor of 0.5% there, while the value alone was 7% faster: the time moved into the unchanged backward pass, which points at code layout rather than arithmetic. Out of line, every shape measured got faster; see `docs/QVARMA_DOCUMENTATION.md`.

Accuracy, `test_log1p_sum` in `tests/correctness/test_special.c`: 200 streams of about 1000 terms in each of four regimes (terms of `1e-18` to `1e-12`, `1e-3` to `1`, `1` to `1e6`, and a mix of those with terms above `1e100` and runs near `1e50`), against a long double sum of `log1pl`. Worst relative error `1.1e-15`, against `1.9e-15` to `2.4e-15` for the sum of separately rounded `special_log1p` values: fewer roundings reach the total.

### A NaN argument is not caught, in this build

`special_log1p`, `special_lgamma_diff`, `special_digamma_diff` and the older `special_gammainc_p`/`special_gammainc_q` all document that an out-of-domain argument returns NaN. That holds for a *finite* argument outside the domain. It does not hold for a NaN argument, and not because of anything in these functions: `-ffast-math` implies `-ffinite-math-only`, which entitles the compiler to assume no NaN reaches a comparison and to fold the guard away.

Measured in this build, against the same code compiled without the flag:

| call | with `-ffast-math` | without |
|---|---|---|
| `special_log1p(NaN)` | `0.693147` | `NaN` |
| `special_digamma_diff(NaN, 0.5)` | `0.613706` | `NaN` |
| `special_gammainc_p(NaN, 1.0)` | `0.632121` | `NaN` |

A caller that can produce a NaN must test for it itself, with `linalg/mat.h`'s `MISNAN`, which inspects bits and survives the flag. `tests/correctness/test_special.c` deliberately does not assert IEEE semantics here — that would be testing the compiler rather than the code — and its own `is_nan_bits` helper exists for the same reason.

### `special_gammainc_p`, `special_gammainc_q`

The regularized incomplete gamma function and its complement, for `a > 0` and `x >= 0`. Both return NaN outside that domain rather than aborting: unlike `special_digamma`, whose argument is a shape parameter an internal caller controls, these are evaluated at a statistic the caller just computed, and a degenerate statistic is a result to report rather than a programmer error.

Two evaluations split at `x = a + 1`: the series expansion `P(a,x) = x^a e^-x / Gamma(a+1) * sum_n x^n / ((a+1)...(a+n))` below the split, the continued fraction for `Q(a,x)` above it, in modified Lentz form (Numerical Recipes, section 6.2). The split is where it is because the series converges quickly for `x < a+1` and slowly past it, and the continued fraction the other way round. Both loops stop once a term stops moving the accumulator at double precision, with an iteration cap so a pathological argument cannot spin forever. Near `x = a` both need a number of iterations that grows like `sqrt(a)`, since the series terms fall off like `exp(-k^2 / (2a))`, so the cap is `SPECIAL_GAMMAINC_ITERATIONS(a) = 500 + 12 sqrt(a)` rather than a constant. `make test-gammainc-python` shows what a fixed cap of 500 gives instead: the chi-squared tail at the mean is then off by `3.4e-7` at 20000 degrees of freedom and by `0.24` at a million, against `1.9e-10` with the growing cap.

`special_gammainc_q` computes the upper tail from whichever of the two evaluations is accurate in that region rather than as `1 - special_gammainc_p(a, x)`, for the same reason `dist/gauss.h`'s `gauss_standard_cdf` prefers `erfc`: the upper tail is what a p-value *is*, so its relative accuracy is the whole answer, and forming it by subtraction from something near one throws that away.

## Testing

`special_log1p` is checked against libm's `log1p` over 200,000 random log-uniform magnitudes of both signs biased into the small-`x` region, to a 2-ulp budget; on known values; on the small-`x` cases that motivate it (`1e-17` through `5e-324`, each of which must come back unchanged, which an unguarded Kahan does not); on the `x = -1` and finite-below-`-1` edges; across the Sterbenz region `[-1, -1/2]`, where `1 + x` is exact and the rescaling must therefore not perturb an already-correct result; and at `x` up to `1e300`, where the correction factor tends to one. It also records the difference it exists for, asserting that `log(1 + 1e-20)` really is `0`, so the comparison is against a spelling that demonstrably fails rather than a tautology.

`special_lgamma_diff` is checked against the identity that holds exactly at an integer shift — `lgamma(x+m) - lgamma(x)` is the sum of `log(x+j)` for `j < m`, at every `x > 0` — for `m = 1..4` and `x` from `0.5` to `1e15`, worst relative difference 2.6e-15. That reference contains no Gamma function at all, so it stays right where the subtraction it replaces has collapsed; the subtraction is evaluated alongside it and asserted to be wrong at `x = 5e14`, so the reason the function exists is recorded rather than assumed. A half-integer shift, which has no elementary closed form, is pinned against the subtraction where that is still sound (`x <= 1e4`) and against the composition identity `D(x,a) + D(x+a,b) = D(x,a+b)`, which must hold at every argument. `special_digamma_diff` is checked against the plain digamma subtraction where that is sound, against its `a/x` limit where it is not, at `a = 0` for an exact zero, and as the `x`-derivative of `special_lgamma_diff` by central difference. Both return NaN at `x <= 0` and at `a < 0`.

`tests/correctness/test_special.c` checks known closed-form values to 1e-9 (`psi(1) = -euler_gamma`, `psi(1/2) = -euler_gamma - 2 log 2`, `psi(2) = 1 - euler_gamma`, `psi(10) = -euler_gamma + H_9`); the exact recurrence identity `psi(x+1) = psi(x) + 1/x` at points spanning the near-pole region (`x = 1e-3`), both sides of the `x = 6` series threshold, and `x = 1e4`; central finite differences of libm's `lgamma` — an implementation entirely independent of the shift-plus-series evaluation, and the defining property of digamma, so a formula error cannot hide; and the large-`x` asymptotic `psi(x) -> log(x) - 1/(2x)` at `x = 1e8`. `STRESS=1` adds 2000 log-spaced random points in `[1e-2, 1e6]` re-checking the recurrence everywhere and the `lgamma` finite difference where the FD itself is well-conditioned. The downstream `_dlogpdf_nu` tests in `test_student.c`/`test_mvstudent.c` provide a further end-to-end check through a completely digamma-free reference (finite differences of the log-pdf).

`special_gammainc_p` and `special_gammainc_q` are checked in `test_special.c` against closed forms (`P(1, x) = 1 - exp(-x)`, `P(1/2, x) = erf(sqrt(x))`, `Q(1/2, x) = erfc(sqrt(x))`), `P + Q = 1`, monotonicity, the domain edges, `Q(1, x) = exp(-x)` to `1e-12` relative out to `x = 700`, and `Q(df/2, x/2)` at eight points from 20000 to 1000000 degrees of freedom against mpmath at 60 digits to `2e-9` relative. The chi-squared tail built on `Q` has its own suite; see `docs/CHI_SQUARED_DOCUMENTATION.md`. `make test-gammainc-python` (needs an interpreter with mpmath) goes further and writes `out/gammainc_reference_agreement_report.txt`:
- **The tail from four standard deviations below the mean to six above, at 1 to 1000000 degrees of freedom.** It asserts an absolute error within `1e-15 + 5e-16 df`; the worst is `2.7e-16` at 1 degree of freedom, `8.6e-14` at 1000, `1.3e-11` at 100000 and `1.9e-10` at a million. It reports the same for a fixed cap of 500.
- **Where 500 iterations are enough, 3000 points from 0.5 to 7000 degrees of freedom.** The growing cap and the fixed one run the same iterations. With `-ffast-math` the compiler still arranges the two loops differently, and 43 of the 6000 values of P and Q differ in the last digits. At those points the two are equally accurate: median relative error `6.05e-15` against `6.18e-15`, each closer to the reference about half the time. Asserted: below `1e-12` there.

## Benchmark results

`tests/performance/bench_special.py` (wrapper in `bench_special.c`: a plain double loop over `special_digamma`, since it's double-native regardless of the `mreal` build - no fast/general-path split to preserve) vs `scipy.special.digamma` at n=100,000/1,000,000, sweeping x on both sides of the recurrence's `x=6` threshold: near-pole (`x` in `(1e-3, 1)`, full recurrence every call), mid (`x` in `(1, 6)`, partial recurrence), and large (`x` in `(1e3, 1e6)`, series-only - the recurrence loop never executes). Measured: large-x is consistently ~1.9x faster than scipy (167 vs 86 Mcalls/s at n=100k), while near-pole/mid are roughly at parity with scipy, occasionally slightly behind at n=1,000,000 (59 vs 101 Mcalls/s for near-pole). The gap between "recurrence-heavy" and "series-only" input confirms the up-to-6-iteration recurrence is measurable, not free - but even in the worst case this file's implementation is competitive with, not dramatically behind, scipy's C implementation. Max error vs scipy stayed under 9e-12 across every regime.

## Known limitations and future work

- `x > 0` only — no reflection formula for negative arguments, deferred until needed.
- Trigamma (`psi'`, needed for Fisher information of `nu`) and the incomplete beta function are natural future residents, each added when a concrete caller appears — same YAGNI stance as everywhere else in this project.
- No inverse of `special_gammainc_p`, so no chi-squared *quantile*. The callers compare a statistic against a tail probability, not against a critical value read off the inverse.

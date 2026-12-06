# inference/mcs.h - model confidence set and Diebold-Mariano test

## Overview

**Installation tier:** core (see [Installation tiers](CONTRIBUTING.md#installation-tiers) in `docs/CONTRIBUTING.md`) — general-purpose statistical tests, with no model implementation in them, the analogue of `arch.bootstrap`'s `MCS`/`SPA` and `statsmodels`' forecast-comparison tools.

`inference/mcs.h` holds tests of equal predictive ability between competing forecasts: the Model Confidence Set of Hansen, Lunde and Nason (2011) and the pairwise Diebold-Mariano test (1995) it generalizes. Both start from the same object, a `DataFrame` of losses whose numeric columns are the competing models and whose rows are observations — row `t` of column `j` is model `j`'s loss on observation `t`, the same rows-are-observations convention `stats.h` and `dist/mv/` use. String columns (a date, an identifier) are ignored, so a loss table loaded straight from `frame/csv.h` with its date column intact needs no preparation.

Neither test fits anything. They are statistics of forecasts somebody else already produced, which is why this is a core-tier header rather than a model-tier one exposing a fit/forecast API. It is `inference/mcs.h`, per the naming rule in `docs/CONTRIBUTING.md`, and includes `frame/frame.h` (the input type), `linalg/mat.h`, `random/random.h` (the bootstrap's draws), `special.h` (the normal tail), and `stats.h` (the HAC variance the two HAC variants and `dm_test` use).

The MCS answers "which models can I *not* distinguish from the best one?". Given losses from `M` models it returns the smallest set containing the true best model with probability at least `1-alpha`, by repeating two steps: test whether every model still in the set has equal expected loss, and if that is rejected, drop the single worst one and test again. The test's null distribution has no closed form, so it is simulated by a moving-block bootstrap over the observation index, which is what preserves the serial correlation a forecast error series almost always has. The elimination continues past the accepted test, down to the last model, so that every model — surviving or not — comes back with the MCS p-value Definition 4 of the paper defines for it.

## Why a DataFrame and not a Mat

This is the one place in the project where a statistical routine takes a `DataFrame` rather than a plain `Mat`, and it is deliberate: the answer these tests give is a set of model *identities*. "Which models can I not distinguish from the best one" is a list of names, and a list of column indices is a worse answer to that question — the caller would have to keep a parallel name array alive and index into it correctly, which is exactly the bookkeeping a labelled table exists to remove. `MCSResult` therefore reports names alongside indices, deep-copied so a result outlives the table it came from.

The rule in `docs/CONTRIBUTING.md` that a `DataFrame` never appears in a `fit`/`forecast` signature is unaffected: that is a rule about models, and neither of these is one. A caller holding a plain `Mat` gets a `DataFrame` from `df_from_matrix(m, names)`; a caller wanting a subset of a wider table selects it with `frame/sql.h` first.

## The two statistics

`MCSStat` selects which contrast the equal-loss test looks at.

- **`MCS_TR`** (the range statistic) uses every pairwise loss differential `d_ij(t) = L(t,i) - L(t,j)` and takes `max_{i != j} |t_ij|`. It rejects when any two models look different from each other.
- **`MCS_TMAX`** uses each model against the average of the others, `d_i(t) = L(t,i) - mean_{j != i} L(t,j)`, and takes `max_i t_i`. It rejects when one model looks worse than the field.

`MCS_TMAX` forms `O(M)` t-statistics per round against `MCS_TR`'s `O(M^2)`, and is the default for that reason as much as any other.

## The three variances

Every t-statistic divides a mean loss differential by an estimate of the standard error of that mean, never by the plain sample variance: loss differentials are serially correlated, and the plain variance understates the standard error and rejects far too often. `MCSOptions.variance` picks the estimate, and the three differ in what carries the serial correlation.

| `MCSVariance` | standard error of `dbar_k` | reads `hac_lag` |
|---|---|---|
| `MCS_VARIANCE_BOOTSTRAP` (default) | `sqrt( (1/B) sum_b (dbar_k(b) - dbar_k)^2 )`, the spread of the resampled mean over the draws | no |
| `MCS_VARIANCE_HAC` | Bartlett HAC of the series over `T`, computed once from the data | yes |
| `MCS_VARIANCE_HAC_RESAMPLE` | the same Bartlett HAC, recomputed on each resample | yes |

`MCS_VARIANCE_BOOTSTRAP` is what Hansen, Lunde and Nason implement and what `arch.bootstrap.MCS` computes, and it is the default. The block bootstrap is already carrying the dependence, so nothing else has to and the MCS needs no lag window at all. The two HAC variants exist for a caller who wants the standard error to come from the sample rather than from the resampling scheme; both use **Bartlett**, the window that cannot produce a negative variance to take a square root of, unlike `dm_test`, which defaults to the **rectangular** window following its own paper — see below.

The first two divide both the observed statistic and every bootstrap statistic by one number per series. `MCS_VARIANCE_HAC_RESAMPLE` does not: it divides each bootstrap statistic by its own draw's HAC, and that is not a free choice of studentization.

**The measurement.** A moving-block resample has no dependence across block boundaries, so a HAC computed on it is smaller than the same HAC computed on the data, every bootstrap t-statistic is correspondingly larger, the p-value rises and the confidence set grows.

`tests/correctness/test_mcs_variance.c` measures this on the shipped code path — it builds loss differentials and hands them to `mcs_round`, so the numbers below come from `inference/mcs.h` itself rather than from a reimplementation of it. Run it with `make tests/correctness/test_mcs_variance && ./tests/correctness/test_mcs_variance`; it writes `out/mcs_variance_size.txt` and asserts the directions stated here.

Setup: 400 replications, each one `T = 250` observations of `M = 5` models under the null of equal expected loss, `L(i,t) = v(i,t)` with `v(i,t) = phi*v(i,t-1) + sqrt(1-phi^2)*e` and `e ~ N(0,1)` drawn independently across models and observations, `phi = 0.5`, 200 burn-in draws discarded. Fixed across the three estimates: `MCS_TMAX`, round one only (the full set of five), moving-block bootstrap with block length 10, `B = 500` resamples with the block indices shared across series within a draw, Bartlett truncation lag 9, losses from seed 20260820 stream 0, resamples from seed 999 with the stream set to the replication index. All three are applied to the same data and the same resamples, so the comparison is paired, and with the seeds fixed the table is reproducible rather than a Monte Carlo answer that moves run to run. A rejection is `p <= alpha`.

| variance | mean p | reject at 0.05 | reject at 0.10 |
|---|---|---|---|
| `MCS_VARIANCE_BOOTSTRAP` | 0.401 | 0.145 | 0.235 |
| `MCS_VARIANCE_HAC` | 0.403 | 0.143 | 0.238 |
| `MCS_VARIANCE_HAC_RESAMPLE` | 0.456 | 0.083 | 0.152 |

Averaged over the same runs, the estimated variance of the sample mean is `0.010716` on the resamples against `0.012392` for the same HAC on the data, 13.5% smaller, with the bootstrap variance at `0.012700`; the true value in this design is `3.75/250 = 0.015`, which all three underestimate.

The control panel in the same file switches the dependence off — `phi = 0`, block length 1, truncation lag 0 — and the three estimates coincide: mean p `0.465`, `0.466`, `0.469` and rejection rates `0.090`, `0.090`, `0.088` at a nominal 0.05, with the resample HAC at `0.004967` against `0.004988` on the data. Without dependence there is nothing for a block boundary to break.

Read the table as a statement about disagreement, not about which estimate is best. `MCS_VARIANCE_HAC_RESAMPLE` lands closest to nominal here because two biases partly cancel, not because it is better sized, and it is not the test Hansen, Lunde and Nason describe.


Only the `i < j` half of the pairwise differentials is materialized. `d_ji = -d_ij` carries nothing new, and storing both halves is what makes a naive implementation quadratic in memory as well as in work. The elimination rule needs the full signed `M x M` picture, and reconstructs the other half by negation.

## API reference

```c
typedef enum { MCS_TMAX, MCS_TR } MCSStat;
typedef enum { MCS_LOSS_MSE, MCS_LOSS_MAE, MCS_LOSS_QLIKE } MCSLoss;
typedef enum { MCS_VARIANCE_BOOTSTRAP, MCS_VARIANCE_HAC, MCS_VARIANCE_HAC_RESAMPLE } MCSVariance;

int         mcs_n_models(const DataFrame *losses);
const char *mcs_model_name(const DataFrame *losses, int j);

DataFrame mcs_loss(const DataFrame *data, const char *actual,
                   const char *const *forecasts, int n_forecasts, MCSLoss kind);
void  mcs_block_indices(Rng *rng, int n, int block_length, int *out);
int   mcs_n_series(MCSStat stat, int m);                 /* how many differentials */

MCSOptions mcs_options_default(void);
int        mcs_effective_hac_lag(const DataFrame *losses, MCSOptions opt);

void   mcs_tstats(const DataFrame *losses, MCSOptions opt, double *t_out);
double mcs_statistic(const DataFrame *losses, MCSOptions opt);
int    mcs_worst(const DataFrame *losses, MCSOptions opt);

MCSScratch mcs_scratch_new(int n, int k_max, int keep_draws);
void       mcs_scratch_free(MCSScratch *sc);
double     mcs_round(int n, int k_count, MCSOptions opt, int hac_lag,
                     Rng *rng, MCSScratch *sc, double *stat_out);

MCSResult  mcs(const DataFrame *losses, MCSOptions opt);
int        mcs_in_set(const MCSResult *res, int j);
void       mcs_free(MCSResult *res);

void mcs_fwrite_report(FILE *f, const char *title,
                       const DataFrame *losses, const MCSResult *res);
void mcs_write_report(const char *path, const char *title,
                      const DataFrame *losses, const MCSResult *res);
void mcs_fwrite_options(FILE *f, const DataFrame *losses, MCSOptions opt);
void mcs_fwrite_rounds(FILE *f, const DataFrame *losses, const MCSResult *res);
DataFrame mcs_pvalue_frame(const DataFrame *losses, const MCSResult *res);
DataFrame mcs_round_frame(const DataFrame *losses, const MCSResult *res);

DMOptions      dm_options_default(void);
DieboldMariano dm_test(const DataFrame *losses, const char *loss_a,
                       const char *loss_b, DMOptions opt);
void dm_fwrite_report(FILE *f, const char *loss_a, const char *loss_b,
                      const DieboldMariano *dm);
```

Model order is the `DataFrame`'s numeric-column order — declaration order, skipping string columns. `mcs_n_models` is that count and `mcs_model_name(losses, j)` is model `j`'s name, a view into the `DataFrame`'s own storage.

`mcs_tstats`, `mcs_statistic` and `mcs_worst` are the procedure's structural primitives, public so a caller can run their own elimination loop or check a single round by hand — `mcs` is convenience built on top of them, not a replacement, the same relationship `nn/mlp.h`'s `mlp_fit` has with `mlp_forward`. They allocate their own scratch per call, which is why `mcs` does not use them.

They take the whole `MCSOptions` rather than a statistic and a lag because under `MCS_VARIANCE_BOOTSTRAP` a t-statistic is not a function of the data alone: its standard error comes from the resamples, so the block length, the draw count and the stream all enter it. They draw from `rng_new(opt.seed, opt.stream)` in the order `mcs` does, so with the same options they run `mcs`'s first round on the same resamples and name the same worst model — `mcs_worst(&L, o) == mcs(&L, o).elimination_order[0]` and `mcs_statistic(&L, o)` matches `round_statistic[0]`, both checked under all three variances. The statistic matches to within one unit in the last place rather than bit for bit: it is the same expression inlined into two different callers, `-ffast-math` lets the compiler round the copies differently, and under the two HAC variants the two have been measured one unit apart. Under the two HAC variants no resampling happens in them at all.

`mcs_round` is one equivalence test, on differentials the caller has already built into `MCSScratch.d` or — under the bootstrap variance, for a caller that has filled `MCSScratch.losses`, `m0` and `active` — on the loss matrix directly, under either statistic. It fills `dbar`, `var` and `t`, writes the round's statistic to `stat_out` and returns its bootstrap p-value. Where it draws its own resamples it advances `rng` by `opt.bootstrap` block draws rather than reseeding; on the `losses` path it draws once, on the first round it is asked for, and every later round reuses them. `mcs_scratch_new` sizes the working memory for the first round's series count; `keep_draws` is `opt.bootstrap` when the round divides both sides by one standard error per series, `0` under `MCS_VARIANCE_HAC_RESAMPLE`, which reduces each draw as it is made. Together they are what a caller needs to write a different elimination loop without allocating inside a bootstrap.

The header's lower layer is public too, by its own convention — the only internal functions carry a leading underscore, `_mcs_scratch_alloc` and `_mcs_models_from_series`:

```c
void   mcs_gather(const DataFrame *losses, double *out);
void   mcs_build_diffs(const double *losses, int n, int m, MCSStat stat, double *d);
int    mcs_worst_from_tstats(const double *t, int m, MCSStat stat, double *rowmax);
double mcs_center(const double *s, int n, double *out);
double mcs_floor_var(double v);
double mcs_hac_var_mean(const double *s, int n, int hac_lag, double *scratch, double *mean_out);
double mcs_tstat(const double *s, int n, int hac_lag, double *scratch, double *mean_out);
double mcs_reduce(const double *t, int k_count, MCSStat stat);
int    mcs_name_width(const DataFrame *losses);
```

`mcs_gather`, `mcs_build_diffs` and `mcs_worst_from_tstats` are the rest of what a caller's own elimination loop needs: `tests/correctness/mcs_primitives.c` writes `mcs`'s loop out with these three, `mcs_scratch_new`, `mcs_round`, `mcs_scratch_free`, `mcs_effective_hac_lag`, `mcs_n_series` and `mcs_n_models`, and nothing else from the header. The other five are the arithmetic those are built from and `mcs_name_width` is the report writers' column width — tested directly, but rarely a reason to call them.

`mcs_tstats` writes `mcs_n_series(opt.stat, M)` values in a documented order: `(0,1), (0,2), ..., (0,M-1), (1,2), ...` for `MCS_TR`, one per model for `MCS_TMAX`.

The `dm_` prefix rather than `mcs_` marks the Diebold-Mariano test as its own named procedure that happens to be the two-model case of the same loss-differential machinery, not a part of the MCS. With `M = 2` and truncation lag `0` — where the MCS's Bartlett window and `dm_test`'s rectangular one coincide — `mcs_statistic(L, o)` with `o.stat = MCS_TR`, `o.variance = MCS_VARIANCE_HAC` and `o.hac_lag = 0` is exactly `|dm_test(L, a, b, dm_options_default()).stat|`, which the test suite checks. At a longer lag the two differ by their windows, deliberately.

### `mcs_loss`

Builds the loss `DataFrame` the tests consume, from one actual column and a set of forecast columns of the same source `DataFrame`. The result has one numeric column per forecast, **named after that forecast column**, so model names carry through to `MCSResult` unchanged. One actual column is shared by every forecast, the ordinary case; a caller with a different target per model builds the loss table themselves. Caller must `df_free()`.

`MCS_LOSS_MSE` and `MCS_LOSS_MAE` are the per-observation series behind `stats.h`'s `stats_mse`/`stats_mae`, which return the mean over the sample instead. `MCS_LOSS_QLIKE` is `log(forecast) + actual/forecast`, the loss used when `actual` is a realized variance and `forecast` a predicted one; it requires strictly positive forecasts (`assert`) and is not in `stats.h` because it is specific to that setting rather than a general prediction-quality metric.

### `mcs_block_indices`

Draws a block start uniformly from `[0, n-block_length]`, copies that block's consecutive indices, and repeats until `n` indices exist, truncating the last block if it overruns. Resampling whole blocks rather than single rows is what carries the series' short-range dependence into the resample. `block_length = 1` degenerates to the ordinary iid bootstrap; `block_length = n` returns `0..n-1` every time. It writes into a caller-owned buffer rather than allocating, because the MCS draws one per bootstrap replication.

### `MCSOptions`

`alpha` is the test size, so the set has confidence level `1-alpha`. `bootstrap` is the number of resamples each round's p-value is estimated from, and is the only thing standing between the caller and a p-value with visible Monte Carlo noise. `block_length` is the block bootstrap's block length. `variance` picks the standard error every t-statistic divides by, as above. `hac_lag` is the Bartlett truncation lag the two HAC variants read and `MCS_VARIANCE_BOOTSTRAP` ignores; a negative value means `block_length - 1`, the conventional pairing — the bootstrap already assumes dependence dies out past a block, so the HAC estimate assumes the same — and any value is clamped to at most `T-1`. `mcs_effective_hac_lag` derives it whatever the variance is, so switching to a HAC variant does not also change what the lag means. `seed`/`stream` select the `random/random.h` stream. Defaults: `alpha = 0.05`, 2000 resamples, blocks of 10, `MCS_VARIANCE_BOOTSTRAP`, derived lag, `MCS_TMAX`, stream 0 of seed 123.

### `MCSResult`

`surviving` holds `n_surviving` model indices, ascending, and `surviving_names` the matching names; `elimination_order` holds the other `n_eliminated` in the order they were dropped, worst first, with `elimination_names` alongside. Those two together are every model, so `n_surviving + n_eliminated == m0`.

`pvalue` has one entry per model in column order, and is Definition 4's MCS p-value: the largest round p-value seen up to and including the round that dropped that model, with `1` for the model left standing at the end, whose null hypothesis is that it is as good as itself. It increases along `elimination_order` as an MCS p-value must, and it satisfies Theorem 4 — `pvalue[j] >= alpha` for exactly the models in `surviving` and no others. A model in the set therefore carries a real number, not a placeholder, and the same result can be read at a stricter `alpha` than the run used without rerunning anything.

The name arrays are **deep copies**, not views into the `DataFrame`, so a result stays valid after its input is freed. `MCSResult` is an owning type and a dangling model name is a far worse failure than the copy costs — note this differs from `df_col_string`, which returns a view; per `docs/CONTRIBUTING.md`'s memory conventions, do not assume one type follows another's convention without checking.

`converged` says whether a round's test was ever accepted, which is the only way the procedure ends with a set whose confidence level means anything. It is `0` when every round down to the last two models rejected — the surviving set is then one model by exhaustion rather than by evidence, and `final_pvalue` is the last round's p-value, which was below `alpha`. When `converged` is `1`, `final_pvalue` is the p-value of the round that decided the set. Elimination continues past that round either way, but only to fill in `pvalue`; the rounds after it change nothing about `surviving` or `elimination_order`. A result whose status cannot be determined is not a result, which is why this flag exists rather than a NaN in `final_pvalue`.

**The rounds.** The procedure runs `n_rounds = m0 - 1` rounds, numbered from 1, and drops one model in each. `round_eliminated`, `round_statistic` and `round_pvalue` hold, at index `round - 1`, the model that round dropped, its observed test statistic and its own bootstrap p-value. The round p-values are not `pvalue`: an MCS p-value is their running maximum, so once one round comes out below an earlier one its own p-value is gone from `pvalue` and survives only here. `elimination_round[j]` is the same information read per model — the round that dropped model `j`, `0` for the one model no round drops — and it is set for the models in the set too. For a model outside the set it is the round that removed it; for one inside, the round that would have removed it had the procedure not already stopped, which is the round Definition 4 reads that model's p-value from, so `pvalue[j]` is the largest `round_pvalue` up to and including round `elimination_round[j]`. `decided_round` is the round whose test was accepted, `0` when none was; the models outside the set are exactly the ones dropped before it, so `elimination_order[i] == round_eliminated[i]`.

**What the run was.** `options` is a copy of the `MCSOptions` the run was made with and `n_obs` the sample length, so a result says which `alpha` its set is a confidence set at, how many resamples a p-value is a fraction of, and how much data stood behind it — the last of which decides how far the set should be believed, per `docs/MCS_RELIABILITY_DOCUMENTATION.md`, and none of which the set carries on its own. It also makes Theorem 4 checkable on a result alone: `pvalue[j] >= options.alpha` exactly when `mcs_in_set(res, j)`.

`MCSResult` owns its nine arrays; free with `mcs_free`, which is safe to call twice.

### Reporting

A finished result is a struct of arrays, and every application turns it into the same tables. `mcs_fwrite_report` writes the per-model one to an open stream — each model's average loss, MCS p-value and the round that dropped it, which of them survived, the order the rest left in, and whether and in which round the set was decided on evidence. `mcs_fwrite_rounds` writes the per-round one — each round's size, statistic, own p-value, the running maximum that becomes its dropped model's MCS p-value, and the model, with the deciding round marked. From `examples/mcs_example.c`, squared-error loss:

```
squared error loss
  model        mean loss      MCS p  round  in set
  roll22        54.90755      0.244      4  yes
  roll66        57.76630      0.041      2  
  ewma94        53.46574      1.000      -  yes
  ewma97        55.00640      0.244      3  yes
  expanding     62.96091      0.009      1  
  eliminated, worst first: expanding roll66
  set decided by an accepted test: yes, in round 3 of 4 (p = 0.244 against alpha = 0.050)
  from round 3 on every model dropped is still in the set; those rounds run only to give it its MCS p-value
  round models   statistic   p-value     MCS p  dropped
      1      5      3.5580     0.009     0.009  expanding
      2      4      2.6555     0.041     0.041  roll66
      3      3      1.4595     0.244     0.244  ewma97     decided the set
      4      2      1.4455     0.120     0.244  roll22
```

The last line is why the round table exists: round 4's own p-value is 0.120, below round 3's, so it is invisible in the MCS p-value column, where `roll22` carries round 3's 0.244.

The `losses` argument must be the DataFrame the result came from — the average losses are read from it, and the model count is checked against it. The name column widens to the longest name rather than to a width guessed in advance. `title` may be `NULL`. `mcs_write_report` is the same thing into a file of its own, for the single-run case; there is no `dm_write_report` counterpart because a Diebold-Mariano result is almost always one section of a larger report rather than a file on its own.

This lives in the header rather than at each call site because the parts of the table that are easy to get subtly wrong — a model's p-value against the right column, the elimination order actually in order, the distinction between a set decided by an accepted test and one left over from eliminating down to a single model — are exactly the parts a caller should not be re-deriving from the struct. Formatting sitting next to its own type is the arrangement `frame/frame.h`'s `df_print` and `nn/mlp.h`'s `mlp_save` already use.

`mcs_fwrite_options` writes the configuration a run was made with — pass it `res.options` to report the run a result came from. `mcs_pvalue_frame` returns the per-model table as a `DataFrame` — model name, average loss, MCS p-value, `in_set` flag, `elimination_round` — and `mcs_round_frame` the per-round one — `round`, `models`, `statistic`, `pvalue`, `mcs_pvalue`, `decided`, `dropped` — for a caller who wants to write a csv or query the result rather than read it. Between them, an application producing a full report writes no loop of its own.

`mcs_effective_hac_lag` is the truncation lag a run will actually use: `opt.hac_lag` when nonnegative, `block_length - 1` otherwise, clamped to at most `T-1`. It is public because `mcs()` calls it rather than deriving the lag inline, so a report of a run and the run itself cannot disagree — the rule in `docs/CONTRIBUTING.md` that metadata is derived from what was actually computed, applied before it could happen. An earlier draft of `examples/mcs_example.c` printed `opt.block_length - 1` by hand, which is correct only while `opt.hac_lag` is negative and silently wrong the moment a caller sets it.

`mcs_in_set(res, j)` is the predicate that table needs. The surviving set is a short ascending list rather than a per-model flag, so asking about one model is a scan; this exists because writing that scan out at each call site is how a per-model flag drifts out of sync with the list.

`dm_fwrite_report` prints one branch per `DMStatus`, so each case says what it means rather than leaving a number to interpret: a `DM_OK` result names which forecast is the better one from the sign of the statistic, and the two degenerate statuses say why there is no statistic to read.

### `dm_test`, and what Diebold and Mariano actually specify

`loss_a` and `loss_b` name two numeric columns of the same loss `DataFrame`.

This implements the paper's `S_1` statistic exactly:

```
S_1 = dbar / sqrt(2*pi*f_d(0) / T)
2*pi*f_d(0) = sum_{tau = -(T-1)}^{T-1} lagwindow(tau/S(T)) * gamma_d(tau)
gamma_d(tau) = (1/T) * sum_t (d_t - dbar)(d_{t-|tau|} - dbar)
```

Three things follow from the paper and are implemented as such.

**The lag window is rectangular, at truncation `S(T) = h-1`.** The paper's argument is that an optimal `h`-step-ahead forecast error is `(h-1)`-dependent, so every autocovariance past lag `h-1` is zero in population and "only `(k-1)` sample autocovariances need be used". A uniform window is what makes that legitimate, because it "assigns unit weight to all included autocovariances" — a tapering window would shrink autocovariances that need no shrinking. `dm_options_default()` is therefore `horizon = 1`, truncation lag derived as `h-1`, `STATS_HAC_RECTANGULAR`. This is a change from the Python implementation this file was translated from, which used Bartlett weights throughout; at `h = 1` the truncation lag is `0` and the two windows coincide, so only `h > 1` comparisons move.

**Bartlett is the paper's own stated alternative**, available via `opt.kernel`: "if it is viewed as particularly important to impose nonnegativity of the estimated spectral density, it may be enforced by using a Bartlett lag window ... at the cost of having to increase the truncation lag appropriately with sample size."

**A negative estimate is rejected, not clamped.** The rectangular window's spectral window is the Dirichlet kernel, which dips below zero, so `2*pi*f_d(0)` is not guaranteed non-negative. The paper: "in the rare event that a negative estimate arises, we treat it as 0 and automatically reject the null hypothesis of equal forecast accuracy." `dm_test` returns `status = DM_NEGATIVE_VARIANCE` with `pvalue = 0`, `stat = 0` and `std_error = 0`. In every case `mean_diff` is the sample mean loss differential `loss_a - loss_b`, and on `DM_OK` `std_error` is the standard error `stat` divides it by. `DM_ZERO_VARIANCE` (`stat = 0`, `pvalue = 1`) covers the separate case of two identical loss series, which the paper does not discuss because it cannot arise from two genuinely different forecasts.

A negative `stat` means `loss_a` is the smaller of the two on average, so `loss_a`'s forecast is the better one. `opt.hac_lag >= 0` overrides the horizon-derived truncation for a caller with a better estimate of the dependence; either way it is clamped to at most `T-1`.

**On the p-value's arithmetic.** The paper specifies the reference distribution — "the obvious large-sample `N(0,1)` statistic" — and gives no formula for a tail probability, so it does not distinguish `2 * Phi(-|S_1|)` from `2 * (1 - Phi(|S_1|))`. They are the same number in exact arithmetic and are not in floating point: the second subtracts a near-one quantity from one and loses the whole answer exactly where a p-value matters most, so this file uses the first. See `docs/GAUSS_DOCUMENTATION.md` for the same argument one level down, in `gauss_standard_cdf` itself.

## Conventions and deliberate choices

**Losses are `mreal`, probabilities and statistics are `double`.** A loss `DataFrame` is storage like any other and follows the build's element type. Everything this file *derives* from it — `MCSOptions.alpha`, `MCSResult.pvalue`/`final_pvalue`, `mcs_statistic`'s return, and all four `DieboldMariano` fields — is a `double` regardless of the `mreal` build. This is the same deliberate exception to the `M*` macro discipline that `special.h`, `random/random.h` and `stats.h`'s accumulation already make, for a sharper version of their reason: these are a handful of derived scalars rather than bulk storage, so narrowing them saves nothing, and a two-sided p-value is a tail probability, which needs range `float` does not have. A Diebold-Mariano statistic of `-17` has a p-value near `1.9e-65`; under a `float`-typed field that is not a small number, it is zero, and a report of it reads as a certainty the test never claimed. With `double` the `float` and `MAT_DOUBLE` builds now print the same p-value for the same data.

**Moving block, not stationary block.** Resampling is the moving block bootstrap (uniform block starts, fixed block length), not the stationary bootstrap of Politis and Romano that Hansen, Lunde and Nason use. The two have the same purpose and different block-length distributions, so p-values agree in distribution but not draw for draw.

**A p-value is a Monte Carlo estimate** over `opt.bootstrap` draws, reproducible for a given `(seed, stream)` and only that.

**The variance floor.** Every estimated variance is floored at `MCS_VAR_FLOOR` (`1e-12`) before its square root is taken. Two models with identical losses give a differential that is exactly zero at every observation, and `0/0` would put a NaN into a maximum. This project cannot test for that NaN afterwards, since it builds with `-ffast-math` (see `docs/CONTRIBUTING.md`, Memory and numerical conventions), so the degenerate case is prevented rather than detected. The consequence is worth stating plainly: with the floor, the empirical statistic and every bootstrap statistic of a set of identical models are both `0`, the comparison is strict, so every round's p-value is `0` and every model but the last is eliminated, that one surviving by exhaustion rather than by an accepted test. That is degenerate rather than sensible, and it is what the reference implementation does too — a set of models that are literally the same is a question about the caller's data, not an answer this procedure can give.

**The elimination runs to the last model even after a test is accepted.** Definition 4 defines a surviving model's MCS p-value as the p-value of the round that would eventually have dropped it, and that round has to be run for the number to exist. Only the rounds up to the accepted one decide the set; the rest fill in `pvalue`, which is what makes the p-value column readable at any `alpha` rather than only the one the run used, and what Table 1 of the paper shows. The cost is `m0 - 1` rounds always, independent of how early the procedure settles, with the rounds getting cheaper as the set shrinks. Implementations that stop at the accepted test — including the one this file was translated from — report `1` for every survivor instead, which is a placeholder rather than a p-value.

**One set of resamples serves every elimination round.** The resampling is of observations, and an observation does not change when a model is eliminated, so nothing built from the draws depends on which models are still in the set. This is what the paper and the common implementations do, and redrawing per round would inject variation into the sequence of p-values that has nothing to do with the data. It is also what makes both statistics tractable at a large `M`: the per-model resampled deviations are computed once rather than once per round, and under `MCS_TR` so is every pair's spread. `MCS_TMAX`'s spreads depend on which models survive, so they are rebuilt each round, but from those deviations rather than from a fresh resample. Earlier versions of this header redrew each round, `MCS_TR` until Fix 2 and `MCS_TMAX` until Fix 4 of `docs/MCS_PERFORMANCE_DOCUMENTATION.md`, which reports the measured comparisons: no detectable shift in mean MCS p-value, and the same decision more often than two runs of one scheme under different streams give. Under the complete null a replication's coverage depends only on the first round, which sees the same draws under both schemes, so coverage there is unchanged by construction. `tests/correctness/mcs_size_and_power.c` gave the same coverage before and after each change, and after Fix 4 every coverage figure in `docs/MCS_RELIABILITY_DOCUMENTATION.md` was rerun and none moved.

**A round is accepted at `p >= alpha`,** so Theorem 4's "a model is in the set if and only if its MCS p-value is at least `alpha`" holds on the returned numbers exactly, and `mcs_in_set(&r, j)` and `r.pvalue[j] >= opt.alpha` agree for every model. `arch.bootstrap.MCS` accepts at `p > alpha` instead; the two differ only when a p-value lands exactly on `alpha`, which a Monte Carlo estimate over finitely many draws does with positive probability.

**Scratch layout.** `mcs` allocates all its scratch once, through `_mcs_scratch_alloc` — the internal allocator `mcs_scratch_new` wraps, called directly because the shared path sizes its buffers by the model count rather than the series count and leaves out the buffers it never reads — sized for the first round's `M`, and reuses it as the set shrinks — there is no allocation anywhere inside the bootstrap loop. On the general path, which the two HAC variants take, that loop resamples every round and is nearly all the cost of the procedure; on the shared path the one-off tables, reading them out each round and the per-round scan share it. The differential array the general path builds is *series-major* (series `k` at `d + k*n`), unlike the row-major convention every `Mat` follows, because every mean, centering and HAC pass there walks one differential series contiguously and those passes are that path's whole cost. It is a plain `double` scratch buffer, not a `Mat`, so the row-major design principle does not apply to it. The two variances that divide both sides by one standard error per series also keep every resampled mean, because the draws are needed again after the variance has been formed from them; `MCS_VARIANCE_HAC_RESAMPLE` reduces each draw as it is made and keeps none. How many that is depends on the variance: `opt.bootstrap * mcs_n_series(opt.stat, M)` doubles under `MCS_VARIANCE_HAC`, but under the bootstrap variance `mcs` keeps one entry per *model* under either statistic — a pair's resampled mean is the difference of its two models', and a model's mean against the others is a combination of every model's — which under `MCS_TR` at a thousand models is a factor of five hundred, and `MCSScratch.d` is then not built at all. That path also forms its resampled means once for the whole run rather than once per round, which is possible because one set of resamples serves every round; see **Conventions and deliberate choices**. On both paths the draws are held a chunk at a time as block starts, one `int` per block, drawn serially and expanded into observations inside the gather, which is what lets a chunk's draws be split across threads.

**`MCS_TMAX` and rounding.** The "mean of the other models" is formed by subtracting each model's own loss from a total, `O(M)` rather than `O(M^2)`: per observation on the general path, and on the shared path per model mean and per resampled deviation. On losses that are identical across models this does not recover the original value bit-for-bit for every `M` — the differentials are rounding noise rather than exact zeros. It makes no difference on data with any actual variation, and the exact-zero case is covered by `MCS_TR`, where identical columns give identical sums and their difference is exactly zero on either path.

**`mcs` and `dm_test` assert that the loss matrix is finite,** and that check is not a formality. Before it existed, a confidence set on losses with one hole came back as an ordinary answer — finite p-values, a set — and it was not the answer the clean data gives. Three models over 200 periods, one `NaN` placed in the second model's column, everything else identical: the clean data kept all three at p = 1.00, 0.48, 0.48; the holed data rejected the first two at p = 0.0000 and kept only the third. Rejecting a model because one of its losses was missing is the failure this guards against, and a p-value a caller reads off a comparison cannot reveal it, since a `NaN` loses every comparison however it is written. One scan against a block bootstrap of `opt.bootstrap` resamples is not a cost worth weighing. `tests/integration/join_missing_values.c` holds it in place, and `docs/FRAME_DOCUMENTATION.md`'s note on missing values has the project-wide rule this is one instance of.

## Testing

Seven files check this header, from hand-computed values through Theorem 1's coverage guarantee to a candidate-comparison harness. `docs/MCS_TESTING_DOCUMENTATION.md` indexes them with what each one answers and how long it takes, and describes every check in them.

## Example

`examples/mcs_example.c` is the canonical application: five cheap one-day variance forecasts for the XLK sector ETF (two rolling windows, two RiskMetrics EWMAs, an expanding-window sample variance) scored against the squared daily return over 6,869 days, run through the MCS under two loss functions, and written to `examples/out/`.

The file is split into two halves and says so. The first manufactures the loss table out of a returns file — rolling windows, an EWMA recursion, a warmup period — and touches nothing in this header; in a real application somebody else's forecasting code sits there instead. The second is `main`, and it contains no loops and no hand-written tables, only calls into `inference/mcs.h` and the file handles they write through. That property is the example's real purpose: whenever an earlier draft needed a loop at the call site, the missing piece went into this header instead, which is where `mcs_fwrite_report`, `mcs_fwrite_rounds`, `mcs_in_set`, `mcs_fwrite_options`, `mcs_pvalue_frame`, `mcs_round_frame` and `mcs_effective_hac_lag` all came from. The example also writes `examples/out/mcs_example_qlike_rounds.csv`.

Its result is the point of the procedure: under QLIKE the set collapses to `ewma94` alone, while under squared error three of the five survive — `expanding` and `roll66` are eliminated in rounds 1 and 2 and round 3's test decides the set at `p = 0.244`. A confidence set is a statement about a loss function, not about the models on their own. The QLIKE collapse is also worth reading carefully, and the round columns are what make that possible: every test rejected down to the last model (`p = 0.007` in round 4), so `ewma94` is the set by exhaustion rather than by an accepted test.

## Benchmark results

`inference/mcs.h` still has no `bench_mcs.c`/`bench_mcs.py` pair timing it against `arch.bootstrap.MCS` — see the limitation below. What it has is `tests/performance/mcs_candidates.c`, a harness that compares a candidate rewrite of this header against the shipped one on agreement first and on time and allocated bytes second, and seven changes that went through it:

1. Under `MCS_TR` with the bootstrap variance, a pair's resampled mean is the difference of two per-model resampled means, so one gather per model replaces one per pair. Bit-identical elsewhere, `5e-16` to `1.9e-15` relative on the changed cases, no p-value moved.
2. One set of resamples shared across every elimination round under `MCS_TR`, rather than a fresh set per round. This moves p-values by whole draws, so it was gated statistically.
3. Skipping the rows of a bootstrap draw that provably cannot exceed the observed statistic. Exact.
4. `MCS_TMAX` under the bootstrap variance moved onto the same per-model table and shared draws, and the draws held as block starts rather than index lists. Also gated statistically.
5. The two HAC variants split their draws across threads; under `MCS_TR` each pair's reciprocal standard error is formed once rather than once per round, the spreads are accumulated a cache-sized block of pairs at a time, and the row test of change 3 bounds a row by the models it actually pairs with and by each model's own largest reciprocal standard error, so one very noisy model no longer stops rows being skipped. Exact.
6. Under `MCS_TR` with the bootstrap variance, the elimination order is found from the mean losses alone, since a pair's standard error is fixed once the draws are made, and every round's p-value comes out of one pass over each draw's pairs, taken from the last round to the first so that each draw's statistic is a running maximum; and when the loss matrix is past 5 MiB the per-model resampled means are gathered 32 models at a time, so that part of the matrix stays in cache across draws. Exact.
7. Under `MCS_TR` past 181 models, the pair spreads are accumulated in square tiles of up to 128 earlier against 128 later models, so the table of resampled deviations is read from memory once per tile rather than once per block of rows. With 8 sets of 1000 models running at once, one thread each, 87.2 ms to 73.8 ms per set. Exact.

One further change went through `make bench-seri_mcs_candidates` instead, because it is shared with `inference/seri_mcs.h` and `inference/fast_mcs.h`: `_mcs_result_from_rounds` names the models from a table built in one pass, rather than through `mcs_model_name`, whose scan of the columns made naming grow with the square of the model count. See `docs/MCS_PERFORMANCE_DOCUMENTATION.md`, Fix 8.

At a thousand models over a thousand observations with 2000 draws and blocks of 20, one pass on 16 cores, the shipped header takes **0.33 s and 42.3 MiB under `MCS_TR`** and **0.99 s and 23.1 MiB under `MCS_TMAX`**. Before change 1 the `MCS_TR` run would have allocated 12.0 GiB and taken days; before change 4 the `MCS_TMAX` run was about `1.0e12` serial gathers, on the order of twelve minutes by arithmetic. Neither of those two was run.

Against the header before change 4, both arms in one binary, best of six rounds, `float32` build, 16 cores: `MCS_TMAX` at 5 models over 250 observations with 2000 draws went from 6.29 ms to 1.28 ms, at 12 models over 1500 observations with 1500 draws from 138 ms to 1.29 ms, and at 60 models over 500 observations with 2000 draws from 1328 ms to 9.67 ms. `MCS_TR` under the bootstrap variance gained 1.01x to 1.55x, the HAC variants were unchanged at 1.00x, and every case used less memory. Over 200 paired replications the mean MCS p-value moved by `0.00005` (standard error `0.00046`) and `0.00074` (`0.00077`) on the two `MCS_TMAX` bootstrap cases, and coverage under `tests/correctness/mcs_size_and_power.c` was unchanged.

Change 5, against the header before it, the median of 6 alternating runs of the whole call on the same data: `MCS_TR` at a thousand models went from 3.57 s to 0.97 s, and with one model carrying twenty times the others' noise from 23.4 s to 1.08 s; in the harness `MCS_VARIANCE_HAC_RESAMPLE` at 5 models went from 4.08 ms to 0.93 ms and `MCS_TR` under `MCS_VARIANCE_HAC` at 8 models from 19.1 ms to 7.5 ms, for 80 KiB and 24 KiB more memory.

Change 6, against the header before it, both arms in one binary, best of 8 rounds: `MCS_TR` at a thousand models over 999 observations, 2000 draws, blocks of one, went from 1072 ms to 115 ms in the project's own `float32` build and from 962 ms to 118 ms in a `-O2 -std=c11 -DMAT_DOUBLE` build without fast-math; at 120 models from 5.45 ms to 0.66 ms. Every output was byte-identical in both builds, on every harness case and on 360 runs over six real loss tables, for 0.2% to 1.7% more memory.

`docs/MCS_PERFORMANCE_DOCUMENTATION.md` has the mechanism of each change, the full setup behind every number here, how the harness establishes agreement before cost, why the memory is counted rather than read off resident set size, and what was tried and rejected.

**An alternative algorithm.** `inference/fast_mcs.h` implements the one-pass fast MCS of Barde (2026) beside this header, sharing its resamples, variances and result type, so the two can be compared on the same inputs. Measured against `mcs()` it is slower from 20 models up and 2.2x to 2.8x slower at a thousand, and on every input tried it returned the same answer; `docs/FAST_MCS_DOCUMENTATION.md` has the setup and the reason.

## Known limitations and future work

- **Coverage wants roughly 200 observations per model.** Measured under a complete null with AR(1) losses at `phi = 0.5`: coverage is near nominal at 5 models with `T = 1000`, at 20 models with `T = 4000` and at 80 models with `T = 16000`, and falls away sharply below that diagonal — at 80 models with `T = 250` it is 0.683 for `MCS_TMAX` and 0.317 for `MCS_TR`. A confidence set over a thousand models therefore wants a sample no financial series has, whatever it costs to compute. `docs/MCS_RELIABILITY_DOCUMENTATION.md` has the grid and the rest of the guidance.
- **Coverage is below nominal at small samples with serially correlated losses.** Measured at 250 observations of AR(1) losses at `phi = 0.5`: 0.920 for `MCS_TMAX` and 0.890 for `MCS_TR` against a nominal 0.95, so the set is too small rather than too large. It is the moving block bootstrap's finite-sample approximation of the dependence, not the resample count — ten times as many resamples changes nothing — and it converges only as the sample and the block length grow together. `docs/MCS_RELIABILITY_DOCUMENTATION.md` has the sweeps and the practical reading.
- **Not compared against another library.** There is no `bench_mcs.c`/`bench_mcs.py` pair. The natural comparison is `arch.bootstrap.MCS` (which uses the stationary bootstrap, so the timing would compare implementations of different resampling schemes) or the JAX implementation this was translated from. On the general path — either statistic under a HAC variant — the cost is `opt.bootstrap * mcs_n_series * T` gather-and-sum operations per round; `MCS_VARIANCE_HAC` adds a HAC pass of `hac_lag * T` per series per round and `MCS_VARIANCE_HAC_RESAMPLE` one per series per draw. Under the bootstrap variance both statistics pay `opt.bootstrap * M0 * T` gathered additions once for the run; `MCS_TR` then pays `opt.bootstrap * M0(M0-1)/2` for the pair spreads and one pass of at most that many pair visits over the draws for every round together, most rows of which are skipped, while each round costs `MCS_TMAX` of order `opt.bootstrap` times the surviving models for its spreads plus a scan of at most that. `tests/performance/mcs_candidates.c` above times this header against another version of itself, which is a different question and does not answer this one.
- **`MCS_TR` under the two HAC variants is still quadratic in `M` in both time and memory.** The factorisation above applies only to the bootstrap variance, because the two HAC variants divide each series by a standard error estimated from that series and so cannot reach a pair's number through its two models'. `MCSScratch.d` and `MCSScratch.bmean` are sized by the pair count there, and a `MCS_TR` run at a few hundred models under `MCS_VARIANCE_HAC` is not practical. The default variance is the one Hansen, Lunde and Nason use, so this is a limit on the variants rather than on the procedure.
- **No stationary bootstrap.** Adding it means a geometric block length per block, which is a small change to `mcs_block_indices` plus one more option field — worth doing when a caller needs to match published `arch`/HLN numbers.
- **The MCS's kernel is not selectable.** The two HAC variants are always Bartlett, since the floor at `MCS_VAR_FLOOR` assumes a non-negative estimate to floor and the rectangular window's negative estimates would need their own rule inside the bootstrap loop. `stats.h` supports both; only `dm_test` exposes the choice.
- **No Harvey-Leybourne-Newbold small-sample correction.** `dm_test` is the 1995 statistic against `N(0,1)`, as specified. HLN (1997) rescale it and compare against `t_{T-1}`, which matters at small `T`; that is a different paper's test and would be a separate entry point.
- **No SPA test.** Hansen's Superior Predictive Ability test is the other half of the same literature and shares this file's loss-differential and bootstrap machinery. It belongs here when something needs it.
- **Under `MCS_VARIANCE_HAC` every round draws fresh resamples.** The bootstrap variance draws once and every round reuses the draws; the HAC variant could too, since its null deviations are linear in each model's resampled mean, but that moves p-values by whole draws and has not been done. `docs/MCS_PERFORMANCE_DOCUMENTATION.md` has it under "Still open".
- **The elimination cannot be cut short.** It always runs `m0 - 1` rounds, because Definition 4's p-value for a surviving model needs the round that would have dropped it. A caller who wants only the set at one `alpha` pays for p-values they will not read; an option to stop at the accepted test would buy that back at the price of a p-value column that is `1` wherever it matters most.
- **No `Mat`-valued `gauss_cdf`.** `dm_test` calls `dist/gauss.h`'s scalar `gauss_standard_cdf`. A broadcasting `gauss_cdf` is a reasonable future addition for other callers, and would be built on the same scalar function.
- **`mcs` uses every numeric column.** There is no "these columns only" argument; `frame/sql.h`'s `SELECT` is the project's answer to column subsetting, and duplicating it here would be a second, worse one.
- **`mcs_pvalue_frame` and `mcs_round_frame` narrow back to `mreal`.** Their p-value and statistic columns are `DataFrame` storage, so a number written through either is subject to the build's element type again. That costs nothing for an MCS p-value, which is a bootstrap fraction with granularity `1/opt.bootstrap`; a round statistic loses digits past `float`'s seven under the default build, and the result keeps the full `double`; but a `DieboldMariano` p-value has no such export path and should be written from the struct directly.
- **A p-value past `|S_1| ≈ 38` is still `0`.** That is the normal tail running out of representable `double`, subnormals included, not a storage choice. A statistic that extreme is well beyond where the asymptotic normal approximation means anything; read the statistic there.

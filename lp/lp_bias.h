#pragma once
#include "lp_nl.h"
#include "../random/block_bootstrap.h"

/*
The finite-sample bias of local projection impulse responses, for the linear
model of lp/lp.h and both states of the state-dependent model of lp/lp_nl.h
and lp/lp_nl_causal.h. The bias of the coefficients is the second-order bias
of P. Rilstone, V. K. Srivastava and A. Ullah, "The second-order bias and mean
squared error of nonlinear estimators", Journal of Econometrics 75(2), 1996,
369-395, and Y. Bao and A. Ullah, "The second-order bias and mean squared
error of estimators in time-series models", Journal of Econometrics 140(2),
2007, 650-669. The procedure is written out in full below.

At horizon h >= 1 the response of variable k to shock j in state s is
sum_m beta_h[first lag of m in s][k] d[m][j], the first-lag coefficients of
that horizon's regression times the shock matrix d; at horizon 0 it is d.
Write g for this map from coefficients to responses. Each response is taken
to be a function of its own horizon's coefficients only, so d is held as
given: g is then linear, no derivative is
needed, the bias at horizon 0 is 0, and the bias of d is not estimated.

The simulation bias comes from M independent replications of one
model at the sample length. At every horizon, regression.h's
ols_replication_bias gives the bias of the coefficients, b_beta =
-H_hat^-1 C_hat, from each replication's LpRegressions; the response bias is
g(b_beta) with d at d_bar, the mean of the replications' d.

The bias of one series, b_d, comes from the circular block
bootstrap of that series alone, beta_d being its fitted coefficients.

- Every horizon's regression is fitted again on exactly the rows resampled,
  keeping its residuals u and the rows of (x'x)^-1 of the first-lag
  coefficients (regression.h's OlsBootstrap).
- The block length l is the median, a half rounded up, of the Politis-White
  length (random/block_bootstrap.h) of every series
  q_(t,a) = x_(t,a) (x_t' beta_d - y_(t,k)) = -x_(t,a) u_(t,k), row t's
  contribution to the estimating equation of coefficient a in equation k,
  over every horizon, equation and first-lag coefficient, each on its
  horizon's rows. A series with no variance is left out.
- A draw, with W the diagonal matrix of how many times it takes each row,
  gives the coefficients beta* and the first-order term
  L* = beta_d + (x'x)^-1 x' W u. The summand is
  g(beta*) - g(L*). A draw whose x' W x has no Cholesky factor is drawn
  again and counted.
- b_d is the summand's mean over B draws. B starts at options.step and grows
  by options.step until, for every response, the summand's standard
  deviation over the draws divided by sqrt(B) is at most options.tolerance
  times the standard deviation of g(beta*), or B reaches options.max_draws.

g(L*) - g(beta_d) has bootstrap mean zero, so subtracting it lowers the
variance of b_d without changing its mean. The two conditions for that hold
by construction: every row's expected count under the circular block
bootstrap is 1, and beta_d is the least squares fit on exactly the rows
resampled. The weight of the state-dependent model is the fit's fz, computed
once on the series and carried with each row.

The rows convention of the spec decides the draws:

- LP_ROWS_PER_HORIZON: each horizon is drawn separately on its own rows, the
  horizons one after another from the same random stream;
- LP_ROWS_COMMON: every horizon is on the last horizon's rows, and one draw
  serves every horizon.

Not implemented: a sensitivity check at block lengths l - 2 to
l + 2.
*/

typedef struct {
    double tolerance; /* largest Monte Carlo standard error of b_d, in standard deviations of g(beta*); default 0.01 */
    int step; /* draws in the first batch and in every later one; default 500 */
    int max_draws; /* B at which the bootstrap stops when the rule is not met; default 100000 */
    int max_redrawn; /* draws without a Cholesky factor after which the series is given up; default 1000 */
} LpBootstrapOptions;

static inline LpBootstrapOptions lp_bootstrap_default_options(void) {
    return (LpBootstrapOptions){ 0.01, 500, 100000, 1000 };
}

/* The simulation bias of each response, K x (hor + 1) x K like the fit's
   responses. status 0, or the first horizon at which some replication's
   regression was not of full rank or H_hat had no Cholesky factor, with the
   tensors empty. */
typedef struct {
    int status;
    Tensor irf_lin_bias;
} LpLinSimulationBias;

typedef struct {
    int status;
    Tensor irf_s1_bias, irf_s2_bias;
} LpNlSimulationBias;

/* b_d of each response, K x (hor + 1) x K, with the block length l, the
   draws B, the draws redrawn and whether the stopping rule was met. status 0;
   -1 when the data held a NaN or an infinity; k > 0 when column k of the data
   design is numerically dependent on the ones before it at some horizon;
   -2 when more than options.max_redrawn draws had no Cholesky factor. The
   tensors are empty when status is not 0. */
typedef struct {
    int status;
    Tensor irf_lin_bias;
    int l, B, redrawn, rule_met;
} LpLinBootstrapBias;

typedef struct {
    int status;
    Tensor irf_s1_bias, irf_s2_bias;
    int l, B, redrawn, rule_met;
} LpNlBootstrapBias;

static inline void lp_lin_simulation_bias_free(LpLinSimulationBias *bias) {
    tensor_free(bias->irf_lin_bias);
    *bias = (LpLinSimulationBias){0};
}

static inline void lp_nl_simulation_bias_free(LpNlSimulationBias *bias) {
    tensor_free(bias->irf_s1_bias);
    tensor_free(bias->irf_s2_bias);
    *bias = (LpNlSimulationBias){0};
}

static inline void lp_lin_bootstrap_bias_free(LpLinBootstrapBias *bias) {
    tensor_free(bias->irf_lin_bias);
    *bias = (LpLinBootstrapBias){0};
}

static inline void lp_nl_bootstrap_bias_free(LpNlBootstrapBias *bias) {
    tensor_free(bias->irf_s1_bias);
    tensor_free(bias->irf_s2_bias);
    *bias = (LpNlBootstrapBias){0};
}

static inline int _lp_compare_int(const void *a, const void *b) {
    int x = *(const int*)a, y = *(const int*)b;
    return (x > y) - (x < y);
}

/* The median of count integers, a half rounded up, the rule used here for
   combining the block lengths of many series. Sorts values. */
static inline int _lp_block_length_median(int *values, int count) {
    assert(count >= 1);
    qsort(values, (size_t)count, sizeof(int), _lp_compare_int);
    if (count % 2) return values[count / 2];
    return (values[count / 2 - 1] + values[count / 2] + 1) / 2;
}

/* The simulation bias of count state blocks whose first lags start at
   blocks[c], into out[c]. Returns the status. */
static inline int _lp_simulation_bias(const LpRegressions *replications, int M, int K, int hor,
                                      const int *blocks, int count, Tensor *out) {
    assert(M >= 2 && "lp simulation bias: at least two replications");
    double *d_bar = (double*)calloc((size_t)K * K, sizeof(double));
    Mat *H_T = (Mat*)malloc((size_t)M * sizeof(Mat)), *beta = (Mat*)malloc((size_t)M * sizeof(Mat));
    assert(d_bar && H_T && beta);
    for (int r = 0; r < M; r++) {
        assert(replications[r].status == 0 && replications[r].beta.shape[0] == hor && replications[r].beta.shape[2] == K
               && replications[r].d.d && replications[r].d.r == K && "lp simulation bias: a replication of another shape, without regressions or without d");
        for (int a = 0; a < K; a++)
            for (int j = 0; j < K; j++) d_bar[a * K + j] += (double)AT(replications[r].d, a, j) / M;
    }
    for (int c = 0; c < count; c++) out[c] = tensor_zeros(K, hor + 1, K);
    int status = 0;
    for (int h = 1; h <= hor && !status; h++) {
        int full_rank = 1;
        for (int r = 0; r < M; r++) {
            full_rank = full_rank && replications[r].ols_status[h - 1] == 0;
            H_T[r] = lp_regressions_H_T(&replications[r], h);
            beta[r] = lp_regressions_beta(&replications[r], h);
        }
        int info = 0;
        Mat b_beta = full_rank ? ols_replication_bias(H_T, beta, M, &info) : (Mat){0};
        if (!full_rank || info) { status = h; break; }
        for (int c = 0; c < count; c++)
            for (int k = 0; k < K; k++)
                for (int j = 0; j < K; j++) {
                    double sum = 0;
                    for (int m = 0; m < K; m++) sum += (double)AT(b_beta, blocks[c] + m, k) * d_bar[m * K + j];
                    TAT3(out[c], k, h, j) = (mreal)sum;
                }
        mat_free(b_beta);
    }
    if (status)
        for (int c = 0; c < count; c++) { tensor_free(out[c]); out[c] = (Tensor){0}; }
    free(d_bar); free(H_T); free(beta);
    return status;
}

/* The simulation bias of lp_lin's responses, irf_lin_mean, from M
   replications at spec: replications[r] = lp_lin_regressions(y_r, spec), each
   with status 0 and a d. */
static inline LpLinSimulationBias lp_lin_simulation_bias(const LpRegressions *replications, int M, LpSpec spec) {
    _lp_check_spec(&spec);
    int blocks[1] = { 1 };
    LpLinSimulationBias bias = {0};
    for (int r = 0; r < M; r++)
        assert(replications[r].beta.shape[1] == 1 + spec.K * spec.lags_endog_lin && "lp_lin_simulation_bias: regressions of another model");
    bias.status = _lp_simulation_bias(replications, M, spec.K, spec.hor, blocks, 1, &bias.irf_lin_bias);
    return bias;
}

/* The simulation bias of both states' responses, irf_s1_mean and
   irf_s2_mean, from M replications at spec: replications[r] =
   lp_nl_regressions(y_r, fit_r.fz, spec), fit_r the state-dependent fit of
   replication r by lp_nl or lp_nl_causal, each with status 0 and a d. */
static inline LpNlSimulationBias lp_nl_simulation_bias(const LpRegressions *replications, int M, LpNlSpec spec) {
    _lp_check_spec(&spec.lin);
    int K = spec.lin.K, p = spec.lags_endog_nl, blocks[2] = { 1, 1 + K * p };
    LpNlSimulationBias bias = {0};
    for (int r = 0; r < M; r++)
        assert(replications[r].beta.shape[1] == 1 + 2 * K * p && "lp_nl_simulation_bias: regressions of another model");
    Tensor out[2];
    bias.status = _lp_simulation_bias(replications, M, K, spec.lin.hor, blocks, 2, out);
    bias.irf_s1_bias = out[0];
    bias.irf_s2_bias = out[1];
    return bias;
}

/* What the draws of one series' bootstrap share: the data fits, one per
   horizon or one for every horizon on common rows; the f first-lag
   coefficients the responses read and their rows in a draw's delta; the
   shock matrix; one draw's buffers; and the running sums, over the draws, of
   the summand g(beta*) - g(L*) and of the spread g(beta*) - g(beta_d) of
   every response at horizons 1..hor, with their squares. */
typedef struct {
    int status; /* the data fits', as in the result types */
    int K, hor, count, f, common, n_fits, entries;
    int *columns; /* the f first-lag coefficients, state by state */
    const int *delta_row; /* each one's row in delta: columns per horizon, 0..f-1 on common rows */
    OlsBootstrap *fits;
    Mat d, delta, linear;
    int *rows, *counts;
    double *summand_sum, *summand_squares, *spread_sum, *spread_squares;
} _LpBootstrap;

static inline void _lp_bootstrap_free(_LpBootstrap *b) {
    for (int i = 0; i < b->n_fits; i++) ols_bootstrap_free(&b->fits[i]);
    free(b->fits); free(b->columns); free(b->rows); free(b->summand_sum);
    mat_free(b->delta); mat_free(b->linear);
    *b = (_LpBootstrap){0};
}

/* The data fits of a design whose blocks of first lags start at blocks[c],
   with y_t' in the rows of response: horizon h on the first rows - h + 1
   rows, or every horizon on the first rows - hor + 1 with horizon h's
   targets in columns (h - 1) K .. h K - 1. status is the first fit's that
   is not 0, with nothing else allocated. */
static inline _LpBootstrap _lp_bootstrap_new(Mat design, Mat response, int hor, const int *blocks, int count, LpRows rows,
                                            Mat d) {
    const int K = response.c, m = design.r, n = design.c, f = count * K, smallest = m - hor + 1;
    _LpBootstrap b = {0};
    b.K = K; b.hor = hor; b.count = count; b.f = f; b.d = d;
    b.common = rows == LP_ROWS_COMMON;
    b.n_fits = b.common ? 1 : hor;
    b.entries = count * hor * K * K;
    b.columns = (int*)malloc(2 * (size_t)f * sizeof(int));
    b.fits = (OlsBootstrap*)calloc((size_t)b.n_fits, sizeof(OlsBootstrap));
    assert(b.columns && b.fits);
    for (int c = 0; c < count; c++)
        for (int k = 0; k < K; k++) b.columns[c * K + k] = blocks[c] + k;
    for (int r = 0; r < f; r++) b.columns[f + r] = r;
    b.delta_row = b.common ? b.columns + f : b.columns;
    if (b.common) {
        Mat targets = _mat_alloc(smallest, K * hor);
        for (int t = 0; t < smallest; t++)
            for (int h = 1; h <= hor; h++)
                for (int k = 0; k < K; k++) AT(targets, t, (h - 1) * K + k) = AT(response, t + h - 1, k);
        b.fits[0] = ols_bootstrap_new(mat_slice(design, 0, smallest, 0, n), targets, b.columns, f);
        b.status = b.fits[0].status;
        mat_free(targets);
    } else
        for (int h = 1; h <= hor && !b.status; h++) {
            b.fits[h - 1] = ols_bootstrap_new(mat_slice(design, 0, m - h + 1, 0, n), mat_slice(response, h - 1, m, 0, K), b.columns, f);
            b.status = b.fits[h - 1].status;
        }
    if (b.status) {
        int status = b.status;
        _lp_bootstrap_free(&b);
        b.status = status;
        return b;
    }
    const int q = b.common ? K * hor : K;
    b.delta = mat_new(b.common ? f : n, q);
    b.linear = mat_new(f, q);
    b.rows = (int*)malloc(2 * (size_t)m * sizeof(int));
    b.summand_sum = (double*)calloc(4 * (size_t)b.entries, sizeof(double));
    assert(b.rows && b.summand_sum);
    b.counts = b.rows + m;
    b.summand_squares = b.summand_sum + b.entries;
    b.spread_sum = b.summand_squares + b.entries;
    b.spread_squares = b.spread_sum + b.entries;
    return b;
}

/* The block length: the median, a half rounded up, of the Politis-White
   length of -x_(t,a) u_(t,k) over every horizon, equation k and first-lag
   coefficient a, on that horizon's rows; 1 when no series has variance. */
static inline int _lp_bootstrap_block_length(const _LpBootstrap *b) {
    const int K = b->K, f = b->f;
    int *lengths = (int*)malloc((size_t)b->hor * K * f * sizeof(int)), n_lengths = 0;
    Mat z = mat_new(b->fits[0].m, 1);
    assert(lengths);
    for (int h = 1; h <= b->hor; h++) {
        const OlsBootstrap *o = &b->fits[b->common ? 0 : h - 1];
        for (int k = 0; k < K; k++)
            for (int r = 0; r < f; r++) {
                int a = b->columns[r], column = b->common ? (h - 1) * K + k : k;
                for (int t = 0; t < o->m; t++) z.d[t] = -AT(o->x, t, a) * AT(o->u, t, column);
                int length = politis_white_circular_block_length(mat_slice(z, 0, o->m, 0, 1), o->m);
                if (length > 0) lengths[n_lengths++] = length;
            }
    }
    int l = n_lengths ? _lp_block_length_median(lengths, n_lengths) : 1;
    free(lengths);
    mat_free(z);
    return l;
}

/* One draw of fit i at block length l, drawn again while x' W x has no
   Cholesky factor, each such draw counted in *redrawn, and its summand and
   spread added to the sums of the horizons the fit covers. Returns 0, or -2
   once *redrawn exceeds max_redrawn. */
static inline int _lp_bootstrap_draw(_LpBootstrap *b, int i, Rng *rng, int l, int *redrawn, int max_redrawn) {
    OlsBootstrap *o = &b->fits[i];
    for (;;) {
        circular_block_bootstrap_rows(rng, o->m, l < o->m ? l : o->m, b->rows);
        for (int t = 0; t < o->m; t++) b->counts[t] = 0;
        for (int t = 0; t < o->m; t++) b->counts[b->rows[t]]++;
        int info = b->common ? ols_bootstrap_draw_rows(o, b->counts, b->delta, b->linear)
                             : ols_bootstrap_draw(o, b->counts, b->delta, b->linear);
        if (!info) break;
        if (++*redrawn > max_redrawn) return -2;
    }
    const int K = b->K, first = b->common ? 1 : i + 1, last = b->common ? b->hor : i + 1;
    for (int g = first; g <= last; g++)
        for (int c = 0; c < b->count; c++)
            for (int k = 0; k < K; k++) {
                int column = (b->common ? (g - 1) * K : 0) + k;
                for (int j = 0; j < K; j++) {
                    double summand = 0, spread = 0;
                    for (int m = 0; m < K; m++) {
                        double change = (double)AT(b->delta, b->delta_row[c * K + m], column), shock = (double)AT(b->d, m, j);
                        spread += change * shock;
                        summand += (change - (double)AT(b->linear, c * K + m, column)) * shock;
                    }
                    size_t at = (((size_t)c * b->hor + g - 1) * K + k) * K + j;
                    b->summand_sum[at] += summand;
                    b->summand_squares[at] += summand * summand;
                    b->spread_sum[at] += spread;
                    b->spread_squares[at] += spread * spread;
                }
            }
    return 0;
}

/* Whether, after B draws, every response's Monte Carlo standard error is at
   most tolerance times the standard deviation of g(beta*). */
static inline int _lp_bootstrap_rule_met(const _LpBootstrap *b, int B, double tolerance) {
    for (int i = 0; i < b->entries; i++) {
        double mean = b->summand_sum[i] / B, spread_mean = b->spread_sum[i] / B;
        double r2 = (b->summand_squares[i] - B * mean * mean) / (B - 1);
        double s2 = (b->spread_squares[i] - B * spread_mean * spread_mean) / (B - 1);
        if (!(sqrt(fmax(r2, 0) / B) <= tolerance * sqrt(fmax(s2, 0)))) return 0;
    }
    return 1;
}

/*
The bootstrap bias of the responses of a design whose blocks of first lags
start at blocks[c] (count blocks), with y_t' in the rows of response, on the
rows the convention chooses, and the shock matrix d. b_d goes into out[c],
K x (hor + 1) x K, and the settings into *l, *B, *redrawn and *rule_met.
Returns the status of the result types above.
*/
static inline int _lp_bootstrap_bias(Mat design, Mat response, int hor, const int *blocks, int count, LpRows rows, Mat d, Rng *rng,
                                     LpBootstrapOptions options, Tensor *out, int *l, int *B, int *redrawn, int *rule_met) {
    assert(options.tolerance > 0 && options.step >= 2 && options.max_draws >= options.step && options.max_redrawn >= 0
           && "LpBootstrapOptions: tolerance > 0, step >= 2, max_draws >= step, max_redrawn >= 0");
    assert(d.r == response.c && d.c == response.c && "lp bootstrap bias: d must be K x K");
    _LpBootstrap b = _lp_bootstrap_new(design, response, hor, blocks, count, rows, d);
    int status = b.status, length = 0, draws = 0, failed = 0, met = 0;
    if (!status) {
        length = _lp_bootstrap_block_length(&b);
        while (!status && !met && draws < options.max_draws) {
            for (int step = 0; step < options.step && !status; step++)
                for (int i = 0; i < b.n_fits && !status; i++) status = _lp_bootstrap_draw(&b, i, rng, length, &failed, options.max_redrawn);
            if (status) break;
            draws += options.step;
            met = _lp_bootstrap_rule_met(&b, draws, options.tolerance);
        }
    }
    if (!status)
        for (int c = 0; c < count; c++) {
            out[c] = tensor_zeros(b.K, hor + 1, b.K);
            for (int h = 1; h <= hor; h++)
                for (int k = 0; k < b.K; k++)
                    for (int j = 0; j < b.K; j++)
                        TAT3(out[c], k, h, j) = (mreal)(b.summand_sum[(((size_t)c * hor + h - 1) * b.K + k) * b.K + j] / draws);
        }
    *l = length; *B = draws; *redrawn = failed; *rule_met = met;
    _lp_bootstrap_free(&b);
    return status;
}
/*
b_d of lp_lin's responses on the series y (K x T, possibly a view) at spec,
by the circular block bootstrap of y alone, with d held at the fit's,
lp_lin(y, spec).d. spec.rows chooses a draw per horizon or one draw for all.
rng is the stream every draw comes from, so a result is reproducible from its
seed. Free with lp_lin_bootstrap_bias_free.
*/
static inline LpLinBootstrapBias lp_lin_bootstrap_bias(Mat y, LpSpec spec, Mat d, Rng *rng, LpBootstrapOptions options) {
    LpLinBootstrapBias bias = {0};
    if (!_lp_lin_data_is_finite(y, &spec) || !mat_all_finite(d)) {
        bias.status = -1;
        return bias;
    }
    int p = spec.lags_endog_lin;
    Mat design = _var_design(y, p), response = _var_response(y, p);
    int blocks[1] = { 1 };
    bias.status = _lp_bootstrap_bias(design, response, spec.hor, blocks, 1, spec.rows, d, rng, options, &bias.irf_lin_bias,
                                     &bias.l, &bias.B, &bias.redrawn, &bias.rule_met);
    mat_free(design); mat_free(response);
    return bias;
}

/*
b_d of both states' responses on the series y at spec, with the weight fz and
d of the state-dependent fit of y (lp_nl or lp_nl_causal): the weight is data
computed once on the series, and every bootstrap row carries its own. As
lp_lin_bootstrap_bias otherwise; status -1 also when fz holds a NaN or an
infinity on the sample's periods.
*/
static inline LpNlBootstrapBias lp_nl_bootstrap_bias(Mat y, Mat fz, LpNlSpec spec, Mat d, Rng *rng, LpBootstrapOptions options) {
    LpNlBootstrapBias bias = {0};
    if (!_lp_nl_data_is_finite(y, fz, &spec) || !mat_all_finite(d)) {
        bias.status = -1;
        return bias;
    }
    int K = spec.lin.K, p = spec.lags_endog_nl;
    Mat design, response;
    _lp_nl_design(y, fz, &spec, &design, &response);
    int blocks[2] = { 1, 1 + K * p };
    Tensor out[2] = { {0}, {0} };
    bias.status = _lp_bootstrap_bias(design, response, spec.lin.hor, blocks, 2, spec.lin.rows, d, rng, options, out, &bias.l,
                                     &bias.B, &bias.redrawn, &bias.rule_met);
    bias.irf_s1_bias = out[0];
    bias.irf_s2_bias = out[1];
    mat_free(design); mat_free(response);
    return bias;
}

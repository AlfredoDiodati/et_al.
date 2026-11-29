#pragma once
#include "lp_nl.h"
#include "../random/block_bootstrap.h"

/*
The finite-sample bias of local projection impulse responses, for the linear
model of lp/lp.h and both states of the state-dependent model of lp/lp_nl.h
and lp/lp_nl_causal.h, by the procedure of "Bias-corrected IRF matching in
the Model Confidence Set", docs/bias_expansion_requirements.md of the
scoredriven_validation project, Sections 5 and 6; the papers it builds on
are cited in docs/LP_BIAS_DOCUMENTATION.md.

At horizon h >= 1 the response of variable k to shock j in state s is
sum_m beta_h[first lag of m in s][k] d[m][j], the first-lag coefficients of
that horizon's regression times the shock matrix d; at horizon 0 it is d.
Write g for this map from coefficients to responses. Section 1 of the
document takes each response to be a function of its own horizon's
coefficients only, so d is held as given: g is then linear, no derivative is
needed, the bias at horizon 0 is 0, and the bias of d is not estimated.

The simulation bias (Section 5) comes from M independent replications of one
model at the sample length. At every horizon, regression.h's
ols_replication_bias gives the bias of the coefficients, b_beta =
-H_hat^-1 C_hat, from each replication's LpRegressions; the response bias is
g(b_beta) with d at d_bar, the mean of the replications' d.

The bias of one series, b_d (Section 6), comes from the circular block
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
  L* = beta_d + (x'x)^-1 x' W u of eq. (6.1). The summand of eq. (6.2) is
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
  serves every horizon, as Section 6 of the document states it.

Not implemented: the document's sensitivity check at block lengths l - 2 to
l + 2.

See docs/LP_BIAS_DOCUMENTATION.md.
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

/* The median of count integers, a half rounded up, the document's rule for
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
        for (int r = 0; r < M && !status; r++)
            if (replications[r].ols_status[h - 1] != 0) status = h;
        if (status) break;
        for (int r = 0; r < M; r++) {
            H_T[r] = lp_regressions_H_T(&replications[r], h);
            beta[r] = lp_regressions_beta(&replications[r], h);
        }
        int info;
        Mat b_beta = ols_replication_bias(H_T, beta, M, &info);
        if (info) { status = h; break; }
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

/* One circular block draw of m rows at block length min(l, m), as counts. */
static inline void _lp_draw_counts(Rng *rng, int m, int l, int *rows, int *counts) {
    circular_block_bootstrap_rows(rng, m, l < m ? l : m, rows);
    for (int i = 0; i < m; i++) counts[i] = 0;
    for (int i = 0; i < m; i++) counts[rows[i]]++;
}

/*
The bootstrap of the regressions of a design whose blocks of first lags
start at blocks[c] (count blocks), with response y_t' in the rows of
response, the rows of horizon h being the first rows - h + 1 (per horizon)
or the first rows - hor + 1 (common), and the shock matrix d. b_d goes into
out[c], K x (hor + 1) x K, and the settings into *l, *B, *redrawn and
*rule_met. Returns the status of the result types above.
*/
static inline int _lp_bootstrap_bias(Mat design, Mat response, int hor, const int *blocks, int count, LpRows rows_convention,
                                     Mat d, Rng *rng, LpBootstrapOptions options, Tensor *out, int *l, int *B, int *redrawn,
                                     int *rule_met) {
    assert(options.tolerance > 0 && options.step >= 2 && options.max_draws >= options.step && options.max_redrawn >= 0
           && "LpBootstrapOptions: tolerance > 0, step >= 2, max_draws >= step, max_redrawn >= 0");
    const int K = response.c, rows = design.r, f = count * K, common = rows_convention == LP_ROWS_COMMON;
    const int smallest = rows - hor + 1, n_objects = common ? 1 : hor, q = common ? K * hor : K;
    assert(d.r == K && d.c == K && "lp bootstrap bias: d must be K x K");
    int *columns = (int*)malloc((size_t)f * sizeof(int));
    OlsBootstrap *objects = (OlsBootstrap*)calloc((size_t)n_objects, sizeof(OlsBootstrap));
    assert(columns && objects);
    for (int c = 0; c < count; c++)
        for (int m = 0; m < K; m++) columns[c * K + m] = blocks[c] + m;

    /* The data fit of every horizon: one per horizon, or one for all on the
       common rows with horizon h's targets in columns (h - 1) K .. h K - 1. */
    int status = 0;
    if (common) {
        Mat targets = _mat_alloc(smallest, K * hor);
        for (int t = 0; t < smallest; t++)
            for (int h = 1; h <= hor; h++)
                for (int k = 0; k < K; k++) AT(targets, t, (h - 1) * K + k) = AT(response, t + h - 1, k);
        objects[0] = ols_bootstrap_new(mat_slice(design, 0, smallest, 0, design.c), targets, columns, f);
        status = objects[0].status;
        mat_free(targets);
    } else
        for (int h = 1; h <= hor && !status; h++) {
            int m = rows - h + 1;
            objects[h - 1] = ols_bootstrap_new(mat_slice(design, 0, m, 0, design.c), mat_slice(response, h - 1, rows, 0, K),
                                               columns, f);
            status = objects[h - 1].status;
        }

    double *summand_sum = NULL;
    int *draw_rows = NULL;
    Mat z = {0}, delta = {0}, linear = {0};
    if (!status) {
        /* the block length */
        int n_series = hor * K * f, n_lengths = 0;
        int *lengths = (int*)malloc((size_t)n_series * sizeof(int));
        z = mat_new(rows, 1);
        assert(lengths);
        for (int h = 1; h <= hor; h++) {
            const OlsBootstrap *o = &objects[common ? 0 : h - 1];
            for (int k = 0; k < K; k++)
                for (int r = 0; r < f; r++) {
                    int a = columns[r], column = common ? (h - 1) * K + k : k;
                    for (int t = 0; t < o->m; t++) z.d[t] = -AT(o->x, t, a) * AT(o->u, t, column);
                    int length = politis_white_circular_block_length(mat_slice(z, 0, o->m, 0, 1), o->m);
                    if (length > 0) lengths[n_lengths++] = length;
                }
        }
        *l = n_lengths ? _lp_block_length_median(lengths, n_lengths) : 1;
        free(lengths);

        /* the draws */
        const int entries = count * hor * K * K;
        summand_sum = (double*)calloc(4 * (size_t)entries, sizeof(double));
        draw_rows = (int*)malloc(2 * (size_t)rows * sizeof(int));
        assert(summand_sum && draw_rows);
        double *summand_squares = summand_sum + entries, *spread_sum = summand_squares + entries, *spread_squares = spread_sum + entries;
        int *counts = draw_rows + rows;
        delta = mat_new(common ? f : design.c, q);
        linear = mat_new(f, q);
        *B = 0; *redrawn = 0; *rule_met = 0;
        while (*B < options.max_draws && !*rule_met && !status) {
            for (int step = 0; step < options.step && !status; step++) {
                for (int h = 1; h <= (common ? 1 : hor) && !status; h++) {
                    OlsBootstrap *o = &objects[h - 1];
                    int info;
                    do {
                        _lp_draw_counts(rng, o->m, *l, draw_rows, counts);
                        info = common ? ols_bootstrap_draw_rows(o, counts, delta, linear) : ols_bootstrap_draw(o, counts, delta, linear);
                        if (info && ++*redrawn > options.max_redrawn) status = -2;
                    } while (info && !status);
                    if (status) break;
                    /* the summand g(beta*) - g(L*) and the spread g(beta*) - g(beta_d) of
                       every response this draw covers */
                    for (int g = common ? 1 : h; g <= (common ? hor : h); g++)
                        for (int c = 0; c < count; c++)
                            for (int k = 0; k < K; k++) {
                                int column = common ? (g - 1) * K + k : k;
                                for (int j = 0; j < K; j++) {
                                    double summand = 0, spread = 0;
                                    for (int m = 0; m < K; m++) {
                                        double change = (double)AT(delta, common ? c * K + m : blocks[c] + m, column);
                                        double shock = (double)AT(d, m, j);
                                        spread += change * shock;
                                        summand += (change - (double)AT(linear, c * K + m, column)) * shock;
                                    }
                                    size_t at = (((size_t)c * hor + g - 1) * K + k) * K + j;
                                    summand_sum[at] += summand;
                                    summand_squares[at] += summand * summand;
                                    spread_sum[at] += spread;
                                    spread_squares[at] += spread * spread;
                                }
                            }
                }
            }
            if (status) break;
            *B += options.step;
            *rule_met = 1;
            for (int i = 0; i < entries && *rule_met; i++) {
                double mean = summand_sum[i] / *B, spread_mean = spread_sum[i] / *B;
                double r2 = (summand_squares[i] - *B * mean * mean) / (*B - 1);
                double s2 = (spread_squares[i] - *B * spread_mean * spread_mean) / (*B - 1);
                *rule_met = sqrt(fmax(r2, 0) / *B) <= options.tolerance * sqrt(fmax(s2, 0));
            }
        }
        if (!status)
            for (int c = 0; c < count; c++) {
                out[c] = tensor_zeros(K, hor + 1, K);
                for (int h = 1; h <= hor; h++)
                    for (int k = 0; k < K; k++)
                        for (int j = 0; j < K; j++)
                            TAT3(out[c], k, h, j) = (mreal)(summand_sum[(((size_t)c * hor + h - 1) * K + k) * K + j] / *B);
            }
    }
    for (int i = 0; i < n_objects; i++) ols_bootstrap_free(&objects[i]);
    free(objects); free(columns); free(summand_sum); free(draw_rows);
    mat_free(z); mat_free(delta); mat_free(linear);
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
    _lp_check_spec(&spec);
    int K = spec.K, p = spec.lags_endog_lin;
    assert(y.r == K && "lp_lin_bootstrap_bias: y must be K x T");
    assert(_lp_check_length(y.c, p, 1 + K * p, spec.hor) && "lp_lin_bootstrap_bias: too few periods for the last horizon");
    LpLinBootstrapBias bias = {0};
    if (!mat_all_finite(y) || !mat_all_finite(d)) {
        bias.status = -1;
        return bias;
    }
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
    _lp_check_spec(&spec.lin);
    int K = spec.lin.K, p = spec.lags_endog_nl, T = y.c;
    int first = p > spec.lag_switching ? p : spec.lag_switching;
    assert(p >= 1 && y.r == K && fz.r == T && fz.c == 1 && "lp_nl_bootstrap_bias: y is K x T and fz T x 1");
    assert(_lp_check_length(T, first, 1 + 2 * K * p, spec.lin.hor) && "lp_nl_bootstrap_bias: too few periods for the last horizon");
    LpNlBootstrapBias bias = {0};
    int finite = mat_all_finite(y) && mat_all_finite(d);
    for (int t = first; t < T && finite; t++) finite = !MISNAN(AT(fz, t, 0)) && !MISINF(AT(fz, t, 0));
    if (!finite) {
        bias.status = -1;
        return bias;
    }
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

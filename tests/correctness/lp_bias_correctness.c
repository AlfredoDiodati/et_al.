#include "../../lp/lp_bias.h"
#include "../../lp/lp_nl_causal.h"
#include "lp_long_double_reference.h"
#include <sys/stat.h>

/* lp/lp_bias.h, and the two things it added to lp/: the rows convention of
   LpSpec and the regressions of every horizon in full (LpRegressions). Does
   each compute what its definition says, on both rows conventions?

   1. Regressions. For lp_lin and lp_nl on 3 AR(0.7) series of 120 periods
      (random_walks, rng_new(20261220, 0)), 2 lags, 6 horizons, both rows
      conventions: every coefficient against the long double reference of
      lp_long_double_reference.h on the same rows, within 1e-11 of the largest
      coefficient of its horizon; x'x / T_h against long double within 1e-12
      of its largest entry; the first-lag rows times d against the fit's
      responses within 1e-12. Common rows: horizon 6's coefficients equal the
      per-horizon ones, whose rows are the same; d equals var_fit's on y up to
      T - hor, for lp_lin and for lp_nl fitted alone.
   2. The cache records the rows: a common-rows fit is refused for a
      per-horizon spec, and a file with no "rows" field, as written before it
      existed, loads as per-horizon.
   3. Simulation bias against the empirical bias, and the d the regressions
      carry against the fits' d, within 1e-12. A VAR(1) in 2 variables,
      A = [0.5 0.1; 0 0.4], standard normal errors, 100 periods after 50 of
      burn-in, rng_new(20261221, r) for replication r; lp_lin with 1 lag, 3
      horizons, unit shocks, per-horizon rows, whose first-lag block at
      horizon h has the pseudo-true value A^h. With d held at the mean d_bar
      of all 10,000 replications' d, the empirical bias of each response is
      the mean of the replications' first-lag blocks times d_bar minus A^h
      d_bar; the formula is lp_lin_simulation_bias on 10 batches of 1,000.
      Pass: within 4 combined standard errors plus 10 percent of the
      empirical bias. lp_nl_simulation_bias's two states are checked against
      ols_replication_bias composed by hand; a replication rank deficient at
      horizon 2 gives status 2.
   4. The bootstrap against a brute-force implementation written here: the
      same draws from the same seed, every draw's rows gathered and solved in
      long double, L* = beta_d + (x'x)^-1 x' W u in long double, the summand
      g(beta*) - g(L*) averaged over B = 40 draws (step 40, max_draws 40).
      lp_lin per horizon and lp_nl_causal on common rows, 2 variables, 1 lag,
      3 horizons, 80 periods: the block length equal, b_d within 1e-12 of its
      largest entry.
   5. Bootstrap properties: horizon 0 is 0, B is a multiple of the step, the
      rule is met; a strided view of y gives the same estimate; a NaN gives
      status -1, two proportional variables a positive status, both with
      empty tensors; a variable that is zero but in one period gives draws
      without a Cholesky factor, counted in redrawn, and status -2 when
      max_redrawn is 0. */

static LpSpec lin_spec(int K, int p, int hor, LpRows rows) {
    return (LpSpec){ K, p, hor, LP_SHOCK_UNIT, VAR_SIGMA_ML, rows };
}

static LpNlSpec nl_spec(int K, int p, int hor, LpRows rows) {
    return (LpNlSpec){ lin_spec(K, p, hor, rows), p, 1, 1, 1600, 2, 1 };
}

static double tensor_gap(Tensor a, Tensor b) {
    double scale = 0, gap = 0;
    for (size_t i = 0; i < tensor_size(b); i++) {
        scale = fmax(scale, fabs((double)b.d[i]));
        gap = fmax(gap, fabs((double)a.d[i] - (double)b.d[i]));
    }
    return gap / (scale > 0 ? scale : 1);
}

static double mat_gap(Mat a, Mat b) {
    double scale = 0, gap = 0;
    for (int i = 0; i < b.r; i++)
        for (int j = 0; j < b.c; j++) {
            scale = fmax(scale, fabs((double)AT(b, i, j)));
            gap = fmax(gap, fabs((double)AT(a, i, j) - (double)AT(b, i, j)));
        }
    return gap / (scale > 0 ? scale : 1);
}

/* The regressions of one model on one rows convention against the long
   double reference, and the responses rebuilt from them against the fit's. */
static void check_regressions(Mat y, int first, int p, const mreal *weight, int hor, LpRows rows, const LpRegressions *got,
                              Mat d, const Tensor *responses, int count, const char *label) {
    long double *design, *response;
    int n, K = y.r, T = y.c, all = T - first;
    reference_design(y, first, p, weight, &design, &response, &n);
    double worst_beta = 0, worst_H = 0, worst_response = 0;
    long double *shifted = malloc((size_t)all * K * sizeof(long double)), *beta = malloc((size_t)n * K * sizeof(long double));
    for (int h = 1; h <= hor; h++) {
        int m = rows == LP_ROWS_COMMON ? all - hor + 1 : all - h + 1;
        for (int r = 0; r < m; r++)
            for (int k = 0; k < K; k++) shifted[r * K + k] = response[(size_t)(r + h - 1) * K + k];
        reference_ols(design, shifted, m, n, K, beta);
        Mat b = lp_regressions_beta(got, h), H = lp_regressions_H_T(got, h);
        double scale = 0, gap = 0, H_scale = 0, H_gap = 0;
        for (int i = 0; i < n * K; i++) {
            scale = fmax(scale, fabsl(beta[i]));
            gap = fmax(gap, fabsl((long double)b.d[i] - beta[i]));
        }
        for (int a = 0; a < n; a++)
            for (int c = 0; c < n; c++) {
                long double s = 0;
                for (int r = 0; r < m; r++) s += design[(size_t)r * n + a] * design[(size_t)r * n + c];
                s /= m;
                H_scale = fmax(H_scale, fabsl(s));
                H_gap = fmax(H_gap, fabsl((long double)AT(H, a, c) - s));
            }
        worst_beta = fmax(worst_beta, gap / scale);
        worst_H = fmax(worst_H, H_gap / H_scale);
        for (int c = 0; c < count; c++) {
            int block = c == 0 ? 1 : 1 + K * p;
            double r_scale = 0, r_gap = 0;
            for (int k = 0; k < K; k++)
                for (int j = 0; j < K; j++) {
                    double sum = 0;
                    for (int l = 0; l < K; l++) sum += (double)AT(b, block + l, k) * (double)AT(d, l, j);
                    r_scale = fmax(r_scale, fabs((double)TAT3(responses[c], k, h, j)));
                    r_gap = fmax(r_gap, fabs(sum - (double)TAT3(responses[c], k, h, j)));
                }
            worst_response = fmax(worst_response, r_gap / (r_scale > 0 ? r_scale : 1));
        }
    }
    printf("  %s: coefficients %.2e, x'x / T_h %.2e, responses from them %.2e\n", label, worst_beta, worst_H, worst_response);
    CHECK(worst_beta <= 1e-11, "%s: coefficients %.3e from the long double reference", label, worst_beta);
    CHECK(worst_H <= 1e-12, "%s: x'x / T_h %.3e from the long double reference", label, worst_H);
    CHECK(worst_response <= 1e-12, "%s: responses rebuilt from the coefficients %.3e from the fit's", label, worst_response);
    free(design); free(response); free(shifted); free(beta);
}

static void test_regressions(void) {
    puts("regressions of every horizon, both rows conventions");
    const int K = 3, p = 2, hor = 6, T = 120;
    Rng rng = rng_new(20261220, 0);
    Mat y = random_walks(&rng, K, T), switching = mat_new(T, 1);
    for (int t = 0; t < T; t++) AT(switching, t, 0) = (mreal)(t ? (double)AT(switching, t - 1, 0) + rng_normal(&rng) : 0);
    LpRegressions per_horizon[2] = { {0}, {0} };
    for (int rows = 0; rows < 2; rows++) {
        LpLinFit lin = lp_lin(y, lin_spec(K, p, hor, (LpRows)rows));
        LpRegressions lin_regressions = lp_lin_regressions(y, lin_spec(K, p, hor, (LpRows)rows));
        CHECK(lin_regressions.status == 0, "lp_lin_regressions status %d", lin_regressions.status);
        check_regressions(y, p, p, NULL, hor, (LpRows)rows, &lin_regressions, lin.d, &lin.irf_lin_mean, 1,
                          rows ? "lp_lin, common rows" : "lp_lin, per horizon");

        LpNlFit nl = lp_nl(y, switching, nl_spec(K, p, hor, (LpRows)rows));
        LpRegressions nl_regressions = lp_nl_regressions(y, nl.fz, nl_spec(K, p, hor, (LpRows)rows));
        Tensor states[2] = { nl.irf_s1_mean, nl.irf_s2_mean };
        check_regressions(y, p, p, nl.fz.d, hor, (LpRows)rows, &nl_regressions, nl.d, states, 2,
                          rows ? "lp_nl, common rows" : "lp_nl, per horizon");
        if (rows == LP_ROWS_COMMON) {
            double last = mat_gap(lp_regressions_beta(&lin_regressions, hor), lp_regressions_beta(&per_horizon[0], hor));
            double last_nl = mat_gap(lp_regressions_beta(&nl_regressions, hor), lp_regressions_beta(&per_horizon[1], hor));
            VarFit var = var_fit(mat_slice(y, 0, K, 0, T - hor + 1), (VarSpec){ K, p, VAR_SIGMA_ML });
            Mat d_var = var_shock_matrix(&var.model);
            double d_gap = mat_gap(lin.d, d_var), d_nl_gap = mat_gap(nl.d, d_var);
            printf("  common rows: horizon %d against per horizon %.2e (lp_lin) %.2e (lp_nl); d against var_fit up to "
                   "T - hor %.2e (lp_lin) %.2e (lp_nl)\n", hor, last, last_nl, d_gap, d_nl_gap);
            CHECK(last <= 1e-12 && last_nl <= 1e-12, "the last horizon differs between the conventions");
            CHECK(d_gap <= 1e-10 && d_nl_gap <= 1e-10, "d on common rows: %.3e, %.3e", d_gap, d_nl_gap);
            mat_free(d_var);
            var_fit_free(&var);
            lp_regressions_free(&lin_regressions);
            lp_regressions_free(&nl_regressions);
        } else {
            per_horizon[0] = lin_regressions;
            per_horizon[1] = nl_regressions;
        }
        lp_lin_fit_free(&lin);
        lp_nl_fit_free(&nl);
    }
    lp_regressions_free(&per_horizon[0]);
    lp_regressions_free(&per_horizon[1]);
    mat_free(y); mat_free(switching);
}

static void test_cache_rows(void) {
    puts("the cache records the rows convention");
    const char *path = "out/lp_bias_correctness_cache.json";
    mkdir("out", 0777);
    Rng rng = rng_new(20261220, 1);
    Mat y = random_walks(&rng, 2, 60);
    LpBands none = {0};
    LpLinFit common = lp_lin(y, lin_spec(2, 1, 3, LP_ROWS_COMMON)), loaded = {0};
    lp_lin_save_fit(&common, y, path);
    CHECK(lp_lin_load_fit(&loaded, y, lin_spec(2, 1, 3, LP_ROWS_COMMON), none, path) == 1, "a common-rows fit does not load");
    CHECK(lp_lin_load_fit(&loaded, y, lin_spec(2, 1, 3, LP_ROWS_PER_HORIZON), none, path) == 0,
          "a common-rows fit loads for a per-horizon spec");
    LpLinFit per_horizon = lp_lin(y, lin_spec(2, 1, 3, LP_ROWS_PER_HORIZON));
    lp_lin_save_fit(&per_horizon, y, path);
    replace_in_file(path, "\"rows\":", "\"rows_absent\":");
    CHECK(lp_lin_load_fit(&loaded, y, lin_spec(2, 1, 3, LP_ROWS_PER_HORIZON), none, path) == 1,
          "a file without rows does not load as per horizon");
    CHECK(lp_lin_load_fit(&loaded, y, lin_spec(2, 1, 3, LP_ROWS_COMMON), none, path) == 0,
          "a file without rows loads as common rows");
    remove(path);
    lp_lin_fit_free(&common); lp_lin_fit_free(&per_horizon); lp_lin_fit_free(&loaded);
    mat_free(y);
}

static Mat var1(Rng *rng, int T) {
    const double A[2][2] = { { 0.5, 0.1 }, { 0.0, 0.4 } };
    Mat y = mat_new(2, T);
    double state[2] = { 0, 0 };
    for (int t = -50; t < T; t++) {
        double e0 = rng_normal(rng), e1 = rng_normal(rng);
        double next[2] = { A[0][0] * state[0] + A[0][1] * state[1] + e0, A[1][0] * state[0] + A[1][1] * state[1] + e1 };
        state[0] = next[0]; state[1] = next[1];
        if (t >= 0) { AT(y, 0, t) = (mreal)state[0]; AT(y, 1, t) = (mreal)state[1]; }
    }
    return y;
}

static void test_simulation_bias(void) {
    puts("simulation bias against the empirical bias of a VAR(1)");
    const int K = 2, hor = 3, T = 100, batches = 10, M = 1000;
    LpSpec spec = lin_spec(K, 1, hor, LP_ROWS_PER_HORIZON);
    LpRegressions *regressions = malloc((size_t)M * sizeof(LpRegressions));
    double worst_d = 0;
    const int entries = K * hor * K;
    const int per_replication = hor * K * K;
    double *first_lag = malloc((size_t)batches * M * per_replication * sizeof(double));
    double *formula = calloc((size_t)batches * entries, sizeof(double));
    double d_bar[4] = { 0 };
    for (int batch = 0; batch < batches; batch++) {
        for (int r = 0; r < M; r++) {
            Rng rng = rng_new(20261221, (uint64_t)(batch * M + r));
            Mat y = var1(&rng, T);
            LpLinFit fit = lp_lin(y, spec);
            regressions[r] = lp_lin_regressions(y, spec);
            worst_d = fmax(worst_d, mat_gap(regressions[r].d, fit.d));
            for (int i = 0; i < 4; i++) d_bar[i] += (double)fit.d.d[i] / (batches * M);
            for (int h = 1; h <= hor; h++) {
                Mat b = lp_regressions_beta(&regressions[r], h);
                for (int k = 0; k < K; k++)
                    for (int m = 0; m < K; m++)
                        first_lag[(size_t)(batch * M + r) * per_replication + ((h - 1) * K + k) * K + m] = (double)AT(b, 1 + m, k);
            }
            lp_lin_fit_free(&fit);
            mat_free(y);
        }
        LpLinSimulationBias bias = lp_lin_simulation_bias(regressions, M, spec);
        CHECK(bias.status == 0, "batch %d: status %d", batch, bias.status);
        for (int h = 1; h <= hor; h++)
            for (int k = 0; k < K; k++)
                for (int j = 0; j < K; j++) formula[batch * entries + ((h - 1) * K + k) * K + j] = (double)TAT3(bias.irf_lin_bias, k, h, j);
        for (int k = 0; k < K; k++)
            for (int j = 0; j < K; j++) CHECK(TAT3(bias.irf_lin_bias, k, 0, j) == 0, "horizon 0 must have bias 0");
        lp_lin_simulation_bias_free(&bias);
        if (batch < batches - 1)
            for (int r = 0; r < M; r++) { lp_regressions_free(&regressions[r]); }
    }
    /* A^h, h = 1..3 */
    double power[3][2][2], A[2][2] = { { 0.5, 0.1 }, { 0.0, 0.4 } };
    for (int h = 0; h < hor; h++)
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                power[h][i][j] = h == 0 ? A[i][j] : power[h - 1][i][0] * A[0][j] + power[h - 1][i][1] * A[1][j];
    const int total = batches * M;
    double worst_share = 0;
    for (int h = 1; h <= hor; h++)
        for (int k = 0; k < K; k++)
            for (int j = 0; j < K; j++) {
                /* the empirical bias of sum_m beta[1 + m][k] d_bar[m][j] and its
                   standard error, with d_bar held as given */
                double truth = 0, sum = 0, squares = 0;
                for (int m = 0; m < K; m++) truth += power[h - 1][k][m] * d_bar[m * K + j];
                for (int r = 0; r < total; r++) {
                    double response = 0;
                    for (int m = 0; m < K; m++)
                        response += first_lag[(size_t)r * per_replication + ((h - 1) * K + k) * K + m] * d_bar[m * K + j];
                    sum += response;
                    squares += response * response;
                }
                double mean = sum / total, empirical = mean - truth;
                double empirical_se = sqrt((squares / total - mean * mean) / total);
                double f_mean = 0, f_squares = 0;
                for (int batch = 0; batch < batches; batch++) {
                    double v = formula[batch * entries + ((h - 1) * K + k) * K + j];
                    f_mean += v / batches;
                    f_squares += v * v;
                }
                double f_se = sqrt((f_squares - batches * f_mean * f_mean) / (batches - 1) / batches);
                double tolerance = 4 * sqrt(empirical_se * empirical_se + f_se * f_se) + 0.1 * fabs(empirical);
                worst_share = fmax(worst_share, fabs(f_mean - empirical) / tolerance);
                if (h == 1 && k == 0 && j == 0)
                    printf("  response of 1 to 1 at horizon 1: empirical bias %.5f (se %.5f), formula %.5f (se %.5f)\n", empirical,
                           empirical_se, f_mean, f_se);
                CHECK(fabs(f_mean - empirical) <= tolerance, "h %d, k %d, j %d: formula %.5f, empirical %.5f, tolerance %.5f", h, k,
                      j, f_mean, empirical, tolerance);
            }
    printf("  every response: largest gap as a share of its tolerance %.2f\n", worst_share);

    LpRegressions *flagged = regressions;
    int saved = flagged[0].ols_status[1];
    flagged[0].ols_status[1] = 1;
    LpLinSimulationBias rejected = lp_lin_simulation_bias(flagged, M, spec);
    CHECK(rejected.status == 2 && rejected.irf_lin_bias.d == NULL, "rank deficient at horizon 2: status %d", rejected.status);
    flagged[0].ols_status[1] = saved;
    for (int r = 0; r < M; r++) { lp_regressions_free(&regressions[r]); }

    /* the state-dependent version against ols_replication_bias composed by hand */
    const int M_nl = 60, p = 1;
    LpNlSpec nl = nl_spec(K, p, hor, LP_ROWS_PER_HORIZON);
    double d_nl_bar[4] = { 0 };
    for (int r = 0; r < M_nl; r++) {
        Rng rng = rng_new(20261222, (uint64_t)r);
        Mat y = var1(&rng, T), switching = mat_new(T, 1);
        for (int t = 0; t < T; t++) AT(switching, t, 0) = (mreal)(t ? (double)AT(switching, t - 1, 0) + rng_normal(&rng) : 0);
        LpNlFit fit = lp_nl_causal(y, switching, nl);
        regressions[r] = lp_nl_regressions(y, fit.fz, nl);
        worst_d = fmax(worst_d, mat_gap(regressions[r].d, fit.d));
        for (int i = 0; i < 4; i++) d_nl_bar[i] += (double)fit.d.d[i] / M_nl;
        lp_nl_fit_free(&fit);
        mat_free(y); mat_free(switching);
    }
    LpNlSimulationBias nl_bias = lp_nl_simulation_bias(regressions, M_nl, nl);
    CHECK(nl_bias.status == 0, "lp_nl_simulation_bias status %d", nl_bias.status);
    double worst_nl = 0;
    Mat *H_T = malloc((size_t)M_nl * sizeof(Mat)), *beta = malloc((size_t)M_nl * sizeof(Mat));
    for (int h = 1; h <= hor; h++) {
        for (int r = 0; r < M_nl; r++) { H_T[r] = lp_regressions_H_T(&regressions[r], h); beta[r] = lp_regressions_beta(&regressions[r], h); }
        Mat b = ols_replication_bias(H_T, beta, M_nl, NULL);
        for (int s = 0; s < 2; s++)
            for (int k = 0; k < K; k++)
                for (int j = 0; j < K; j++) {
                    double sum = 0;
                    for (int m = 0; m < K; m++) sum += (double)AT(b, 1 + s * K * p + m, k) * d_nl_bar[m * K + j];
                    Tensor state = s ? nl_bias.irf_s2_bias : nl_bias.irf_s1_bias;
                    worst_nl = fmax(worst_nl, fabs(sum - (double)TAT3(state, k, h, j)));
                }
        mat_free(b);
    }
    printf("  lp_nl_simulation_bias against ols_replication_bias by hand: %.2e; the regressions' d against the fits' %.2e\n",
           worst_nl, worst_d);
    CHECK(worst_nl <= 1e-12, "lp_nl_simulation_bias: %.3e", worst_nl);
    CHECK(worst_d <= 1e-12, "the regressions' d differs from the fit's by %.3e", worst_d);
    lp_nl_simulation_bias_free(&nl_bias);
    for (int r = 0; r < M_nl; r++) { lp_regressions_free(&regressions[r]); }
    free(H_T); free(beta);
    free(regressions); free(first_lag); free(formula);
}

/* Solves a z = b in place for q right-hand sides, n x n, long double, partial
   pivoting. Returns 0 when a pivot is zero. */
static int solve_long_double(long double *a, long double *b, int n, int q) {
    for (int col = 0; col < n; col++) {
        int pivot = col;
        for (int r = col + 1; r < n; r++) if (fabsl(a[r * n + col]) > fabsl(a[pivot * n + col])) pivot = r;
        if (a[pivot * n + col] == 0) return 0;
        for (int c = 0; c < n; c++) { long double t = a[col * n + c]; a[col * n + c] = a[pivot * n + c]; a[pivot * n + c] = t; }
        for (int j = 0; j < q; j++) { long double t = b[col * q + j]; b[col * q + j] = b[pivot * q + j]; b[pivot * q + j] = t; }
        for (int r = col + 1; r < n; r++) {
            long double f = a[r * n + col] / a[col * n + col];
            for (int c = col; c < n; c++) a[r * n + c] -= f * a[col * n + c];
            for (int j = 0; j < q; j++) b[r * q + j] -= f * b[col * q + j];
        }
    }
    for (int r = n - 1; r >= 0; r--)
        for (int j = 0; j < q; j++) {
            long double s = b[r * q + j];
            for (int c = r + 1; c < n; c++) s -= a[r * n + c] * b[c * q + j];
            b[r * q + j] = s / a[r * n + r];
        }
    return 1;
}

/* x' W x and x' W v over the first m rows, long double. */
static void weighted_normal_equations(const long double *x, const long double *v, const int *w, int m, int n, int q, long double *xx,
                                      long double *xv) {
    for (int i = 0; i < n * n; i++) xx[i] = 0;
    for (int i = 0; i < n * q; i++) xv[i] = 0;
    for (int t = 0; t < m; t++) {
        if (!w[t]) continue;
        for (int a = 0; a < n; a++) {
            for (int c = 0; c < n; c++) xx[a * n + c] += w[t] * x[t * n + a] * x[t * n + c];
            for (int j = 0; j < q; j++) xv[a * q + j] += w[t] * x[t * n + a] * v[t * q + j];
        }
    }
}

/* b_d by brute force: the data fit, block length and draws written out from
   their definitions, the solves in long double. out holds count blocks of
   K x (hor + 1) x K, horizon 0 left at 0. Returns the block length. */
static int brute_force(Mat y, int first, int p, const mreal *weight, int hor, LpRows rows, Mat d, Rng *rng, int B, int count,
                       double *out) {
    long double *design, *response;
    int n, K = y.r, all = y.c - first, common = rows == LP_ROWS_COMMON;
    reference_design(y, first, p, weight, &design, &response, &n);
    int f = count * K, columns[4];
    for (int c = 0; c < count; c++)
        for (int m = 0; m < K; m++) columns[c * K + m] = (c ? 1 + K * p : 1) + m;
    int fits = common ? 1 : hor, q = common ? K * hor : K;
    long double *targets = malloc((size_t)fits * all * q * sizeof(long double));
    long double *beta = malloc((size_t)fits * n * q * sizeof(long double)), *u = malloc((size_t)fits * all * q * sizeof(long double));
    int rows_of[16];
    for (int i = 0; i < fits; i++) {
        int m = common ? all - hor + 1 : all - i;
        rows_of[i] = m;
        long double *target = targets + (size_t)i * all * q;
        for (int t = 0; t < m; t++)
            for (int j = 0; j < q; j++) {
                int h = common ? j / K + 1 : i + 1, k = common ? j % K : j;
                target[t * q + j] = response[(size_t)(t + h - 1) * K + k];
            }
        reference_ols(design, target, m, n, q, beta + (size_t)i * n * q);
        for (int t = 0; t < m; t++)
            for (int j = 0; j < q; j++) {
                long double e = target[t * q + j];
                for (int c = 0; c < n; c++) e -= design[(size_t)t * n + c] * beta[(size_t)i * n * q + c * q + j];
                u[(size_t)i * all * q + t * q + j] = e;
            }
    }
    /* the block length */
    int *lengths = malloc((size_t)hor * K * f * sizeof(int)), n_lengths = 0;
    Mat z = mat_new(all, 1);
    for (int h = 1; h <= hor; h++) {
        int i = common ? 0 : h - 1, m = rows_of[i];
        for (int k = 0; k < K; k++)
            for (int r = 0; r < f; r++) {
                int j = common ? (h - 1) * K + k : k;
                for (int t = 0; t < m; t++) z.d[t] = (mreal)(-design[(size_t)t * n + columns[r]] * u[(size_t)i * all * q + t * q + j]);
                int length = politis_white_circular_block_length(mat_slice(z, 0, m, 0, 1), m);
                if (length > 0) lengths[n_lengths++] = length;
            }
    }
    qsort(lengths, (size_t)n_lengths, sizeof(int), _lp_compare_int);
    int l = n_lengths % 2 ? lengths[n_lengths / 2] : (lengths[n_lengths / 2 - 1] + lengths[n_lengths / 2] + 1) / 2;
    /* the draws */
    int *drawn = malloc((size_t)all * sizeof(int)), *w = malloc((size_t)all * sizeof(int));
    long double *xx = malloc((size_t)n * n * sizeof(long double)), *xy = malloc((size_t)n * q * sizeof(long double));
    long double *xu = malloc((size_t)n * q * sizeof(long double)), *ones_xx = malloc((size_t)n * n * sizeof(long double));
    int *ones = malloc((size_t)all * sizeof(int));
    for (int t = 0; t < all; t++) ones[t] = 1;
    for (int b = 0; b < B; b++)
        for (int i = 0; i < fits; i++) {
            int m = rows_of[i];
            circular_block_bootstrap_rows(rng, m, l < m ? l : m, drawn);
            for (int t = 0; t < m; t++) w[t] = 0;
            for (int t = 0; t < m; t++) w[drawn[t]]++;
            /* beta*: x' W x beta* = x' W y on the drawn rows */
            weighted_normal_equations(design, targets + (size_t)i * all * q, w, m, n, q, xx, xy);
            int solved = solve_long_double(xx, xy, n, q);
            assert(solved && "brute force: a draw without a solution");
            /* L* - beta_d = (x'x)^-1 x' W u */
            weighted_normal_equations(design, u + (size_t)i * all * q, ones, m, n, q, ones_xx, xu);
            weighted_normal_equations(design, u + (size_t)i * all * q, w, m, n, q, xx, xu);
            solve_long_double(ones_xx, xu, n, q);
            for (int j = 0; j < q; j++) {
                int h = common ? j / K + 1 : i + 1, k = common ? j % K : j;
                for (int c = 0; c < count; c++)
                    for (int s = 0; s < K; s++) {
                        long double summand = 0;
                        for (int m2 = 0; m2 < K; m2++) {
                            int a = columns[c * K + m2];
                            long double star = xy[a * q + j], linear = beta[(size_t)i * n * q + a * q + j] + xu[a * q + j];
                            summand += (star - linear) * AT(d, m2, s);
                        }
                        out[(((size_t)c * K + k) * (hor + 1) + h) * K + s] += (double)(summand / B);
                    }
            }
        }
    free(design); free(response); free(targets); free(beta); free(u); free(lengths); free(drawn); free(w);
    free(xx); free(xy); free(xu); free(ones_xx); free(ones);
    mat_free(z);
    return l;
}

static void test_bootstrap_brute_force(void) {
    puts("bootstrap against a brute-force implementation");
    const int K = 2, p = 1, hor = 3, T = 80, B = 40;
    LpBootstrapOptions options = { 0.01, B, B, 1000 };
    Rng data = rng_new(20261223, 0);
    Mat y = var1(&data, T), switching = mat_new(T, 1);
    for (int t = 0; t < T; t++) AT(switching, t, 0) = (mreal)(t ? (double)AT(switching, t - 1, 0) + rng_normal(&data) : 0);

    LpSpec lin = lin_spec(K, p, hor, LP_ROWS_PER_HORIZON);
    LpLinFit lin_fit = lp_lin(y, lin);
    Rng a = rng_new(20261224, 0), b = rng_new(20261224, 0);
    LpLinBootstrapBias got = lp_lin_bootstrap_bias(y, lin, lin_fit.d, &a, options);
    double *expected = calloc((size_t)2 * K * (hor + 1) * K, sizeof(double));
    int l = brute_force(y, p, p, NULL, hor, LP_ROWS_PER_HORIZON, lin_fit.d, &b, B, 1, expected);
    Tensor want = { 3, { K, hor + 1, K }, { (hor + 1) * K, K, 1 }, NULL };
    Mat want_storage = mat_new(K * (hor + 1), K);
    want.d = want_storage.d;
    for (size_t i = 0; i < (size_t)K * (hor + 1) * K; i++) want.d[i] = (mreal)expected[i];
    double gap = tensor_gap(got.irf_lin_bias, want);
    printf("  lp_lin per horizon: block length %d (brute force %d), B %d, b_d %.2e from brute force\n", got.l, l, got.B, gap);
    CHECK(got.status == 0 && got.l == l && got.B == B && gap <= 1e-12, "lp_lin per horizon: status %d, l %d against %d, gap %.3e",
          got.status, got.l, l, gap);
    lp_lin_bootstrap_bias_free(&got);

    LpNlSpec nl = nl_spec(K, p, hor, LP_ROWS_COMMON);
    LpNlFit nl_fit = lp_nl_causal(y, switching, nl);
    a = rng_new(20261224, 1); b = rng_new(20261224, 1);
    LpNlBootstrapBias got_nl = lp_nl_bootstrap_bias(y, nl_fit.fz, nl, nl_fit.d, &a, options);
    for (size_t i = 0; i < (size_t)2 * K * (hor + 1) * K; i++) expected[i] = 0;
    l = brute_force(y, p, p, nl_fit.fz.d, hor, LP_ROWS_COMMON, nl_fit.d, &b, B, 2, expected);
    double nl_gap = 0;
    for (int s = 0; s < 2; s++) {
        for (size_t i = 0; i < (size_t)K * (hor + 1) * K; i++) want.d[i] = (mreal)expected[(size_t)s * K * (hor + 1) * K + i];
        nl_gap = fmax(nl_gap, tensor_gap(s ? got_nl.irf_s2_bias : got_nl.irf_s1_bias, want));
    }
    printf("  lp_nl_causal common rows: block length %d (brute force %d), B %d, b_d %.2e from brute force\n", got_nl.l, l,
           got_nl.B, nl_gap);
    CHECK(got_nl.status == 0 && got_nl.l == l && got_nl.B == B && nl_gap <= 1e-12,
          "lp_nl common rows: status %d, l %d against %d, gap %.3e", got_nl.status, got_nl.l, l, nl_gap);
    lp_nl_bootstrap_bias_free(&got_nl);
    free(expected); mat_free(want_storage);
    lp_lin_fit_free(&lin_fit); lp_nl_fit_free(&nl_fit);
    mat_free(y); mat_free(switching);
}

static void test_bootstrap_properties(void) {
    puts("bootstrap properties and adversarial series");
    const int K = 2, p = 2, hor = 4, T = 200;
    LpBootstrapOptions options = { 0.05, 200, 4000, 1000 };
    Rng data = rng_new(20261225, 0);
    Mat y = var1(&data, T);
    for (int rows = 0; rows < 2; rows++) {
        LpSpec spec = lin_spec(K, p, hor, (LpRows)rows);
        LpLinFit fit = lp_lin(y, spec);
        Rng rng = rng_new(20261226, (uint64_t)rows);
        LpLinBootstrapBias bias = lp_lin_bootstrap_bias(y, spec, fit.d, &rng, options);
        int zero = 1;
        for (int k = 0; k < K; k++) for (int j = 0; j < K; j++) zero = zero && TAT3(bias.irf_lin_bias, k, 0, j) == 0;
        printf("  %s: l %d, B %d, rule met %d, redrawn %d, b_d of 1 to 1 at horizon 1 %.5f\n", rows ? "common rows" : "per horizon",
               bias.l, bias.B, bias.rule_met, bias.redrawn, (double)TAT3(bias.irf_lin_bias, 0, 1, 0));
        CHECK(bias.status == 0 && zero && bias.B % options.step == 0 && bias.rule_met, "%s: status %d, B %d, rule met %d",
              rows ? "common" : "per horizon", bias.status, bias.B, bias.rule_met);

        Mat wide = mat_new(K + 2, T + 3);
        for (int i = 0; i < K + 2; i++) for (int t = 0; t < T + 3; t++) AT(wide, i, t) = 77;
        Mat view = mat_slice(wide, 1, 1 + K, 2, 2 + T);
        for (int i = 0; i < K; i++) for (int t = 0; t < T; t++) AT(view, i, t) = AT(y, i, t);
        Rng again = rng_new(20261226, (uint64_t)rows);
        LpLinBootstrapBias viewed = lp_lin_bootstrap_bias(view, spec, fit.d, &again, options);
        double gap = tensor_gap(viewed.irf_lin_bias, bias.irf_lin_bias);
        CHECK(view.stride != view.c && viewed.B == bias.B && gap <= 1e-12, "%s: a strided view of y gives %.3e", rows ? "common" : "per horizon", gap);
        lp_lin_bootstrap_bias_free(&viewed);
        mat_free(wide);
        lp_lin_bootstrap_bias_free(&bias);
        lp_lin_fit_free(&fit);
    }

    LpSpec spec = lin_spec(K, p, hor, LP_ROWS_PER_HORIZON);
    LpLinFit fit = lp_lin(y, spec);
    Rng rng = rng_new(20261227, 0);
    Mat broken = mat_copy(y);
    AT(broken, 1, 50) = check_non_finite(0);
    LpLinBootstrapBias bias = lp_lin_bootstrap_bias(broken, spec, fit.d, &rng, options);
    CHECK(bias.status == -1 && bias.irf_lin_bias.d == NULL, "a NaN: status %d", bias.status);
    for (int t = 0; t < T; t++) AT(broken, 1, t) = 2 * AT(y, 0, t);
    bias = lp_lin_bootstrap_bias(broken, spec, fit.d, &rng, options);
    CHECK(bias.status > 0 && bias.irf_lin_bias.d == NULL, "proportional variables: status %d", bias.status);

    /* a variable that is zero but in one period: its lag columns are nonzero
       on few rows, and every draw that misses them has no Cholesky factor */
    for (int t = 0; t < T; t++) { AT(broken, 0, t) = AT(y, 0, t); AT(broken, 1, t) = 0; }
    AT(broken, 1, 100) = 1;
    LpBootstrapOptions few = { 0.05, 50, 50, 100000 };
    bias = lp_lin_bootstrap_bias(broken, spec, fit.d, &rng, few);
    printf("  a variable nonzero in one period: status %d, redrawn %d of %d draws per horizon\n", bias.status, bias.redrawn, bias.B);
    CHECK(bias.status == 0 && bias.redrawn > 0, "the spike series: status %d, redrawn %d", bias.status, bias.redrawn);
    lp_lin_bootstrap_bias_free(&bias);
    few.max_redrawn = 0;
    bias = lp_lin_bootstrap_bias(broken, spec, fit.d, &rng, few);
    CHECK(bias.status == -2 && bias.irf_lin_bias.d == NULL, "max_redrawn 0: status %d, want -2", bias.status);
    mat_free(broken);
    lp_lin_fit_free(&fit);
    mat_free(y);
}

int main(void) {
    check_banner("lp/lp_bias.h, the rows convention and the regressions of every horizon");
    test_regressions();
    test_cache_rows();
    test_simulation_bias();
    test_bootstrap_brute_force();
    test_bootstrap_properties();
    return check_report();
}

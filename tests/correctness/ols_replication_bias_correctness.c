#include "../../regression.h"
#include "../check.h"

/* regression.h: does ols_replication_bias estimate the finite-sample bias of
   least squares coefficients, -H^-1 C, from independent replications?

   1. A local projection of a Gaussian AR(1), y_t = c + rho y_(t-1) + e_t with
      c 0.5, rho 0.6, e_t standard normal, y_0 from the stationary law: on the
      rows t = 1..T, T 100, the targets y_t and y_(t+1) regressed on
      (1, y_(t-1)), two columns sharing one design, with pseudo-true
      coefficients (c, rho) and (c (1 + rho), rho^2). The empirical bias is
      the mean of the estimates over 400,000 samples, rng_new(20261201, 0),
      minus the pseudo-true values; the formula is evaluated on 10 batches of
      4,000 other samples, rng_new(20261201, 1). Pass: every coefficient's
      bias within 4 combined standard errors plus 10 percent of the empirical
      bias. Kendall's approximation to the horizon-1 slope bias,
      -(1 + 3 rho) / T, is printed beside it.
   2. A strictly exogenous regressor, y_t = 1 + 2 x_t + e_t, x_t and e_t
      independent standard normal, T 100: least squares is unbiased, so the
      formula is within 4 of its batch standard errors of zero.
   3. Known outputs and invariants: equal x'x in every replication gives a
      bias of exactly zero; scaling a regressor by 1e6 scales its coefficient
      and its bias by 1e-6 and leaves the others unchanged; replications held
      as strided views of one wide matrix give the contiguous result.
   4. Adversarial: an H_hat with a zero row and column is rejected with its
      index and an empty result. */

#define T 100
#define C_TRUE 0.5
#define RHO 0.6
#define N_EMPIRICAL 400000
#define N_BATCHES 10
#define PER_BATCH 4000

/* One AR(1) sample: x'x / T (2 x 2) and the coefficients (rows intercept and
   slope, columns horizon 1 and 2). */
static void ar_sample(Rng *rng, Mat H_T, Mat beta, double slope_units) {
    double y[T + 2];
    y[0] = C_TRUE / (1 - RHO) + rng_normal(rng) / sqrt(1 - RHO * RHO);
    for (int t = 1; t < T + 2; t++) y[t] = C_TRUE + RHO * y[t - 1] + rng_normal(rng);
    double s1 = 0, sx = 0, sxx = 0, sy[2] = { 0, 0 }, sxy[2] = { 0, 0 };
    for (int t = 1; t <= T; t++) {
        double x = y[t - 1] * slope_units;
        s1 += 1; sx += x; sxx += x * x;
        for (int h = 0; h < 2; h++) { sy[h] += y[t + h]; sxy[h] += x * y[t + h]; }
    }
    AT(H_T, 0, 0) = (mreal)(s1 / T);
    AT(H_T, 0, 1) = AT(H_T, 1, 0) = (mreal)(sx / T);
    AT(H_T, 1, 1) = (mreal)(sxx / T);
    double det = s1 * sxx - sx * sx;
    for (int h = 0; h < 2; h++) {
        AT(beta, 0, h) = (mreal)((sxx * sy[h] - sx * sxy[h]) / det);
        AT(beta, 1, h) = (mreal)((s1 * sxy[h] - sx * sy[h]) / det);
    }
}

static void exogenous_sample(Rng *rng, Mat H_T, Mat beta, double unused) {
    (void)unused;
    double s1 = 0, sx = 0, sxx = 0, sy = 0, sxy = 0;
    for (int t = 0; t < T; t++) {
        double x = rng_normal(rng), y = 1 + 2 * x + rng_normal(rng);
        s1 += 1; sx += x; sxx += x * x; sy += y; sxy += x * y;
    }
    AT(H_T, 0, 0) = (mreal)(s1 / T);
    AT(H_T, 0, 1) = AT(H_T, 1, 0) = (mreal)(sx / T);
    AT(H_T, 1, 1) = (mreal)(sxx / T);
    double det = s1 * sxx - sx * sx;
    AT(beta, 0, 0) = (mreal)((sxx * sy - sx * sxy) / det);
    AT(beta, 1, 0) = (mreal)((s1 * sxy - sx * sy) / det);
}

typedef void (*Sample)(Rng *, Mat, Mat, double);

/* The formula on N_BATCHES batches: mean and standard error over batches. */
static void formula_batches(Sample sample, int q, Rng *rng, double slope_units, double *mean, double *standard_error) {
    Mat *H_T = (Mat*)malloc(PER_BATCH * sizeof(Mat)), *beta = (Mat*)malloc(PER_BATCH * sizeof(Mat));
    for (int r = 0; r < PER_BATCH; r++) { H_T[r] = mat_new(2, 2); beta[r] = mat_new(2, q); }
    double sum[4] = { 0 }, squares[4] = { 0 };
    for (int batch = 0; batch < N_BATCHES; batch++) {
        for (int r = 0; r < PER_BATCH; r++) sample(rng, H_T[r], beta[r], slope_units);
        int status;
        Mat bias = ols_replication_bias(H_T, beta, PER_BATCH, &status);
        assert(status == 0);
        for (int i = 0; i < 2 * q; i++) { sum[i] += bias.d[i]; squares[i] += (double)bias.d[i] * bias.d[i]; }
        mat_free(bias);
    }
    for (int i = 0; i < 2 * q; i++) {
        mean[i] = sum[i] / N_BATCHES;
        standard_error[i] = sqrt((squares[i] - N_BATCHES * mean[i] * mean[i]) / (N_BATCHES - 1) / N_BATCHES);
    }
    for (int r = 0; r < PER_BATCH; r++) { mat_free(H_T[r]); mat_free(beta[r]); }
    free(H_T); free(beta);
}

static void test_ar_local_projection(void) {
    puts("AR(1) local projection, c 0.5, rho 0.6, T 100: the formula against the empirical bias");
    Rng rng = rng_new(20261201, 0);
    Mat H_T = mat_new(2, 2), beta = mat_new(2, 2);
    double sum[4] = { 0 }, squares[4] = { 0 };
    for (int r = 0; r < N_EMPIRICAL; r++) {
        ar_sample(&rng, H_T, beta, 1);
        for (int i = 0; i < 4; i++) { sum[i] += beta.d[i]; squares[i] += (double)beta.d[i] * beta.d[i]; }
    }
    /* beta is row-major 2 x 2: intercept h1, intercept h2, slope h1, slope h2 */
    const double truth[4] = { C_TRUE, C_TRUE * (1 + RHO), RHO, RHO * RHO };
    const char *name[4] = { "intercept, horizon 1", "intercept, horizon 2", "slope, horizon 1", "slope, horizon 2" };
    double formula[4], formula_se[4];
    Rng formula_rng = rng_new(20261201, 1);
    formula_batches(ar_sample, 2, &formula_rng, 1, formula, formula_se);
    printf("  Kendall's approximation to the horizon-1 slope bias: %.5f\n", -(1 + 3 * RHO) / T);
    for (int i = 0; i < 4; i++) {
        double mean = sum[i] / N_EMPIRICAL, empirical = mean - truth[i];
        double empirical_se = sqrt((squares[i] / N_EMPIRICAL - mean * mean) / N_EMPIRICAL);
        double tolerance = 4 * sqrt(empirical_se * empirical_se + formula_se[i] * formula_se[i]) + 0.1 * fabs(empirical);
        printf("  %s: empirical %.5f (se %.5f), formula %.5f (se %.5f)\n", name[i], empirical, empirical_se, formula[i],
               formula_se[i]);
        CHECK(fabs(formula[i] - empirical) <= tolerance, "%s: formula %.5f, empirical %.5f, tolerance %.5f", name[i],
              formula[i], empirical, tolerance);
    }
    mat_free(H_T); mat_free(beta);
}

static void test_exogenous(void) {
    puts("strictly exogenous regressor: the formula is zero within its standard error");
    double zero[2], zero_se[2];
    Rng rng = rng_new(20261201, 2);
    formula_batches(exogenous_sample, 1, &rng, 1, zero, zero_se);
    for (int i = 0; i < 2; i++) {
        printf("  %s: %.6f (se %.6f)\n", i ? "slope" : "intercept", zero[i], zero_se[i]);
        CHECK(fabs(zero[i]) <= 4 * zero_se[i], "%s: %.6f is more than 4 se from 0", i ? "slope" : "intercept", zero[i]);
    }
}

static void test_invariants(void) {
    puts("known outputs and invariants");
    Mat H[2] = { mat_lit(2, 2, 1.0, 0.3, 0.3, 2.0), mat_lit(2, 2, 1.0, 0.3, 0.3, 2.0) };
    Mat b[2] = { mat_lit(2, 1, 1.0, 3.0), mat_lit(2, 1, 2.0, 5.0) };
    int status;
    Mat bias = ols_replication_bias(H, b, 2, &status);
    CHECK(status == 0 && bias.d[0] == 0 && bias.d[1] == 0, "equal x'x: bias %g %g, want exactly 0", (double)bias.d[0],
          (double)bias.d[1]);
    mat_free(bias);
    for (int i = 0; i < 2; i++) { mat_free(H[i]); mat_free(b[i]); }

    const int M = 2000;
    Mat *H_T = (Mat*)malloc(M * sizeof(Mat)), *beta = (Mat*)malloc(M * sizeof(Mat));
    Mat *H_scaled = (Mat*)malloc(M * sizeof(Mat)), *beta_scaled = (Mat*)malloc(M * sizeof(Mat));
    Mat wide_H = mat_new(2 * M, 5), wide_beta = mat_new(2 * M, 4);
    Mat *H_view = (Mat*)malloc(M * sizeof(Mat)), *beta_view = (Mat*)malloc(M * sizeof(Mat));
    Rng rng = rng_new(20261201, 3), rng_scaled = rng_new(20261201, 3);
    for (int r = 0; r < M; r++) {
        H_T[r] = mat_new(2, 2); beta[r] = mat_new(2, 2);
        H_scaled[r] = mat_new(2, 2); beta_scaled[r] = mat_new(2, 2);
        ar_sample(&rng, H_T[r], beta[r], 1);
        ar_sample(&rng_scaled, H_scaled[r], beta_scaled[r], 1e6);
        H_view[r] = mat_slice(wide_H, 2 * r, 2 * r + 2, 2, 4);
        beta_view[r] = mat_slice(wide_beta, 2 * r, 2 * r + 2, 1, 3);
        for (int a = 0; a < 2; a++)
            for (int c = 0; c < 2; c++) { AT(H_view[r], a, c) = AT(H_T[r], a, c); AT(beta_view[r], a, c) = AT(beta[r], a, c); }
    }
    Mat base = ols_replication_bias(H_T, beta, M, NULL);
    Mat scaled = ols_replication_bias(H_scaled, beta_scaled, M, NULL);
    Mat viewed = ols_replication_bias(H_view, beta_view, M, NULL);
    double tol = sizeof(mreal) == sizeof(double) ? 1e-9 : 1e-3;
    for (int h = 0; h < 2; h++) {
        CHECK_CLOSE(AT(scaled, 0, h), AT(base, 0, h), tol, "intercept bias with the slope regressor in units 1e6");
        CHECK_CLOSE(AT(scaled, 1, h) * 1e6, AT(base, 1, h), tol, "slope bias times 1e6");
        CHECK_CLOSE(AT(viewed, 0, h), AT(base, 0, h), tol, "intercept bias through strided views");
        CHECK_CLOSE(AT(viewed, 1, h), AT(base, 1, h), tol, "slope bias through strided views");
    }
    printf("  slope bias at horizon 1: %.6f, from the rescaled regressor %.6f, through views %.6f\n",
           (double)AT(base, 1, 0), (double)AT(scaled, 1, 0) * 1e6, (double)AT(viewed, 1, 0));
    mat_free(base); mat_free(scaled); mat_free(viewed);

    for (int r = 0; r < M; r++) { AT(H_T[r], 1, 0) = AT(H_T[r], 0, 1) = AT(H_T[r], 1, 1) = 0; }
    Mat rejected = ols_replication_bias(H_T, beta, M, &status);
    CHECK(status == 2 && rejected.d == NULL, "a zero second row and column: status %d, want 2 and an empty result", status);
    for (int r = 0; r < M; r++) { mat_free(H_T[r]); mat_free(beta[r]); mat_free(H_scaled[r]); mat_free(beta_scaled[r]); }
    free(H_T); free(beta); free(H_scaled); free(beta_scaled); free(H_view); free(beta_view);
    mat_free(wide_H); mat_free(wide_beta);
}

int main(void) {
    check_banner("regression.h, ols_replication_bias");
    test_ar_local_projection();
    test_exogenous();
    test_invariants();
    return check_report();
}

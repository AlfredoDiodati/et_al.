#include "../../regression.h"
#include "../../random/block_bootstrap.h"
#include "../check.h"

/* regression.h: least squares on resampled rows, ols_frequency_weighted and
   the draws of OlsBootstrap. Does a draw computed from x and the counts equal
   the regression on the drawn rows gathered, and does its linear term have
   the bootstrap mean zero it is built for?

   Data: designs shaped like a local projection's, an intercept and 4 lags of
   5 AR(1) series with coefficient 0.5 (21 columns, 393 rows), with 5 targets
   one period ahead, from rng_new(20261210, i); the counts from circular block
   draws at block length 3, rng_new(20261211, i).

   1. ols_frequency_weighted with every count 1 against ols; with one draw's
      counts against ols on the drawn rows gathered, every coefficient within
      TOL of the largest of its column; the same through strided views of x
      and y.
   2. ols_frequency_weighted on adversarial weights: a column of zeros is
      rejected at its own index; counts that leave fewer distinct rows than
      columns are rejected; a column in units 1e8 times the others is solved
      as ols solves it; a single row counted many times, n = 1.
   3. OlsBootstrap: the rows of (x'x)^-1 of the listed coefficients times x'x
      are the unit rows; with every count 1 both outputs are zero; on a draw,
      beta* - beta_hat equals ols_frequency_weighted minus beta_hat, and the
      listed rows of L* - beta_hat equal (x'x)^-1 x' W u computed in long
      double; ols_bootstrap_draw_rows gives the same rows as
      ols_bootstrap_draw; built from a strided view of x it gives the same
      draws.
   4. Over 4000 draws the mean of L* - beta_hat, whose bootstrap expectation
      is exactly zero, is within 5 standard errors of zero for every entry.
   5. Status: a duplicated column, a NaN in y, and a draw whose counts make
      x' W x singular.
   6. Both sides of the accumulation's stack sizes: 64 regressors with 16
      targets (stack scratch), 65 with 16 and 64 with 17 (the caller's
      scratch), 300 rows of standard normal regressors after an intercept,
      rng_new(20261212, n + q): ols_frequency_weighted on a draw against ols
      on the gathered rows, and ols_bootstrap_draw against it, within TOL. */

#define K 5
#define P 4
#define ROWS 393
#define N (1 + K * P)
static const double TOL = sizeof(mreal) == sizeof(double) ? 1e-12 : 1e-5;

static void lp_design(int seed, Mat x, Mat y) {
    Rng rng = rng_new(20261210, (uint64_t)seed);
    int T = x.r + P + 1;
    double *series = (double*)malloc((size_t)K * T * sizeof(double));
    for (int k = 0; k < K; k++) series[k] = rng_normal(&rng);
    for (int t = 1; t < T; t++)
        for (int k = 0; k < K; k++) series[t * K + k] = 0.5 * series[(t - 1) * K + k] + rng_normal(&rng);
    for (int r = 0; r < x.r; r++) {
        int t = r + P;
        AT(x, r, 0) = 1;
        for (int lag = 1; lag <= P; lag++)
            for (int k = 0; k < K; k++) AT(x, r, 1 + (lag - 1) * K + k) = (mreal)series[(t - lag) * K + k];
        for (int k = 0; k < y.c; k++) AT(y, r, k) = (mreal)series[t * K + k];
    }
    free(series);
}

static void draw_counts(Rng *rng, int m, int length, int *counts) {
    int *rows = (int*)malloc((size_t)m * sizeof(int));
    circular_block_bootstrap_rows(rng, m, length, rows);
    for (int i = 0; i < m; i++) counts[i] = 0;
    for (int i = 0; i < m; i++) counts[rows[i]]++;
    free(rows);
}

/* Largest gap between a and b in each column, relative to b's largest entry
   in that column, the largest over columns. */
static double column_gap(Mat a, Mat b) {
    double worst = 0;
    for (int j = 0; j < b.c; j++) {
        double scale = 0, gap = 0;
        for (int i = 0; i < b.r; i++) {
            scale = fmax(scale, fabs((double)AT(b, i, j)));
            gap = fmax(gap, fabs((double)AT(a, i, j) - (double)AT(b, i, j)));
        }
        worst = fmax(worst, gap / (scale > 0 ? scale : 1));
    }
    return worst;
}

static Mat gathered_fit(Mat x, Mat y, const int *counts) {
    int total = 0;
    for (int i = 0; i < x.r; i++) total += counts[i];
    Mat xg = mat_new(total, x.c), yg = mat_new(total, y.c);
    int at = 0;
    for (int i = 0; i < x.r; i++)
        for (int c = 0; c < counts[i]; c++, at++) {
            for (int e = 0; e < x.c; e++) AT(xg, at, e) = AT(x, i, e);
            for (int j = 0; j < y.c; j++) AT(yg, at, j) = AT(y, i, j);
        }
    OlsFit fit = ols(xg, yg);
    assert(fit.status == 0);
    Mat beta = mat_copy(fit.coefficients);
    ols_free(&fit);
    mat_free(xg); mat_free(yg);
    return beta;
}

static void test_frequency_weighted(void) {
    puts("ols_frequency_weighted against ols, on every row and on gathered draws");
    Mat x = mat_new(ROWS, N), y = mat_new(ROWS, K);
    int counts[ROWS];
    double worst_ones = 0, worst_draw = 0, worst_view = 0;
    for (int i = 0; i < 10; i++) {
        lp_design(i, x, y);
        for (int r = 0; r < ROWS; r++) counts[r] = 1;
        int status;
        Mat beta = ols_frequency_weighted(x, y, counts, &status);
        OlsFit fit = ols(x, y);
        CHECK(status == 0, "design %d: status %d with every count 1", i, status);
        worst_ones = fmax(worst_ones, column_gap(beta, fit.coefficients));
        mat_free(beta); ols_free(&fit);

        Rng rng = rng_new(20261211, (uint64_t)i);
        draw_counts(&rng, ROWS, 3, counts);
        beta = ols_frequency_weighted(x, y, counts, &status);
        Mat gathered = gathered_fit(x, y, counts);
        CHECK(status == 0, "design %d: status %d on a draw", i, status);
        worst_draw = fmax(worst_draw, column_gap(beta, gathered));

        Mat wide_x = mat_new(ROWS, N + 3), wide_y = mat_new(ROWS, K + 2);
        for (int r = 0; r < ROWS; r++) {
            for (int e = 0; e < N + 3; e++) AT(wide_x, r, e) = 99;
            for (int j = 0; j < K + 2; j++) AT(wide_y, r, j) = -5;
        }
        Mat xv = mat_slice(wide_x, 0, ROWS, 2, 2 + N);
        Mat yv = mat_slice(wide_y, 0, ROWS, 1, 1 + K);
        for (int r = 0; r < ROWS; r++) {
            for (int e = 0; e < N; e++) AT(xv, r, e) = AT(x, r, e);
            for (int j = 0; j < K; j++) AT(yv, r, j) = AT(y, r, j);
        }
        CHECK(xv.stride != xv.c && yv.stride != yv.c, "the views are not strided");
        Mat viewed = ols_frequency_weighted(xv, yv, counts, &status);
        worst_view = fmax(worst_view, column_gap(viewed, beta));
        mat_free(viewed); mat_free(wide_x); mat_free(wide_y);
        mat_free(beta); mat_free(gathered);
    }
    printf("  every count 1 against ols %.2e, a draw against the gathered rows %.2e, strided views %.2e\n",
           worst_ones, worst_draw, worst_view);
    CHECK(worst_ones <= TOL, "every count 1: %.3e", worst_ones);
    CHECK(worst_draw <= TOL, "a draw: %.3e", worst_draw);
    CHECK(worst_view <= TOL, "strided views: %.3e", worst_view);
    mat_free(x); mat_free(y);
}

static void test_frequency_weighted_adversarial(void) {
    puts("ols_frequency_weighted on adversarial weights");
    Mat x = mat_new(ROWS, N), y = mat_new(ROWS, K);
    int counts[ROWS];
    lp_design(20, x, y);
    for (int r = 0; r < ROWS; r++) counts[r] = 1;

    Mat zeroed = mat_copy(x);
    for (int r = 0; r < ROWS; r++) AT(zeroed, r, 7) = 0;
    int status = 0;
    Mat beta = ols_frequency_weighted(zeroed, y, counts, &status);
    CHECK(status == 8 && beta.d == NULL, "a zero column 7: status %d, want 8 and an empty result", status);
    mat_free(zeroed);

    for (int r = 0; r < ROWS; r++) counts[r] = r < N - 1 ? 3 : 0;
    beta = ols_frequency_weighted(x, y, counts, &status);
    CHECK(status > 0 && beta.d == NULL, "%d distinct rows for %d columns: status %d", N - 1, N, status);

    for (int r = 0; r < ROWS; r++) counts[r] = r % 2 ? 2 : 0;
    Mat scaled = mat_copy(x);
    for (int r = 0; r < ROWS; r++) AT(scaled, r, 3) *= (mreal)1e8;
    beta = ols_frequency_weighted(scaled, y, counts, &status);
    Mat gathered = gathered_fit(scaled, y, counts);
    double gap = column_gap(beta, gathered);
    printf("  a column in units 1e8 larger, against the gathered rows: %.2e\n", gap);
    CHECK(status == 0 && gap <= TOL, "badly scaled column: status %d, gap %.3e", status, gap);
    mat_free(beta); mat_free(gathered); mat_free(scaled);

    Mat one_x = mat_new(3, 1), one_y = mat_new(3, 1);
    AT(one_x, 0, 0) = 2; AT(one_x, 1, 0) = 5; AT(one_x, 2, 0) = -1;
    AT(one_y, 0, 0) = 3; AT(one_y, 1, 0) = 7; AT(one_y, 2, 0) = 100;
    int one_counts[3] = { 4, 1, 0 };
    beta = ols_frequency_weighted(one_x, one_y, one_counts, &status);
    /* (4 * 2 * 3 + 5 * 7) / (4 * 4 + 25) = 59 / 41 */
    CHECK(status == 0, "n 1: status %d", status);
    CHECK_NEAR(AT(beta, 0, 0), 59.0 / 41.0, 1e-6, "n 1, counts 4 1 0");
    mat_free(beta); mat_free(one_x); mat_free(one_y);
    mat_free(x); mat_free(y);
}

/* (x'x)^-1 x' W u, rows listed, in long double by Gaussian elimination with
   partial pivoting on x'x. */
static void linear_reference(Mat x, Mat u, const int *counts, const int *columns, int f, long double *out) {
    int m = x.r, n = x.c, q = u.c;
    long double *a = (long double*)calloc((size_t)n * n, sizeof(long double));
    long double *b = (long double*)calloc((size_t)n * q, sizeof(long double));
    for (int t = 0; t < m; t++)
        for (int e = 0; e < n; e++) {
            for (int c = 0; c < n; c++) a[e * n + c] += (long double)AT(x, t, e) * AT(x, t, c);
            for (int j = 0; j < q; j++) b[e * q + j] += (long double)counts[t] * AT(x, t, e) * AT(u, t, j);
        }
    for (int col = 0; col < n; col++) {
        int pivot = col;
        for (int r = col + 1; r < n; r++) if (fabsl(a[r * n + col]) > fabsl(a[pivot * n + col])) pivot = r;
        for (int c = 0; c < n; c++) { long double t = a[col * n + c]; a[col * n + c] = a[pivot * n + c]; a[pivot * n + c] = t; }
        for (int j = 0; j < q; j++) { long double t = b[col * q + j]; b[col * q + j] = b[pivot * q + j]; b[pivot * q + j] = t; }
        for (int r = col + 1; r < n; r++) {
            long double factor = a[r * n + col] / a[col * n + col];
            for (int c = col; c < n; c++) a[r * n + c] -= factor * a[col * n + c];
            for (int j = 0; j < q; j++) b[r * q + j] -= factor * b[col * q + j];
        }
    }
    for (int r = n - 1; r >= 0; r--)
        for (int j = 0; j < q; j++) {
            long double s = b[r * q + j];
            for (int c = r + 1; c < n; c++) s -= a[r * n + c] * b[c * q + j];
            b[r * q + j] = s / a[r * n + r];
        }
    for (int r = 0; r < f; r++)
        for (int j = 0; j < q; j++) out[r * q + j] = b[columns[r] * q + j];
    free(a); free(b);
}

static void test_bootstrap_draws(void) {
    puts("OlsBootstrap draws against their definitions");
    Mat x = mat_new(ROWS, N), y = mat_new(ROWS, K);
    lp_design(30, x, y);
    int columns[K] = { 1, 2, 3, 4, 5 }, f = K, counts[ROWS];
    OlsBootstrap b = ols_bootstrap_new(x, y, columns, f);
    CHECK(b.status == 0, "status %d", b.status);

    double unit_gap = 0;
    for (int r = 0; r < f; r++)
        for (int c = 0; c < N; c++) {
            double s = 0;
            for (int e = 0; e < N; e++) {
                double xx = 0;
                for (int t = 0; t < ROWS; t++) xx += (double)AT(x, t, e) * AT(x, t, c);
                s += b.first_rows[r * N + e] * xx;
            }
            unit_gap = fmax(unit_gap, fabs(s - (c == columns[r])));
        }
    printf("  rows of (x'x)^-1 times x'x against the unit rows: %.2e\n", unit_gap);
    CHECK(unit_gap <= TOL, "rows of (x'x)^-1: %.3e", unit_gap);

    Mat delta = mat_new(N, K), linear = mat_new(f, K), delta_rows = mat_new(f, K), linear_rows = mat_new(f, K);
    for (int r = 0; r < ROWS; r++) counts[r] = 1;
    int status = ols_bootstrap_draw(&b, counts, delta, linear);
    double largest = 0;
    for (int i = 0; i < N * K; i++) largest = fmax(largest, fabs((double)delta.d[i]));
    for (int i = 0; i < f * K; i++) largest = fmax(largest, fabs((double)linear.d[i]));
    printf("  every count 1: largest entry of either output %.2e\n", largest);
    CHECK(status == 0 && largest <= TOL, "every count 1 should give zero, got %.3e", largest);

    double worst_delta = 0, worst_linear = 0, worst_rows = 0, worst_view = 0;
    Mat wide = mat_new(ROWS, N + 1);
    for (int t = 0; t < ROWS; t++) {
        AT(wide, t, 0) = 42;
        for (int e = 0; e < N; e++) AT(wide, t, e + 1) = AT(x, t, e);
    }
    OlsBootstrap viewed = ols_bootstrap_new(mat_slice(wide, 0, ROWS, 1, N + 1), y, columns, f);
    Mat view_delta = mat_new(N, K), view_linear = mat_new(f, K);
    long double reference[K * K];
    for (int d = 0; d < 20; d++) {
        Rng rng = rng_new(20261211, 100 + (uint64_t)d);
        draw_counts(&rng, ROWS, 3, counts);
        status = ols_bootstrap_draw(&b, counts, delta, linear);
        CHECK(status == 0, "draw %d: status %d", d, status);
        Mat weighted = ols_frequency_weighted(x, y, counts, NULL);
        Mat expected = mat_sub(weighted, b.beta_hat);
        worst_delta = fmax(worst_delta, column_gap(delta, expected));
        linear_reference(x, b.u, counts, columns, f, reference);
        double scale = 0, gap = 0;
        for (int i = 0; i < f * K; i++) {
            scale = fmax(scale, fabsl(reference[i]));
            gap = fmax(gap, fabsl((long double)linear.d[i] - reference[i]));
        }
        worst_linear = fmax(worst_linear, gap / scale);
        status = ols_bootstrap_draw_rows(&b, counts, delta_rows, linear_rows);
        CHECK(status == 0, "draw %d rows: status %d", d, status);
        Mat listed = mat_new(f, K);
        for (int r = 0; r < f; r++) for (int j = 0; j < K; j++) AT(listed, r, j) = AT(delta, columns[r], j);
        worst_rows = fmax(worst_rows, fmax(column_gap(delta_rows, listed), column_gap(linear_rows, linear)));
        ols_bootstrap_draw(&viewed, counts, view_delta, view_linear);
        worst_view = fmax(worst_view, fmax(column_gap(view_delta, delta), column_gap(view_linear, linear)));
        mat_free(listed); mat_free(weighted); mat_free(expected);
    }
    printf("  beta* - beta_hat against the weighted fit %.2e, L* - beta_hat against long double %.2e,\n"
           "  draw_rows against draw %.2e, built from a strided view %.2e\n", worst_delta, worst_linear, worst_rows, worst_view);
    CHECK(worst_delta <= TOL, "beta* - beta_hat: %.3e", worst_delta);
    CHECK(worst_linear <= TOL, "L* - beta_hat: %.3e", worst_linear);
    CHECK(worst_rows <= TOL, "draw_rows: %.3e", worst_rows);
    CHECK(worst_view <= TOL, "strided view: %.3e", worst_view);

    const int draws = 4000;
    double sum[K * K] = { 0 }, squares[K * K] = { 0 };
    Rng rng = rng_new(20261211, 999);
    for (int d = 0; d < draws; d++) {
        draw_counts(&rng, ROWS, 3, counts);
        ols_bootstrap_draw_rows(&b, counts, delta_rows, linear_rows);
        for (int i = 0; i < f * K; i++) { sum[i] += linear_rows.d[i]; squares[i] += (double)linear_rows.d[i] * linear_rows.d[i]; }
    }
    double worst_z = 0;
    for (int i = 0; i < f * K; i++) {
        double mean = sum[i] / draws, sd = sqrt((squares[i] - draws * mean * mean) / (draws - 1));
        worst_z = fmax(worst_z, fabs(mean) / (sd / sqrt(draws)));
    }
    printf("  mean of L* - beta_hat over %d draws: largest |mean| / standard error %.2f\n", draws, worst_z);
    CHECK(worst_z <= 5, "mean of the linear term %.2f standard errors from 0", worst_z);

    for (int r = 0; r < ROWS; r++) counts[r] = r < 4 ? 50 : 0;
    status = ols_bootstrap_draw(&b, counts, delta, linear);
    CHECK(status > 0, "a draw on 4 distinct rows must be rejected, status %d", status);
    status = ols_bootstrap_draw_rows(&b, counts, delta_rows, linear_rows);
    CHECK(status > 0, "draw_rows on 4 distinct rows must be rejected, status %d", status);

    ols_bootstrap_free(&b); ols_bootstrap_free(&viewed);
    mat_free(delta); mat_free(linear); mat_free(delta_rows); mat_free(linear_rows);
    mat_free(view_delta); mat_free(view_linear); mat_free(wide);
    mat_free(x); mat_free(y);
}

static void test_bootstrap_status(void) {
    puts("OlsBootstrap status");
    Mat x = mat_new(ROWS, N), y = mat_new(ROWS, K);
    lp_design(40, x, y);
    int columns[1] = { 1 };
    for (int t = 0; t < ROWS; t++) AT(x, t, 9) = AT(x, t, 4);
    OlsBootstrap b = ols_bootstrap_new(x, y, columns, 1);
    CHECK(b.status == 10 && b.x.d == NULL, "column 9 equal to column 4: status %d, want 10, nothing allocated", b.status);
    ols_bootstrap_free(&b);
    lp_design(40, x, y);
    AT(y, 17, 2) = check_non_finite(0);
    b = ols_bootstrap_new(x, y, columns, 1);
    CHECK(b.status == -1 && b.x.d == NULL, "a NaN in y: status %d, want -1", b.status);
    ols_bootstrap_free(&b);
    mat_free(x); mat_free(y);
}

static void test_stack_sizes(void) {
    puts("both sides of the accumulation's stack sizes");
    const int shapes[3][2] = { { OLS_FREQUENCY_STACK_N, OLS_FREQUENCY_STACK_Q }, { OLS_FREQUENCY_STACK_N + 1, OLS_FREQUENCY_STACK_Q },
                               { OLS_FREQUENCY_STACK_N, OLS_FREQUENCY_STACK_Q + 1 } };
    const int m = 300;
    for (int s = 0; s < 3; s++) {
        int n = shapes[s][0], q = shapes[s][1];
        Rng rng = rng_new(20261212, (uint64_t)(n + q));
        Mat x = mat_new(m, n), y = mat_new(m, q);
        for (int t = 0; t < m; t++) {
            AT(x, t, 0) = 1;
            for (int e = 1; e < n; e++) AT(x, t, e) = (mreal)rng_normal(&rng);
            for (int j = 0; j < q; j++) AT(y, t, j) = (mreal)(0.3 * (double)AT(x, t, 1 + j % (n - 1)) + rng_normal(&rng));
        }
        int counts[300], columns[3] = { 1, 2, 3 }, status;
        draw_counts(&rng, m, 3, counts);
        Mat beta = ols_frequency_weighted(x, y, counts, &status);
        Mat gathered = gathered_fit(x, y, counts);
        double gap = column_gap(beta, gathered);
        OlsBootstrap b = ols_bootstrap_new(x, y, columns, 3);
        Mat delta = mat_new(n, q), linear = mat_new(3, q);
        int draw_status = ols_bootstrap_draw(&b, counts, delta, linear);
        Mat expected = mat_sub(beta, b.beta_hat);
        double draw_gap = column_gap(delta, expected);
        printf("  %d regressors, %d targets: weighted fit against the gathered rows %.2e, the draw against it %.2e\n", n, q, gap,
               draw_gap);
        CHECK(status == 0 && b.status == 0 && draw_status == 0, "%d x %d: statuses %d %d %d", n, q, status, b.status, draw_status);
        CHECK(gap <= TOL && draw_gap <= TOL, "%d x %d: gaps %.3e and %.3e", n, q, gap, draw_gap);
        ols_bootstrap_free(&b);
        mat_free(beta); mat_free(gathered); mat_free(delta); mat_free(linear); mat_free(expected);
        mat_free(x); mat_free(y);
    }
}

int main(void) {
    check_banner("regression.h, least squares on resampled rows");
    test_frequency_weighted();
    test_frequency_weighted_adversarial();
    test_bootstrap_draws();
    test_bootstrap_status();
    test_stack_sizes();
    return check_report();
}

#include "../../random/block_bootstrap.h"
#include "../check.h"

/* random/block_bootstrap.h: whether the draw is the circular block bootstrap
   and the block length is the rule of Politis and White (2004, eq. (14)).

   1. The block length against a second implementation written here from the
      rule, which computes every autocovariance up front instead of only the
      lags the rule reads: equal on 500 Gaussian AR(1) series of 379 points,
      rho drawn uniformly in [-0.5, 0.95], rng_new(20261202, i) (2000 series
      under STRESS).
   2. Against its population counterpart for a long series: for an AR(1)
      with coefficient rho, step 6 of the rule with G and g0 at their AR(1)
      values is 6^(1/3) (rho / (1 - rho^2))^(2/3) N^(1/3),
      64.4 at rho 0.5 and N 100,000. Pass within 15 percent.
   3. Invariants: multiplying the series by 2^60 or 2^-60, which is exact,
      leaves the length unchanged; a strided column view and a 1 x T row give
      the contiguous column's length.
   4. Adversarial series: a constant (0), the shortest series the rule
      accepts (8 points), an alternating series, one spike in zeros, and
      max_length 1 and 3 clamping a long-memory series.
   5. The draw: every index in [0, n), consecutive modulo n within a block,
      and over 20,000 draws at n 379, l 6, every index appears on average
      once per draw within 5 standard errors. Edge cases: n 1, l equal to n
      (one block, a rotation of 0..n-1), and l 1 (independent uniform
      indices, checked by the same mean count). */

static void ar_series(Rng *rng, double rho, int n, Mat z) {
    double x = rng_normal(rng) / sqrt(1 - rho * rho);
    for (int t = 0; t < n; t++) {
        AT(z, t, 0) = (mreal)x;
        x = rho * x + rng_normal(rng);
    }
}

/* The rule with every R(k) computed first, straight from its statement. */
static int reference_block_length(Mat z, int max_length) {
    int n = z.r;
    assert(n > 0);
    int K_N = (int)ceil(sqrt(log10((double)n)));
    if (K_N < 5) K_N = 5;
    double mean = 0;
    for (int t = 0; t < n; t++) mean += (double)AT(z, t, 0);
    mean /= n;
    double *R = (double*)malloc((size_t)n * sizeof(double));
    for (int k = 0; k < n; k++) {
        double s = 0;
        for (int t = 0; t < n - k; t++) s += ((double)AT(z, t, 0) - mean) * ((double)AT(z, t + k, 0) - mean);
        R[k] = s / n;
    }
    if (!(R[0] > 0)) { free(R); return 0; }
    double c = 2 * sqrt(log10((double)n) / n);
    int q = n - 1 - K_N;
    for (int candidate = 1; candidate <= n - 1 - K_N; candidate++) {
        int all = 1;
        for (int j = 1; j <= K_N; j++)
            if (!(fabs(R[candidate + j] / R[0]) < c)) all = 0;
        if (all) { q = candidate; break; }
    }
    int kappa = 2 * q > n - 1 ? n - 1 : 2 * q;
    double G = 0, g0 = 0;
    for (int k = -kappa; k <= kappa; k++) {
        double t = fabs((double)k / kappa), lambda = t <= 0.5 ? 1 : t <= 1 ? 2 * (1 - t) : 0;
        G += lambda * abs(k) * R[abs(k)];
        g0 += lambda * R[abs(k)];
    }
    free(R);
    double D = 4.0 / 3.0 * g0 * g0;
    double length = D > 0 ? floor(pow(2 * G * G / D, 1.0 / 3.0) * pow((double)n, 1.0 / 3.0) + 0.5) : max_length;
    if (length < 1) length = 1;
    if (length > max_length) length = max_length;
    return (int)length;
}

static void test_against_reference(void) {
    puts("block length against a reference computing every autocovariance");
    const int n = 379, series = getenv("STRESS") ? 2000 : 500;
    Mat z = mat_new(n, 1);
    int disagreements = 0, smallest = 1 << 30, largest = 0;
    for (int i = 0; i < series; i++) {
        Rng rng = rng_new(20261202, (uint64_t)i);
        double rho = -0.5 + 1.45 * rng_uniform(&rng);
        ar_series(&rng, rho, n, z);
        int got = politis_white_circular_block_length(z, n), expected = reference_block_length(z, n);
        if (got != expected) disagreements++;
        if (got < smallest) smallest = got;
        if (got > largest) largest = got;
    }
    printf("  %d series, lengths %d to %d, %d disagreements\n", series, smallest, largest, disagreements);
    CHECK(disagreements == 0, "%d of %d series disagree with the reference", disagreements, series);
    mat_free(z);
}

static void test_population_value(void) {
    puts("block length against its population value, AR(1) rho 0.5, N 100000");
    const int n = 100000;
    Mat z = mat_new(n, 1);
    Rng rng = rng_new(20261202, 1000);
    ar_series(&rng, 0.5, n, z);
    double target = cbrt(6.0) * pow(0.5 / 0.75, 2.0 / 3.0) * cbrt((double)n);
    int estimate = politis_white_circular_block_length(z, n);
    printf("  estimate %d, population value %.1f\n", estimate, target);
    CHECK(fabs(estimate - target) <= 0.15 * target, "estimate %d too far from %.1f", estimate, target);
    mat_free(z);
}

static void test_invariants(void) {
    puts("block length: exact rescaling, strided column and row orientation");
    const int n = 250;
    Mat z = mat_new(n, 1), scaled = mat_new(n, 1), wide = mat_new(n, 3), row = mat_new(1, n);
    for (int i = 0; i < 20; i++) {
        Rng rng = rng_new(20261205, (uint64_t)i);
        ar_series(&rng, 0.3 + 0.03 * i, n, z);
        int base = politis_white_circular_block_length(z, n);
        for (int e = -1; e <= 1; e += 2) {
            for (int t = 0; t < n; t++) AT(scaled, t, 0) = (mreal)ldexp((double)AT(z, t, 0), 60 * e);
            int got = politis_white_circular_block_length(scaled, n);
            CHECK(got == base, "series %d scaled by 2^%d: length %d, unscaled %d", i, 60 * e, got, base);
        }
        for (int t = 0; t < n; t++) {
            AT(wide, t, 0) = 7;
            AT(wide, t, 1) = AT(z, t, 0);
            AT(wide, t, 2) = -7;
            AT(row, 0, t) = AT(z, t, 0);
        }
        Mat column = mat_slice(wide, 0, n, 1, 2);
        CHECK(column.stride == 3, "the column view is not strided");
        CHECK(politis_white_circular_block_length(column, n) == base, "series %d: strided column disagrees", i);
        CHECK(politis_white_circular_block_length(row, n) == base, "series %d: 1 x T row disagrees", i);
    }
    mat_free(z); mat_free(scaled); mat_free(wide); mat_free(row);
}

static void test_adversarial(void) {
    puts("block length: adversarial series");
    const int n = 379;
    Mat z = mat_new(n, 1);
    for (int t = 0; t < n; t++) AT(z, t, 0) = (mreal)3.25;
    CHECK(politis_white_circular_block_length(z, n) == 0, "a constant series must give 0");

    Mat shortest = mat_new(8, 1);
    Rng rng = rng_new(20261206, 0);
    ar_series(&rng, 0.5, 8, shortest);
    int got = politis_white_circular_block_length(shortest, 8);
    CHECK(got == reference_block_length(shortest, 8) && got >= 1 && got <= 8, "8 points: length %d", got);
    printf("  8 points: length %d\n", got);

    for (int t = 0; t < n; t++) AT(z, t, 0) = (mreal)(t % 2 ? 1 : -1);
    got = politis_white_circular_block_length(z, n);
    CHECK(got == reference_block_length(z, n) && got >= 1, "alternating series: length %d", got);
    printf("  alternating series: length %d\n", got);

    for (int t = 0; t < n; t++) AT(z, t, 0) = 0;
    AT(z, 100, 0) = 1;
    got = politis_white_circular_block_length(z, n);
    CHECK(got == reference_block_length(z, n) && got >= 1, "one spike: length %d", got);
    printf("  one spike in zeros: length %d\n", got);

    ar_series(&rng, 0.95, n, z);
    int free_length = politis_white_circular_block_length(z, n);
    CHECK(free_length > 3, "rho 0.95 should need a block longer than 3, got %d", free_length);
    CHECK(politis_white_circular_block_length(z, 3) == 3, "max_length 3 does not clamp");
    CHECK(politis_white_circular_block_length(z, 1) == 1, "max_length 1 does not clamp");
    mat_free(z); mat_free(shortest);
}

static void test_draw(void) {
    puts("circular block draw");
    const int n = 379, draws = 20000;
    int *rows = (int*)malloc((size_t)n * sizeof(int));
    long *appearances = (long*)calloc((size_t)n, sizeof(long));
    int lengths[2] = { 6, 1 };
    for (int which = 0; which < 2; which++) {
        int l = lengths[which], in_range = 1, consecutive = 1;
        for (int i = 0; i < n; i++) appearances[i] = 0;
        Rng rng = rng_new(20261202, 2000 + (uint64_t)l);
        for (int b = 0; b < draws; b++) {
            circular_block_bootstrap_rows(&rng, n, l, rows);
            for (int i = 0; i < n; i++) {
                if (rows[i] < 0 || rows[i] >= n) { in_range = 0; continue; }
                appearances[rows[i]]++;
                if (i % l && rows[i] != (rows[i - 1] + 1) % n) consecutive = 0;
            }
        }
        CHECK(in_range, "l %d: an index outside [0, n)", l);
        CHECK(consecutive, "l %d: indices not consecutive modulo n within a block", l);
        /* An index appears a sum of ceil(n / l) Bernoulli(l / n) terms per
           draw, the last block cut short, so the variance of one draw's
           count is below ceil(n / l) l / n. */
        int blocks = (n + l - 1) / l;
        double bound = 5 * sqrt((double)blocks * l / n / draws), worst = 0;
        for (int i = 0; i < n; i++) worst = fmax(worst, fabs((double)appearances[i] / draws - 1));
        printf("  l %d: largest gap of the mean count from 1, %.4f, bound %.4f\n", l, worst, bound);
        CHECK(worst <= bound, "l %d: mean appearances %.4f from 1, bound %.4f", l, worst, bound);
    }

    Rng rng = rng_new(20261202, 3000);
    int one[1] = { -1 };
    circular_block_bootstrap_rows(&rng, 1, 1, one);
    CHECK(one[0] == 0, "n 1: the only index is 0, got %d", one[0]);

    const int small = 7;
    int rotation[7];
    for (int b = 0; b < 50; b++) {
        circular_block_bootstrap_rows(&rng, small, small, rotation);
        int ok = 1;
        for (int i = 1; i < small; i++) ok = ok && rotation[i] == (rotation[0] + i) % small;
        CHECK(ok, "l = n must give one rotation of 0..n-1");
    }
    free(rows); free(appearances);
}

int main(void) {
    check_banner("random/block_bootstrap.h");
    test_against_reference();
    test_population_value();
    test_invariants();
    test_adversarial();
    test_draw();
    return check_report();
}

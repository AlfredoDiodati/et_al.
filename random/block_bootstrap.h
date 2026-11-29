#pragma once
#include "../stats.h"
#include "random.h"

/* The circular block bootstrap of a dependent series, and the rule that
   chooses its block length.

   The draw (Politis and Romano, 1992). The n items are wrapped on a circle,
   item n following item n - 1. ceil(n / l) block starts are drawn
   independently and uniformly from 0..n-1, each start I gives the block
   I, I + 1, ..., I + l - 1 taken modulo n, the blocks are concatenated and
   the first n indices are kept. Since every kept position holds an item
   drawn uniformly from the circle, each item appears once per draw in
   expectation, which is what centres the bootstrap at the estimate on the
   original items (Lahiri, 2003, Section 4.3, eq. (4.21)); the moving block
   bootstrap, which does not wrap, lacks that property.

   The block length (Politis and White, 2004, Section 3.3, eq. (14)), for a
   scalar series Z_1..Z_N with mean Z_bar:

   1. R(k) = (1/N) sum_{t=1}^{N-|k|} (Z_t - Z_bar)(Z_{t+|k|} - Z_bar) and
      rho(k) = R(k) / R(0).
   2. q is the smallest positive integer with |rho(q + j)| < 2 sqrt(log10(N) / N)
      for j = 1..K_N, K_N = max(5, ceil(sqrt(log10 N))) (their footnote c,
      p. 59, which gives max(5, sqrt(log10 N)); K_N has to be an integer).
      When no q with q + K_N <= N - 1 qualifies, q = N - 1 - K_N.
   3. kappa = min(2 q, N - 1), and the flat-top lag window lambda(t) = 1 for
      |t| <= 1/2, 2 (1 - |t|) for 1/2 < |t| <= 1, 0 beyond (p. 58).
   4. G = sum_{k=-kappa}^{kappa} lambda(k / kappa) |k| R(k) and
      g0 = sum_{k=-kappa}^{kappa} lambda(k / kappa) R(k) (eq. (8)).
   5. D_CB = (4/3) g0^2 (eq. (13)).
   6. l = round((2 G^2 / D_CB)^(1/3) N^(1/3)), halves rounded up, then set
      to 1 below 1 and to max_length above it. D_CB = 0 gives max_length.

   The correction of Patton, Politis and White (2009) changes the constant
   of the stationary bootstrap only, D_SB = 2 g0^2; the circular one above
   is unchanged.

   References:
   - D. N. Politis and J. P. Romano, "A circular block-resampling procedure
     for stationary data", in R. LePage and L. Billard (eds.), Exploring the
     Limits of Bootstrap, Wiley, 1992, 263-270.
   - D. N. Politis and H. White, "Automatic block-length selection for the
     dependent bootstrap", Econometric Reviews 23(1), 2004, 53-70.
   - A. Patton, D. N. Politis and H. White, "Correction to Automatic
     block-length selection for the dependent bootstrap", Econometric
     Reviews 28(4), 2009, 372-375.
   - S. N. Lahiri, Resampling Methods for Dependent Data, Springer, 2003.

   See docs/BLOCK_BOOTSTRAP_DOCUMENTATION.md. */

static inline double _block_bootstrap_flat_top(double t) {
    double a = fabs(t);
    if (a <= 0.5) return 1;
    if (a <= 1) return 2 * (1 - a);
    return 0;
}

/* (1/N) sum_t (Z_t - mean)(Z_{t+k} - mean), from the centred series. */
static inline double _block_bootstrap_autocovariance(const double *centred, int n, int k) {
    double sum = 0;
    for (int t = 0; t + k < n; t++) sum += centred[t] * centred[t + k];
    return sum / n;
}

/* One circular block bootstrap draw of n item indices into rows (n
   entries), at block length block_length in [1, n]. */
static inline void circular_block_bootstrap_rows(Rng *rng, int n, int block_length, int *rows) {
    assert(n >= 1 && block_length >= 1 && block_length <= n && "circular_block_bootstrap_rows: block length outside [1, n]");
    int at = 0;
    while (at < n) {
        int start = (int)rng_below(rng, (uint64_t)n);
        for (int j = 0; j < block_length && at < n; j++) {
            int item = start + j;
            rows[at++] = item < n ? item : item - n;
        }
    }
}

/* The block length of the rule above for the series z, T x 1 or 1 x T and
   possibly a strided view, within [1, max_length]; 0 when the series has no
   variance, which leaves the rule undefined. A NaN or an infinity in z is a
   contract violation. The series needs N > K_N + 2 points. R(k) is computed
   only for the lags the rule reads, which for a series with short memory is
   a few more than kappa. */
static inline int politis_white_circular_block_length(Mat z, int max_length) {
    const int n = stats_series_length(z);
    const int K_N = (int)fmax(5, ceil(sqrt(log10((double)n))));
    assert(n > K_N + 2 && "politis_white_circular_block_length: series too short for the rule");
    assert(max_length >= 1 && "politis_white_circular_block_length: max_length below 1");
    double *centred = (double*)malloc((size_t)n * sizeof(double));
    double *R = (double*)malloc((size_t)n * sizeof(double));
    unsigned char *known = (unsigned char*)calloc((size_t)n, 1);
    assert(centred && R && known);
    double mean = 0;
    for (int t = 0; t < n; t++) {
        centred[t] = (double)stats_series_at(z, t);
        mean += centred[t];
    }
    assert(!mat_isnan_f64(mean) && !mat_isinf_f64(mean) &&"politis_white_circular_block_length: z holds a NaN or an infinity");
    mean /= n;
    for (int t = 0; t < n; t++) centred[t] -= mean;
    R[0] = _block_bootstrap_autocovariance(centred, n, 0);
    known[0] = 1;
    if (!(R[0] > 0)) {
        free(known); free(R); free(centred);
        return 0;
    }
    const double bound = 2 * sqrt(log10((double)n) / n);
    const int q_max = n - 1 - K_N;
    int q = q_max;
    for (int candidate = 1; candidate <= q_max; candidate++) {
        int small = 1;
        for (int j = 1; j <= K_N && small; j++) {
            int k = candidate + j;
            if (!known[k]) { R[k] = _block_bootstrap_autocovariance(centred, n, k); known[k] = 1; }
            small = fabs(R[k] / R[0]) < bound;
        }
        if (small) { q = candidate; break; }
    }
    int kappa = 2 * q < n - 1 ? 2 * q : n - 1;
    double G = 0, g0 = R[0];
    for (int k = 1; k <= kappa; k++) {
        if (!known[k]) { R[k] = _block_bootstrap_autocovariance(centred, n, k); known[k] = 1; }
        double weight = _block_bootstrap_flat_top((double)k / kappa);
        G += 2 * weight * k * R[k];
        g0 += 2 * weight * R[k];
    }
    free(known); free(R); free(centred);
    double D = 4.0 / 3.0 * g0 * g0;
    double length = D > 0 ? floor(cbrt(2 * G * G / D) * cbrt((double)n) + 0.5) : max_length;
    if (length < 1) length = 1;
    if (length > max_length) length = max_length;
    return (int)length;
}

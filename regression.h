#pragma once
#include "linalg/solver.h"
#include "stats.h"

/* Ordinary least squares that carries on through collinearity.

   ols regresses each column of y on the columns of x. When x has full column
   rank by the package's rank rule (mat_rank_tolerance in linalg/decomp.h)
   the coefficients come from mat_lstsq's QR. When the rule finds a column
   of x numerically dependent on the ones before it, ols does not stop and
   does not drop the column: it returns the minimum-norm least-squares
   solution x^+ y from mat_lstsq_rd, whose singular-value cutoff is the same
   rule. That treats the collinearity as a property of this sample, and the
   caller learns that it happened from the status and the rank.

   What the minimum-norm solution means. When x is rank deficient every
   coefficient vector that differs from it by a vector in the null space of
   x fits equally well. Fitted values, residuals and any linear combination
   of coefficients orthogonal to the null space are the same for all of
   them; the individual coefficients on the collinear columns are not
   identified, and the minimum-norm one is a convention. With x2 == x1 and a
   true combined effect b on the pair, the returned coefficients are b / 2
   each, where R's lm reports b and NA. The convention depends on the units
   of the columns: rescaling a column changes which coefficient vector has
   the smallest norm, and it can change the rank the singular-value cutoff
   finds, which is measured against the largest singular value.

   Consistency of the two steps. A design the QR column test flags is also
   flagged by the singular-value test at the same tolerance (see decomp.h),
   so a status above zero comes with a rank below the number of columns,
   except where rounding in the last digits puts the two computed ratios on
   opposite sides of the tolerance; the fit then reports the full rank it
   found.

   Responses fitted exactly. When a column of y lies in the span of x, as a
   series that never moves does next to an intercept, its residuals are
   zero up to rounding and it has nothing left over to call a shock or an
   error. ols_residuals_are_zero says so for one column, by the package's
   rank rule: the residuals count as zero when their norm is at most
   mat_rank_tolerance(m) times the larger of ||y_j|| and
   sum_k ||x_k|| * |b_kj|. The second term is the size of what the fitted
   values are summed from, and the rounding in a residual scales with it,
   not with ||y_j||, which is smaller whenever the terms cancel; measured
   against ||y_j|| alone an exact fit through cancelling coefficients came
   out above the tolerance at 5 rows. Rescaling y_j scales every term, and
   rescaling a column of x scales its coefficient inversely, so the verdict
   does not depend on units. A column of y that is all zeros is flagged,
   since it is fitted exactly by anything. */

typedef struct {
    Mat coefficients;  /* x.c x y.c */
    Mat residuals;     /* x.r x y.c, y - x * coefficients */
    int rank;          /* numerical rank of x the solution used */
    int status;        /* 0: full column rank, solved by QR. k > 0: column k
                          (1-based) was the first numerically dependent one,
                          solved by the pseudo-inverse. -1: x or y has a NaN
                          or infinite entry, nothing computed or allocated */
} OlsFit;

/* The Euclidean norm of every column of m, row by row, since m is
   row-major; largest is scratch of m.c entries. One pass accumulates each
   column's sum of squares in double together with its largest entry. A
   column whose largest entry lies outside [1e-150, 1e150] is summed again
   with every entry divided by that largest one first, since there a square
   can overflow or vanish in float64; float32 entries squared never do. */
static inline void _ols_column_norms(Mat m, double *norms, double *largest) {
    for (int j = 0; j < m.c; j++) { largest[j] = 0; norms[j] = 0; }
    for (int i = 0; i < m.r; i++)
        for (int j = 0; j < m.c; j++) {
            double value = (double)AT(m, i, j);
            largest[j] = fmax(largest[j], fabs(value));
            norms[j] += value * value;
        }
    for (int j = 0; j < m.c; j++) {
        if (largest[j] == 0 || (largest[j] >= 1e-150 && largest[j] <= 1e150)) {
            norms[j] = sqrt(norms[j]);
            continue;
        }
        double inverse = 1 / largest[j], sum = 0;
        for (int i = 0; i < m.r; i++) {
            double scaled = (double)AT(m, i, j) * inverse;
            sum += scaled * scaled;
        }
        norms[j] = sqrt(sum) * largest[j];
    }
}

/* x is m x n with m >= n, y is m x k. Neither is modified; either may be a
   strided view. The fit owns its matrices, released by ols_free. */
static inline OlsFit ols(Mat x, Mat y) {
    assert(x.r >= x.c && x.c >= 1 && y.r == x.r && y.c >= 1);
    OlsFit fit = {0};
    /* y is checked here; x is checked by mat_lstsq, and looked at again only
       when that reports a problem, to tell a non-finite x from a collinear
       one. */
    if (!mat_all_finite(y)) {
        fit.status = -1;
        return fit;
    }
    int status;
    fit.coefficients = mat_lstsq(x, y, &status);
    fit.rank = x.c;
    if (status != 0) {
        if (!mat_all_finite(x)) {
            fit.status = -1;
            return fit;
        }
        fit.coefficients = mat_lstsq_rd(x, y, &fit.rank);
        fit.status = status;
    }
    /* residuals = y - x * coefficients, in one product into a copy of y */
    fit.residuals = mat_copy(y);
    mat_gemm(0, 0, x.r, y.c, x.c, (mreal)-1, x.d, x.stride, fit.coefficients.d, fit.coefficients.stride,
             (mreal)1, fit.residuals.d, fit.residuals.stride);
    return fit;
}

/* Sum of the squared residuals of column `column`, over rows in order. A
   function rather than a field for the reason ols_residuals_are_zero is one:
   filled on every call it was an allocation and a pass that most callers
   never read. */
static inline mreal ols_sum_squared_residuals(const OlsFit *fit, int column) {
    assert(fit->status >= 0 && fit->residuals.d && column >= 0 && column < fit->residuals.c);
    mreal total = 0;
    for (int i = 0; i < fit->residuals.r; i++) total += AT(fit->residuals, i, column) * AT(fit->residuals, i, column);
    return total;
}

/* The verdict of ols_residuals_are_zero for one column of y, from the column
   norms of x and the norms of that column of y and of its residuals. */
static inline int _ols_residual_is_zero(const double *x_norms, double y_norm, double residual_norm, const OlsFit *fit,
                                        int column, int rows) {
    double fitted_terms = 0;
    for (int k = 0; k < fit->coefficients.r; k++) fitted_terms += x_norms[k] * fabs((double)AT(fit->coefficients, k, column));
    double scale = fitted_terms > y_norm ? fitted_terms : y_norm;
    return residual_norm <= mat_rank_tolerance(rows) * scale;
}

/* 1 when column `column` of y is fitted exactly by fit, the ols fit of y on
   x: its residual norm is at most mat_rank_tolerance(m) times the larger of
   ||y_column|| and sum_k ||x_k|| * |b_k,column| (see the header comment). A
   function the caller runs when it wants the answer rather than a field ols
   fills on every call: its passes over x, y and the residuals made every
   unit root and co-integration statistic 11 to 16 per cent slower, and none
   of them reads it. A caller that wants every column calls
   ols_all_residuals_are_zero, which reads x once rather than once per
   column. */
static inline int ols_residuals_are_zero(Mat x, Mat y, const OlsFit *fit, int column) {
    assert(fit->status >= 0 && fit->coefficients.d && column >= 0 && column < y.c);
    assert(x.r == y.r && fit->coefficients.r == x.c && fit->residuals.c == y.c);
    double small_buffer[128];
    double *x_norms = x.c <= 64 ? small_buffer : (double*)malloc(2 * (size_t)x.c * sizeof(double));
    assert(x_norms);
    double y_norm, residual_norm, largest;
    _ols_column_norms(x, x_norms, x_norms + x.c);
    _ols_column_norms(mat_slice(y, 0, y.r, column, column + 1), &y_norm, &largest);
    _ols_column_norms(mat_slice(fit->residuals, 0, y.r, column, column + 1), &residual_norm, &largest);
    int zero = _ols_residual_is_zero(x_norms, y_norm, residual_norm, fit, column, x.r);
    if (x_norms != small_buffer) free(x_norms);
    return zero;
}

/* ols_residuals_are_zero for every column of y, written to flags (y.c
   entries). */
static inline void ols_all_residuals_are_zero(Mat x, Mat y, const OlsFit *fit, int *flags) {
    assert(fit->status >= 0 && fit->coefficients.d);
    assert(x.r == y.r && fit->coefficients.r == x.c && fit->residuals.c == y.c);
    int wider = x.c > y.c ? x.c : y.c;
    double small_buffer[256];
    size_t need = (size_t)x.c + 2 * (size_t)y.c + (size_t)wider;
    double *buffer = need <= 256 ? small_buffer : (double*)malloc(need * sizeof(double));
    assert(buffer);
    double *x_norms = buffer, *y_norms = x_norms + x.c, *residual_norms = y_norms + y.c, *largest = residual_norms + y.c;
    _ols_column_norms(x, x_norms, largest);
    _ols_column_norms(y, y_norms, largest);
    _ols_column_norms(fit->residuals, residual_norms, largest);
    for (int j = 0; j < y.c; j++) flags[j] = _ols_residual_is_zero(x_norms, y_norms[j], residual_norms[j], fit, j, x.r);
    if (buffer != small_buffer) free(buffer);
}

/* [(x^T x)^-1] at (column, column): the variance of that coefficient per unit
   of error variance, so a classical standard error is its square root times
   the residual standard deviation, and a HAC one uses a long-run variance in
   place of the residual variance. One solve of x^T x against a unit vector,
   never an inverse. x must have full column rank, which an ols fit with
   status 0 establishes; forming x^T x squares its condition number, so a
   design close to that boundary loses digits here that the fit itself
   kept. */
static inline mreal ols_unscaled_variance(Mat x, int column) {
    assert(column >= 0 && column < x.c);
    Mat transpose = mat_T(x);
    Mat cross = mat_mul(transpose, x);
    /* The unit vector lives on the stack for up to 64 columns: this is called
       once per candidate in the break-date searches, and an allocation per
       call showed in them. vec_solve_sym copies it before solving. */
    mreal small_selector[64];
    mreal *selector_data = x.c <= 64 ? small_selector : (mreal*)malloc((size_t)x.c * sizeof(mreal));
    assert(selector_data);
    for (int j = 0; j < x.c; j++) selector_data[j] = 0;
    selector_data[column] = 1;
    Vec selector = { x.c, 1, 1, selector_data };
    Vec solved = vec_solve_sym(cross, selector);
    mreal value = solved.d[column];
    mat_free(transpose); mat_free(cross); mat_free(solved);
    if (selector_data != small_selector) free(selector_data);
    return value;
}

/* How the covariance of ols coefficients is estimated.

   OLS_COVARIANCE_CLASSICAL: s^2 (x^T x)^-1, with s^2 the sum of squared
   residuals over m - n, m rows and n columns of x: homoskedastic errors
   without serial correlation.

   OLS_COVARIANCE_HAC: (x^T x)^-1 (m S) (x^T x)^-1, with S = stats_hac_cov of
   the scores x_t u_t at lag_max with the chosen window: Newey and West
   (1987) with STATS_HAC_BARTLETT, consistent under heteroskedasticity and
   serial correlation up to about lag_max. The scores sum to x^T u, which
   is zero at the least squares solution, so centering them, as
   stats_hac_cov does, changes only rounding.

   Neither applies a finite-sample adjustment; a caller that wants one
   multiplies. */
typedef enum { OLS_COVARIANCE_CLASSICAL, OLS_COVARIANCE_HAC } OlsCovarianceKind;

typedef struct {
    OlsCovarianceKind kind;
    int lag_max;              /* OLS_COVARIANCE_HAC only, 0 <= lag_max < m */
    StatsHACKernel kernel;    /* OLS_COVARIANCE_HAC only */
} OlsCovarianceSpec;

static inline void _ols_check_covariance(Mat x, const OlsFit *fit, int column, OlsCovarianceSpec spec) {
    assert(fit->status == 0 && fit->coefficients.d && "ols covariance: the fit must have full column rank");
    assert(x.r == fit->residuals.r && x.c == fit->coefficients.r && column >= 0 && column < fit->residuals.c);
    assert(spec.kind == OLS_COVARIANCE_CLASSICAL || spec.kind == OLS_COVARIANCE_HAC);
    assert(spec.kind != OLS_COVARIANCE_CLASSICAL || x.r > x.c);
    assert(spec.kind != OLS_COVARIANCE_HAC || (spec.lag_max >= 0 && spec.lag_max < x.r));
}

/* The upper triangular factor R of x = Q R, n x n. */
static inline Mat _ols_r_factor(Mat x) {
    Mat factored = mat_copy(x), r = mat_new(x.c, x.c);
    mreal *tau = (mreal*)malloc((size_t)x.c * sizeof(mreal));
    assert(tau);
    _geqrf(factored.d, x.r, x.c, factored.stride, tau);
    for (int i = 0; i < x.c; i++)
        for (int j = i; j < x.c; j++) AT(r, i, j) = AT(factored, i, j);
    free(tau);
    mat_free(factored);
    return r;
}

/* The covariance of column `column`'s coefficients, n x n, from a fit with
   status 0. (x^T x)^-1 is R^-1 R^-T with R from a QR of x, so the normal
   matrix is never formed and its condition number never squared. A new
   owner; x may be a strided view. */
static inline Mat ols_covariance(Mat x, const OlsFit *fit, int column, OlsCovarianceSpec spec) {
    _ols_check_covariance(x, fit, column, spec);
    int m = x.r, n = x.c;
    Mat r = _ols_r_factor(x);
    /* inverse_r = R^-1, one triangular solve against the identity */
    Mat inverse_r = mat_eye(n);
    _trtrs('U', 'N', 'N', n, n, r.d, r.stride, inverse_r.d, inverse_r.stride);
    Mat inverse_r_t = mat_T(inverse_r);
    Mat unscaled = mat_mul(inverse_r, inverse_r_t);
    Mat covariance;
    if (spec.kind == OLS_COVARIANCE_CLASSICAL) {
        double squared = 0;
        for (int i = 0; i < m; i++) squared += (double)AT(fit->residuals, i, column) * (double)AT(fit->residuals, i, column);
        for (int i = 0; i < n * n; i++) unscaled.d[i] *= (mreal)(squared / (m - n));
        covariance = unscaled;
    } else {
        Mat scores = mat_new(m, n);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) AT(scores, i, j) = AT(x, i, j) * AT(fit->residuals, i, column);
        Mat long_run = stats_hac_cov(scores, spec.lag_max, spec.kernel);
        for (int i = 0; i < n * n; i++) long_run.d[i] *= (mreal)m;
        Mat left = mat_mul(unscaled, long_run);
        covariance = mat_mul(left, unscaled);
        mat_free(scores); mat_free(long_run); mat_free(left); mat_free(unscaled);
    }
    mat_free(r); mat_free(inverse_r); mat_free(inverse_r_t);
    return covariance;
}

/* ols_coefficient_variances given R, the upper triangular factor of x = Q R
   that the caller already holds; see there. */
static inline void _ols_coefficient_variances(Mat x, Mat r, const OlsFit *fit, OlsCovarianceSpec spec,
                                              const int *coefficients, int count, Mat out) {
    int m = x.r, n = x.c, K = fit->residuals.c;
    for (int k = 0; k < K; k++) _ols_check_covariance(x, fit, k, spec);
    assert(r.r == n && r.c == n && out.r == count && out.c == K && count >= 1);
    /* z = (x^T x)^-1 at the selected columns, n x count: R^T R z = e */
    Mat z = mat_new(n, count);
    for (int j = 0; j < count; j++) {
        assert(coefficients[j] >= 0 && coefficients[j] < n);
        AT(z, coefficients[j], j) = 1;
    }
    _trtrs('U', 'T', 'N', n, count, r.d, r.stride, z.d, z.stride);
    _trtrs('U', 'N', 'N', n, count, r.d, r.stride, z.d, z.stride);
    if (spec.kind == OLS_COVARIANCE_CLASSICAL) {
        for (int k = 0; k < K; k++) {
            double squared = 0;
            for (int i = 0; i < m; i++) squared += (double)AT(fit->residuals, i, k) * (double)AT(fit->residuals, i, k);
            for (int j = 0; j < count; j++)
                AT(out, j, k) = (mreal)(squared / (m - n) * (double)AT(z, coefficients[j], j));
        }
        mat_free(z);
        return;
    }
    /* z_j^T (m S) z_j is m times the long-run variance of the scalar series
       u_t x_t^T z_j, so one product x z serves every coefficient and every
       response, and no n x n matrix is built per response */
    Mat projected = mat_new(m, count);
    mat_gemm(0, 0, m, count, n, 1, x.d, x.stride, z.d, z.stride, 0, projected.d, projected.stride);
    double *series = (double*)malloc((size_t)m * sizeof(double));
    assert(series);
    for (int k = 0; k < K; k++)
        for (int j = 0; j < count; j++) {
            double mean = 0;
            for (int i = 0; i < m; i++) {
                series[i] = (double)AT(fit->residuals, i, k) * (double)AT(projected, i, j);
                mean += series[i];
            }
            mean /= m;
            for (int i = 0; i < m; i++) series[i] -= mean;
            AT(out, j, k) = (mreal)(m * stats_hac_var_centered(series, m, spec.lag_max, spec.kernel));
        }
    free(series);
    mat_free(projected); mat_free(z);
}

/* The variances of selected coefficients, for every column of y at once:
   out[j][k] is the variance of coefficient coefficients[j] of column k,
   the diagonal entry ols_covariance(x, fit, k, spec) would hold, without
   building that matrix. out is count x (columns of y). For
   OLS_COVARIANCE_HAC each entry is m times the long-run variance of the
   scalar series u_t x_t^T z_j, with z_j that coefficient's column of
   (x^T x)^-1, which costs one m x n x count product and O(m lag_max) per
   entry where the full matrix costs O(m n^2 lag_max) per column of y. */
static inline void ols_coefficient_variances(Mat x, const OlsFit *fit, OlsCovarianceSpec spec, const int *coefficients,
                                             int count, Mat out) {
    Mat r = _ols_r_factor(x);
    _ols_coefficient_variances(x, r, fit, spec, coefficients, count, out);
    mat_free(r);
}

static inline void ols_free(OlsFit *fit) {
    mat_free(fit->coefficients);
    mat_free(fit->residuals);
    fit->coefficients = (Mat){0};
    fit->residuals = (Mat){0};
}

/* The lagged regressors of a K x T series y, one column per period, the
   package's convention for time series: a (T - p) x (K p) matrix whose row
   for period t, t = p..T-1 counted from 0, is [y_{t-1}', y_{t-2}', ...,
   y_{t-p}'], every variable's first lag, then every variable's second, in
   the order of y's rows. Only periods with all p lags are kept, so row 0 is
   period p. The layout is lag-major so the coefficients on the first lag are
   one contiguous block, which is the block an impulse response reads. y may
   be a strided view; the result is an owner. */
static inline Mat lag_matrix(Mat y, int p) {
    assert(p >= 1 && y.r >= 1 && y.c > p && "lag_matrix: need 1 <= p < T");
    int K = y.r, rows = y.c - p;
    Mat lags = _mat_alloc(rows, K * p);
    for (int row = 0; row < rows; row++) {
        int t = row + p;
        for (int lag = 1; lag <= p; lag++)
            for (int k = 0; k < K; k++)
                AT(lags, row, (lag - 1) * K + k) = AT(y, k, t - lag);
    }
    return lags;
}

/* Least squares on resampled rows, and the second-order bias of least squares
   from independent replications. See docs/REGRESSION_DOCUMENTATION.md,
   "Resampled rows and replication bias".

   A bootstrap draw that takes row i of the data counts[i] times has the
   normal equations x' W x beta = x' W y, W = diag(counts), so it is solved
   from x and the counts without gathering the drawn rows. The functions
   below accumulate those sums in double whatever mreal is. */

/* x' W x into the upper triangle of gram (n x n, row-major) and, when q > 0,
   x' W y into cross (n x q), over the rows with a positive count. Four drawn
   rows are taken per pass over the upper triangle, each copied first into
   scratch as it is and times its count, which reads and writes every
   accumulator a quarter as often; a missing fourth row is zero. Each pass
   updates two rows of the triangle at once, so every loaded scratch row
   serves both. plain and counted hold the four rows at stride sx, targets
   their y at stride sy.

   The function is forced inline so that each call site compiles it for its
   own strides: called with the constants of _ols_frequency_accumulate's stack
   path, a whole bias bootstrap of lp/lp_bias.h took 0.86 to 0.94 of the time
   on each horizon's own rows; left to the compiler, which did not specialize
   it, 0.98 to 1.00 (docs/REGRESSION_DOCUMENTATION.md). */
static inline __attribute__((always_inline)) void _ols_frequency_accumulate_rows(Mat x, Mat y, int q, const int *counts,
    double *restrict gram, double *restrict cross, double *restrict plain, double *restrict counted, double *restrict targets,
    const int sx, const int sy) {
    const int m = x.r, n = x.c;
    for (int i = 0; i < n * n; i++) gram[i] = 0;
    for (int i = 0; i < n * q; i++) cross[i] = 0;
    int drawn = 0;
    for (int i = 0; i <= m; i++) {
        if (i < m && counts[i] > 0) {
            const double c = counts[i];
            const mreal *xi = &AT(x, i, 0);
            for (int e = 0; e < n; e++) {
                plain[drawn * sx + e] = (double)xi[e];
                counted[drawn * sx + e] = c * (double)xi[e];
            }
            if (q) {
                const mreal *yi = &AT(y, i, 0);
                for (int j = 0; j < q; j++) targets[drawn * sy + j] = (double)yi[j];
            }
            drawn++;
        }
        if (drawn < 4 && !(i == m && drawn)) continue;
        for (int r = drawn; r < 4; r++) {
            for (int e = 0; e < n; e++) plain[r * sx + e] = counted[r * sx + e] = 0;
            for (int j = 0; j < q; j++) targets[r * sy + j] = 0;
        }
        const double *restrict x0 = plain, *restrict x1 = x0 + sx, *restrict x2 = x1 + sx, *restrict x3 = x2 + sx;
        const double *restrict y0 = targets, *restrict y1 = y0 + sy, *restrict y2 = y1 + sy, *restrict y3 = y2 + sy;
        int a = 0;
        for (; a + 1 < n; a += 2) {
            const double s0 = counted[a], s1 = counted[sx + a], s2 = counted[2 * sx + a], s3 = counted[3 * sx + a];
            const double p0 = counted[a + 1], p1 = counted[sx + a + 1], p2 = counted[2 * sx + a + 1], p3 = counted[3 * sx + a + 1];
            double *restrict g = gram + (size_t)a * n, *restrict h = g + n;
            double *restrict t = cross + (size_t)a * q, *restrict w = t + q;
            g[a] += s0 * x0[a] + s1 * x1[a] + s2 * x2[a] + s3 * x3[a];
            for (int e = a + 1; e < n; e++) {
                const double e0 = x0[e], e1 = x1[e], e2 = x2[e], e3 = x3[e];
                g[e] += s0 * e0 + s1 * e1 + s2 * e2 + s3 * e3;
                h[e] += p0 * e0 + p1 * e1 + p2 * e2 + p3 * e3;
            }
            for (int j = 0; j < q; j++) {
                const double j0 = y0[j], j1 = y1[j], j2 = y2[j], j3 = y3[j];
                t[j] += s0 * j0 + s1 * j1 + s2 * j2 + s3 * j3;
                w[j] += p0 * j0 + p1 * j1 + p2 * j2 + p3 * j3;
            }
        }
        for (; a < n; a++) {
            const double s0 = counted[a], s1 = counted[sx + a], s2 = counted[2 * sx + a], s3 = counted[3 * sx + a];
            double *restrict g = gram + (size_t)a * n, *restrict t = cross + (size_t)a * q;
            for (int e = a; e < n; e++) g[e] += s0 * x0[e] + s1 * x1[e] + s2 * x2[e] + s3 * x3[e];
            for (int j = 0; j < q; j++) t[j] += s0 * y0[j] + s1 * y1[j] + s2 * y2[j] + s3 * y3[j];
        }
        drawn = 0;
    }
}

/* The largest number of regressors and of right-hand sides whose four-row
   scratch _ols_frequency_accumulate keeps on the stack, at these fixed
   strides; larger ones use rows, the caller's scratch of 4 (2 n + q) doubles,
   at strides n and q. */
#define OLS_FREQUENCY_STACK_N 64
#define OLS_FREQUENCY_STACK_Q 16

static inline void _ols_frequency_accumulate(Mat x, Mat y, int q, const int *counts, double *restrict gram,
                                             double *restrict cross, double *restrict rows) {
    const int n = x.c;
    if (n <= OLS_FREQUENCY_STACK_N && q <= OLS_FREQUENCY_STACK_Q) {
        double plain[4 * OLS_FREQUENCY_STACK_N], counted[4 * OLS_FREQUENCY_STACK_N], targets[4 * OLS_FREQUENCY_STACK_Q];
        _ols_frequency_accumulate_rows(x, y, q, counts, gram, cross, plain, counted, targets, OLS_FREQUENCY_STACK_N, OLS_FREQUENCY_STACK_Q);
    } else
        _ols_frequency_accumulate_rows(x, y, q, counts, gram, cross, rows, rows + 4 * n, rows + 8 * n, n, q);
}

/* The matrix G whose upper triangle gram holds (n x n), scaled to a unit
   diagonal with scale[a] = 1 / sqrt(G[a][a]) (1 for a diagonal that is not
   positive), and its lower Cholesky factor written into the lower triangle in
   place. A pivot is rejected by mat_chol's rule, L[k][k]^2 <=
   mat_rank_tolerance(n) times the scaled diagonal entry. Returns 0, or the
   1-based index of the first rejected pivot. Scaling first makes the rule a
   test on 1 - R^2 of each regressor on the ones before it, whatever the
   regressors' units. */
static inline int _ols_scaled_cholesky(double *restrict gram, double *restrict scale, int n) {
    for (int a = 0; a < n; a++) scale[a] = gram[(size_t)a * n + a] > 0 ? 1 / sqrt(gram[(size_t)a * n + a]) : 1;
    for (int a = 0; a < n; a++)
        for (int e = a; e < n; e++) {
            gram[(size_t)a * n + e] *= scale[a] * scale[e];
            gram[(size_t)e * n + a] = gram[(size_t)a * n + e];
        }
    const double tolerance = mat_rank_tolerance(n);
    for (int k = 0; k < n; k++) {
        double *restrict rk = gram + (size_t)k * n;
        double diagonal = rk[k], pivot = diagonal;
        for (int l = 0; l < k; l++) pivot -= rk[l] * rk[l];
        if (!(pivot > 0 && pivot > tolerance * diagonal)) return k + 1;
        pivot = sqrt(pivot);
        rk[k] = pivot;
        for (int i = k + 1; i < n; i++) {
            double *restrict ri = gram + (size_t)i * n;
            double s = ri[k];
            for (int l = 0; l < k; l++) s -= ri[l] * rk[l];
            ri[k] = s / pivot;
        }
    }
    return 0;
}

/* Overwrites rhs (n x q, row-major) with the solution of G z = rhs, from the
   factor and scale _ols_scaled_cholesky left. */
static inline void _ols_scaled_cholesky_solve(const double *restrict factor, const double *restrict scale, int n,
                                              double *restrict rhs, int q) {
    for (int a = 0; a < n; a++)
        for (int j = 0; j < q; j++) rhs[(size_t)a * q + j] *= scale[a];
    for (int a = 0; a < n; a++) {
        double *restrict r = rhs + (size_t)a * q;
        for (int l = 0; l < a; l++) {
            const double f = factor[(size_t)a * n + l];
            const double *restrict s = rhs + (size_t)l * q;
            for (int j = 0; j < q; j++) r[j] -= f * s[j];
        }
        const double inverse = 1 / factor[(size_t)a * n + a];
        for (int j = 0; j < q; j++) r[j] *= inverse;
    }
    for (int a = n - 1; a >= 0; a--) {
        double *restrict r = rhs + (size_t)a * q;
        for (int l = a + 1; l < n; l++) {
            const double f = factor[(size_t)l * n + a];
            const double *restrict s = rhs + (size_t)l * q;
            for (int j = 0; j < q; j++) r[j] -= f * s[j];
        }
        const double inverse = 1 / factor[(size_t)a * n + a];
        for (int j = 0; j < q; j++) r[j] *= inverse;
    }
    for (int a = 0; a < n; a++)
        for (int j = 0; j < q; j++) rhs[(size_t)a * q + j] *= scale[a];
}

/* Least squares of every column of y (m x q) on x (m x n) with row i counted
   counts[i] times, a frequency weight: the solution of x' W x beta = x' W y,
   W = diag(counts). counts has m entries, none negative; x and y may be
   strided views. Returns beta, n x q, owned by the caller.

   x' W x is solved scaled to a unit diagonal, by a Cholesky factor whose
   pivots are tested with mat_chol's rule. status NULL: a rejected pivot
   asserts. Otherwise *status is 0, or the 1-based index of the first rejected
   pivot (a regressor numerically dependent on the ones before it on the
   weighted rows), and the returned Mat is empty. */
static inline Mat ols_frequency_weighted(Mat x, Mat y, const int *counts, int *status) {
    const int m = x.r, n = x.c, q = y.c;
    assert(y.r == m && n >= 1 && q >= 1 && "ols_frequency_weighted: x is m x n and y m x q");
    for (int i = 0; i < m; i++) assert(counts[i] >= 0 && "ols_frequency_weighted: a negative count");
    double *buffer = (double*)malloc(((size_t)n * n + (size_t)n * q + n + 4 * (2 * (size_t)n + q)) * sizeof(double));
    assert(buffer);
    double *gram = buffer, *cross = gram + (size_t)n * n, *scale = cross + (size_t)n * q, *rows = scale + n;
    _ols_frequency_accumulate(x, y, q, counts, gram, cross, rows);
    int info = _ols_scaled_cholesky(gram, scale, n);
    if (status) *status = info;
    else assert(info == 0 && "ols_frequency_weighted: x' W x is not numerically positive definite");
    Mat beta = {0};
    if (info == 0) {
        _ols_scaled_cholesky_solve(gram, scale, n, cross, q);
        beta = mat_new(n, q);
        for (int a = 0; a < n; a++)
            for (int j = 0; j < q; j++) AT(beta, a, j) = (mreal)cross[(size_t)a * q + j];
    }
    free(buffer);
    return beta;
}

/*
The draws of a bootstrap that resamples the rows of one least squares fit,
together with each draw's first-order term, eqs. (6.1) and (6.2) of the
procedure docs/REGRESSION_DOCUMENTATION.md cites.

ols_bootstrap_new fits y (m x q) on x (m x n) by ols and keeps the
coefficients beta_hat, the residuals u = y - x beta_hat, the Cholesky factor
of x'x, and the rows of (x'x)^-1 of the f coefficients listed in columns. A
draw that takes row i counts[i] times, W = diag(counts), has least squares
coefficients beta* and first-order term L*, with

    beta* - beta_hat = (x' W x)^-1 x' W u
    L* - beta_hat    = (x'x)^-1 x' W u

since x' W y = x' W x beta_hat + x' W u. With E* the expectation over draws
given the data, E*[L*] = beta_hat when E*[W] = I, which holds for the
circular and the stationary block bootstrap and not for the moving block
bootstrap, and when x'u = 0, which holds because beta_hat is fitted on
exactly the rows resampled. A function of beta* minus its linear
approximation at L* then has the bootstrap mean of the function alone and a
smaller variance across draws.

The object holds every buffer the draws use, so a draw allocates nothing. It
holds a view of x, not a copy, so that several objects fitted on leading rows
of one design share it: x must stay allocated and unchanged until
ols_bootstrap_free, which does not free it.

status is 0, -1 when x or y holds a NaN or an infinity, and otherwise the
1-based index of the first column of x found numerically dependent on the
ones before it, by ols or by the Cholesky factor of x'x. With a status other
than 0 nothing is allocated and the object must not be drawn from.
*/
typedef struct {
    int status;
    int m, n, q, f;
    Mat x; /* m x n, a view of the caller's data rows, not owned */
    Mat beta_hat; /* n x q, ols on the data rows */
    Mat u; /* m x q, y - x beta_hat */
    int *columns; /* the f listed coefficients */
    double *first_rows; /* f x n, their rows of (x'x)^-1 */
    double *first_x; /* m x f, first_rows x_t for every row */
    double *gram, *cross, *scale, *rows, *solved, *delta_rows, *linear_rows; /* draw buffers */
} OlsBootstrap;

static inline void ols_bootstrap_free(OlsBootstrap *b) {
    mat_free(b->beta_hat);
    mat_free(b->u);
    free(b->columns);
    free(b->first_rows);
    free(b->gram);
    *b = (OlsBootstrap){0};
}

static inline OlsBootstrap ols_bootstrap_new(Mat x, Mat y, const int *columns, int f) {
    const int m = x.r, n = x.c, q = y.c;
    assert(y.r == m && m >= n && n >= 1 && q >= 1 && f >= 1 && f <= n && "ols_bootstrap_new: shapes");
    for (int r = 0; r < f; r++) assert(columns[r] >= 0 && columns[r] < n && "ols_bootstrap_new: a listed column outside x");
    OlsBootstrap b = {0};
    OlsFit fit = ols(x, y);
    b.status = fit.status;
    if (fit.status != 0) {
        ols_free(&fit);
        return b;
    }
    b.m = m; b.n = n; b.q = q; b.f = f;
    b.beta_hat = fit.coefficients;
    b.u = fit.residuals;
    b.x = x;
    b.columns = (int*)malloc((size_t)f * sizeof(int));
    b.first_rows = (double*)malloc(((size_t)f * n + (size_t)m * f) * sizeof(double));
    size_t solved = (size_t)n * (f > q ? f : q);
    size_t draw_size = (size_t)n * n + (size_t)n * q + n + 4 * (2 * (size_t)n + q) + solved + 2 * (size_t)f * q;
    b.gram = (double*)malloc(draw_size * sizeof(double));
    int *ones = (int*)malloc((size_t)m * sizeof(int));
    assert(b.columns && b.first_rows && b.gram && ones);
    memcpy(b.columns, columns, (size_t)f * sizeof(int));
    b.first_x = b.first_rows + (size_t)f * n;
    b.cross = b.gram + (size_t)n * n;
    b.scale = b.cross + (size_t)n * q;
    b.rows = b.scale + n;
    b.solved = b.rows + 4 * (2 * (size_t)n + q);
    b.delta_rows = b.solved + solved;
    b.linear_rows = b.delta_rows + (size_t)f * q;

    for (int i = 0; i < m; i++) ones[i] = 1;
    _ols_frequency_accumulate(b.x, b.u, 0, ones, b.gram, NULL, b.rows);
    free(ones);
    int info = _ols_scaled_cholesky(b.gram, b.scale, n);
    if (info) {
        ols_bootstrap_free(&b);
        b.status = info;
        return b;
    }
    /* (x'x)^-1 is symmetric, so the rows of the listed coefficients are its
       columns, the solutions of x'x z = e_c. */
    for (size_t i = 0; i < (size_t)n * f; i++) b.solved[i] = 0;
    for (int r = 0; r < f; r++) b.solved[(size_t)columns[r] * f + r] = 1;
    _ols_scaled_cholesky_solve(b.gram, b.scale, n, b.solved, f);
    for (int r = 0; r < f; r++)
        for (int e = 0; e < n; e++) b.first_rows[(size_t)r * n + e] = b.solved[(size_t)e * f + r];
    for (int t = 0; t < m; t++)
        for (int r = 0; r < f; r++) {
            double s = 0;
            for (int e = 0; e < n; e++) s += b.first_rows[(size_t)r * n + e] * (double)AT(b.x, t, e);
            b.first_x[(size_t)t * f + r] = s;
        }
    return b;
}

/* One draw: delta (n x q) receives beta* - beta_hat and linear (f x q) the
   listed rows of L* - beta_hat, row r for columns[r]. counts has m entries,
   none negative. Returns 0, or the 1-based index of a rejected pivot of
   x' W x, a draw on which some regressor is numerically dependent on the
   others, with delta not written. */
static inline int ols_bootstrap_draw(OlsBootstrap *b, const int *counts, Mat delta, Mat linear) {
    const int n = b->n, q = b->q, f = b->f;
    assert(b->status == 0 && delta.r == n && delta.c == q && linear.r == f && linear.c == q && "ols_bootstrap_draw: shapes");
    _ols_frequency_accumulate(b->x, b->u, q, counts, b->gram, b->cross, b->rows);
    for (int r = 0; r < f; r++) {
        double *restrict out = b->linear_rows + (size_t)r * q;
        for (int j = 0; j < q; j++) out[j] = 0;
        for (int e = 0; e < n; e++) {
            const double a = b->first_rows[(size_t)r * n + e];
            const double *restrict s = b->cross + (size_t)e * q;
            for (int j = 0; j < q; j++) out[j] += a * s[j];
        }
        for (int j = 0; j < q; j++) AT(linear, r, j) = (mreal)out[j];
    }
    int info = _ols_scaled_cholesky(b->gram, b->scale, n);
    if (info) return info;
    _ols_scaled_cholesky_solve(b->gram, b->scale, n, b->cross, q);
    for (int a = 0; a < n; a++)
        for (int j = 0; j < q; j++) AT(delta, a, j) = (mreal)b->cross[(size_t)a * q + j];
    return 0;
}

/* ols_bootstrap_draw restricted to the listed coefficients: delta_rows and
   linear_rows (f x q) receive row r of beta* - beta_hat and of L* - beta_hat
   for columns[r]. With Z = (x' W x)^-1 E, E the f unit columns of the listed
   coefficients, and v_t = Z' x_t,

       rows of beta* - beta_hat = sum_t W_tt v_t u_t'
       rows of L* - beta_hat    = sum_t W_tt a_t u_t',  a_t = first_rows x_t,

   so x' W u (n x q) is never formed, which is cheaper when q is large
   relative to f.
   Returns 0, or the 1-based index of a rejected pivot of x' W x, with
   nothing written. */
static inline int ols_bootstrap_draw_rows(OlsBootstrap *b, const int *counts, Mat delta_rows, Mat linear_rows) {
    const int m = b->m, n = b->n, q = b->q, f = b->f;
    assert(b->status == 0 && delta_rows.r == f && delta_rows.c == q && linear_rows.r == f && linear_rows.c == q
           && "ols_bootstrap_draw_rows: shapes");
    _ols_frequency_accumulate(b->x, b->u, 0, counts, b->gram, NULL, b->rows);
    int info = _ols_scaled_cholesky(b->gram, b->scale, n);
    if (info) return info;
    double *restrict z = b->solved, *restrict dr = b->delta_rows, *restrict lr = b->linear_rows;
    for (size_t i = 0; i < (size_t)n * f; i++) z[i] = 0;
    for (int r = 0; r < f; r++) z[(size_t)b->columns[r] * f + r] = 1;
    _ols_scaled_cholesky_solve(b->gram, b->scale, n, z, f);
    for (size_t i = 0; i < (size_t)f * q; i++) dr[i] = lr[i] = 0;
    /* Four drawn rows per pass over the f x q sums, as in
       _ols_frequency_accumulate: each row's W_tt v_t and W_tt a_t are computed
       first and its row of u is read in place, and every sum is read and written
       once per four rows. A missing fourth row has zero weights. */
    double *restrict v = b->rows, *restrict a = v + 4 * f;
    const mreal *urow[4] = { NULL, NULL, NULL, NULL };
    int drawn = 0;
    for (int t = 0; t <= m; t++) {
        if (t < m && counts[t] > 0) {
            const double c = counts[t];
            const mreal *restrict xt = &AT(b->x, t, 0);
            double *restrict vt = v + drawn * f;
            for (int r = 0; r < f; r++) vt[r] = 0;
            for (int e = 0; e < n; e++) {
                const double xe = c * (double)xt[e];
                const double *restrict ze = z + (size_t)e * f;
                for (int r = 0; r < f; r++) vt[r] += ze[r] * xe;
            }
            for (int r = 0; r < f; r++) a[drawn * f + r] = c * b->first_x[(size_t)t * f + r];
            urow[drawn] = &AT(b->u, t, 0);
            drawn++;
        }
        if (drawn < 4 && !(t == m && drawn)) continue;
        /* any finite row of u serves a missing row, whose weights are zero */
        for (int k = drawn; k < 4; k++) {
            for (int r = 0; r < f; r++) v[k * f + r] = a[k * f + r] = 0;
            urow[k] = urow[0];
        }
        const mreal *restrict u0 = urow[0], *restrict u1 = urow[1], *restrict u2 = urow[2], *restrict u3 = urow[3];
        for (int r = 0; r < f; r++) {
            const double v0 = v[r], v1 = v[f + r], v2 = v[2 * f + r], v3 = v[3 * f + r];
            const double a0 = a[r], a1 = a[f + r], a2 = a[2 * f + r], a3 = a[3 * f + r];
            double *restrict d = dr + (size_t)r * q, *restrict l = lr + (size_t)r * q;
            for (int j = 0; j < q; j++) {
                d[j] += v0 * (double)u0[j] + v1 * (double)u1[j] + v2 * (double)u2[j] + v3 * (double)u3[j];
                l[j] += a0 * (double)u0[j] + a1 * (double)u1[j] + a2 * (double)u2[j] + a3 * (double)u3[j];
            }
        }
        drawn = 0;
    }
    for (int r = 0; r < f; r++)
        for (int j = 0; j < q; j++) {
            AT(delta_rows, r, j) = (mreal)dr[(size_t)r * q + j];
            AT(linear_rows, r, j) = (mreal)lr[(size_t)r * q + j];
        }
    return 0;
}

/*
The second-order bias of least squares coefficients from M independent
replications of the same regression: the least squares case of eq. (5.10) of
the procedure docs/REGRESSION_DOCUMENTATION.md cites, after Rilstone,
Srivastava and Ullah (1996) and Bao and Ullah (2007). The estimating equation
is s_T(beta) = (1/T) sum_t x_t (x_t' beta - y_t), so its Jacobian
H_T = x'x / T does not depend on beta and its second derivative is zero, and
the bias of the coefficients to order 1/T is

    b_beta = -H^-1 C,    C_a = sum_c Cov(H_T,ac, beta_hat_c),

estimated by H_hat, the mean of the M replications' H_T, and

    C_hat = (1 / (M - 1)) sum_r (H_T,r - H_bar)(beta_hat_r - beta_bar).

H_T[r] (n x n) and beta[r] (n x q) are replication r's x'x / T and
coefficients, and any of them may be a view; the q columns of beta are
equations with the same regressors, which share H and are one solve. Returns
b_beta, n x q, owned by the caller. H_hat is solved scaled to a unit diagonal
through mat_chol, and status is mat_chol's: NULL asserts on a rejected pivot,
otherwise the returned Mat is empty when *status is not 0. M is at least 2.
*/
static inline Mat ols_replication_bias(const Mat *H_T, const Mat *beta, int M, int *status) {
    assert(M >= 2 && "ols_replication_bias: a covariance needs at least two replications");
    const int n = H_T[0].r, q = beta[0].c;
    for (int r = 0; r < M; r++)
        assert(H_T[r].r == n && H_T[r].c == n && beta[r].r == n && beta[r].c == q && "ols_replication_bias: shapes");
    double *buffer = (double*)calloc((size_t)n * n + 2 * (size_t)n * q + n, sizeof(double));
    assert(buffer);
    double *H_hat = buffer, *beta_bar = H_hat + (size_t)n * n, *C_hat = beta_bar + (size_t)n * q;
    double *scale = C_hat + (size_t)n * q;
    for (int r = 0; r < M; r++)
        for (int a = 0; a < n; a++) {
            for (int c = 0; c < n; c++) H_hat[(size_t)a * n + c] += (double)AT(H_T[r], a, c);
            for (int j = 0; j < q; j++) beta_bar[(size_t)a * q + j] += (double)AT(beta[r], a, j);
        }
    for (size_t i = 0; i < (size_t)n * n; i++) H_hat[i] /= M;
    for (size_t i = 0; i < (size_t)n * q; i++) beta_bar[i] /= M;
    for (int r = 0; r < M; r++)
        for (int a = 0; a < n; a++)
            for (int c = 0; c < n; c++) {
                double centred = (double)AT(H_T[r], a, c) - H_hat[(size_t)a * n + c];
                const double *mean = beta_bar + (size_t)c * q;
                double *out = C_hat + (size_t)a * q;
                for (int j = 0; j < q; j++) out[j] += centred * ((double)AT(beta[r], c, j) - mean[j]);
            }
    for (int a = 0; a < n; a++) scale[a] = H_hat[(size_t)a * n + a] > 0 ? 1 / sqrt(H_hat[(size_t)a * n + a]) : 1;
    Mat scaled = mat_new(n, n);
    for (int a = 0; a < n; a++)
        for (int c = 0; c < n; c++) AT(scaled, a, c) = (mreal)(H_hat[(size_t)a * n + c] * scale[a] * scale[c]);
    int info = 0;
    Mat factor = mat_chol(scaled, &info);
    if (status) *status = info;
    else assert(info == 0 && "ols_replication_bias: H_hat is not numerically positive definite");
    Mat bias = {0};
    if (info == 0) {
        Mat right = mat_new(n, q);
        for (int a = 0; a < n; a++)
            for (int j = 0; j < q; j++) AT(right, a, j) = (mreal)(C_hat[(size_t)a * q + j] / (M - 1) * scale[a]);
        Mat half = mat_triangular_solve(factor, right, 'L', 'N', 'N');
        bias = mat_triangular_solve(factor, half, 'L', 'T', 'N');
        for (int a = 0; a < n; a++)
            for (int j = 0; j < q; j++) AT(bias, a, j) = -AT(bias, a, j) * (mreal)scale[a];
        mat_free(half);
        mat_free(right);
    }
    mat_free(factor);
    mat_free(scaled);
    free(buffer);
    return bias;
}

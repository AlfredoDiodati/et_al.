/* Flat-pointer entry point to lp_nl, for
   tests/correctness/lp_nl_reference_agreement.py to call through ctypes and
   compare against lpirfs. Built once per precision: liblp_nl_f64.so with
   -DMAT_DOUBLE and liblp_nl_f32.so without. y is K x T row-major, one row
   per variable, and the switching series T long; each state's responses
   come back K x (hor + 1) x K row-major, followed by their low and their up
   band, computed as lpirfs does by default with the confint of 1.96 its
   callers here pass: Newey-West at lag h, no adjustment. */
#include "../../lp/lp_nl.h"

int c_is_double(void) { return sizeof(mreal) == sizeof(double); }

static const LpBands lpirfs_bands = { 1.96, 1, -1, 0 };

static void copy_tensor(mreal *out, Tensor t) { memcpy(out, t.d, tensor_size(t) * sizeof(mreal)); }

/* Returns the VAR's Cholesky status, or -1 for a NaN or an infinity in the
   data; s1, s2 and fz are untouched unless it is 0. */
int c_lp_nl(int K, int T, int lags_lin, int lags_nl, int hor, int shock_type, int use_logistic, int use_hp,
            double lambda, double gamma, int lag_switching, mreal *y, mreal *switching, mreal *s1, mreal *s2, mreal *fz) {
    Mat data = { K, T, T, y }, weight_source = { T, 1, 1, switching };
    LpNlSpec spec = { { K, lags_lin, hor, (LpShockType)shock_type, VAR_SIGMA_ML, LP_ROWS_PER_HORIZON }, lags_nl, use_logistic, use_hp, lambda,
                      gamma, lag_switching };
    LpNlFit fit = lp_nl_with_bands(data, weight_source, spec, lpirfs_bands);
    int status = fit.notes.var_ols_status < 0 ? -1 : fit.notes.var_chol_status;
    if (status == 0) {
        size_t size = tensor_size(fit.irf_s1_mean);
        copy_tensor(s1, fit.irf_s1_mean);
        copy_tensor(s1 + size, fit.irf_s1_low);
        copy_tensor(s1 + 2 * size, fit.irf_s1_up);
        copy_tensor(s2, fit.irf_s2_mean);
        copy_tensor(s2 + size, fit.irf_s2_low);
        copy_tensor(s2 + 2 * size, fit.irf_s2_up);
        memcpy(fz, fit.fz.d, (size_t)T * sizeof(mreal));
    }
    lp_nl_fit_free(&fit);
    return status;
}

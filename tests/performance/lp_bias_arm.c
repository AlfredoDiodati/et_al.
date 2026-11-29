/* One tree's copy of the call tests/performance/lp_bias_candidates.c times;
   see lp_bias_arm.h. Compiled with -I<tree> and -DLP_BIAS_ARM_ENTRY=<name>. */
#include "lp/lp_bias.h"
#include "lp/lp_nl_causal.h"
#include "lp_bias_arm.h"

void LP_BIAS_ARM_ENTRY(int series, int state_dependent, int common, int draws, double *out) {
    const int K = LP_BIAS_ARM_K, T = LP_BIAS_ARM_T, hor = LP_BIAS_ARM_HOR;
    Rng data = rng_new(20261230, (uint64_t)series);
    Mat y = mat_new(K, T), switching = mat_new(T, 1);
    double level = 100;
    for (int t = 0; t < T; t++) {
        for (int k = 0; k < K; k++) {
            double own = t ? 0.5 * (double)AT(y, k, t - 1) : 0, other = t && k ? 0.1 * (double)AT(y, k - 1, t - 1) : 0;
            AT(y, k, t) = (mreal)(own + other + rng_normal(&data));
        }
        level += rng_normal(&data);
        AT(switching, t, 0) = (mreal)level;
    }
    LpSpec lin = { K, LP_BIAS_ARM_LAGS, hor, LP_SHOCK_UNIT, VAR_SIGMA_ML, common ? LP_ROWS_COMMON : LP_ROWS_PER_HORIZON };
    LpNlSpec nl = { lin, LP_BIAS_ARM_LAGS, 1, 1, 1600, 2, 1 };
    LpBootstrapOptions options = { 0.01, draws, draws, 100000 };
    Rng rng = rng_new(20261231, (uint64_t)series);
    const int block = K * (hor + 1) * K;
    for (int i = 0; i < LP_BIAS_ARM_VALUES; i++) out[i] = 0;
    if (!state_dependent) {
        LpLinFit fit = lp_lin(y, lin);
        LpLinBootstrapBias bias = lp_lin_bootstrap_bias(y, lin, fit.d, &rng, options);
        for (int i = 0; i < block && bias.irf_lin_bias.d; i++) out[i] = (double)bias.irf_lin_bias.d[i];
        int settings[5] = { bias.l, bias.B, bias.redrawn, bias.rule_met, bias.status };
        for (int i = 0; i < 5; i++) out[2 * block + i] = settings[i];
        lp_lin_bootstrap_bias_free(&bias);
        lp_lin_fit_free(&fit);
    } else {
        LpNlFit fit = lp_nl_causal(y, switching, nl);
        LpNlBootstrapBias bias = lp_nl_bootstrap_bias(y, fit.fz, nl, fit.d, &rng, options);
        for (int i = 0; i < block && bias.irf_s1_bias.d; i++) {
            out[i] = (double)bias.irf_s1_bias.d[i];
            out[block + i] = (double)bias.irf_s2_bias.d[i];
        }
        int settings[5] = { bias.l, bias.B, bias.redrawn, bias.rule_met, bias.status };
        for (int i = 0; i < 5; i++) out[2 * block + i] = settings[i];
        lp_nl_bootstrap_bias_free(&bias);
        lp_nl_fit_free(&fit);
    }
    mat_free(y); mat_free(switching);
}

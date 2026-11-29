#include <sys/stat.h>
#include "lp/lp_bias.h"
#include "lp/lp_nl_causal.h"

/* The finite-sample bias of local projection responses, the two estimates of
   lp/lp_bias.h, with public functions only.

   Data: 3 series over 150 periods, a VAR(1) with coefficient 0.6 on each own
   lag and standard normal shocks, and a random walk as the switching series;
   replication r from rng_new(5, r). Settings: 2 lags, horizon 8, unit shocks;
   the state-dependent model with the causal HP weight at lambda 1600 and
   gamma 2, lagged one period.

   The example shows:
   1. the simulation bias of both models from 200 replications, the
      regressions of each replication being all it needs;
   2. the bias of one series, replication 0, by the circular block bootstrap,
      on each horizon's own rows and on common rows, with the block length,
      the draws and whether the stopping rule was met;
   3. the responses less their bias, the quantity a bias-corrected loss uses.

   Results go to examples/out/lp_bias_example_report.txt. */

enum { K = 3, T = 150, HOR = 8, M = 200 };

static void simulate(int r, Mat y, Mat switching) {
    Rng rng = rng_new(5, (uint64_t)r);
    double level = 0;
    for (int t = 0; t < T; t++) {
        for (int k = 0; k < K; k++) AT(y, k, t) = (mreal)((t ? 0.6 * (double)AT(y, k, t - 1) : 0) + rng_normal(&rng));
        level += rng_normal(&rng);
        AT(switching, t, 0) = (mreal)level;
    }
}

int main(void) {
    mkdir("examples/out", 0755);
    FILE *out = fopen("examples/out/lp_bias_example_report.txt", "w");
    assert(out && "cannot open examples/out/lp_bias_example_report.txt for writing");
    Mat y = mat_new(K, T), switching = mat_new(T, 1);

    for (int rows = 0; rows < 2; rows++) {
        LpSpec lin = { K, 2, HOR, LP_SHOCK_UNIT, VAR_SIGMA_ML, (LpRows)rows };
        LpNlSpec nl = { lin, 2, 1, 1, 1600, 2, 1 };
        fprintf(out, "%s\n\n", rows ? "Common rows: every horizon on the rows of horizon 8" : "Each horizon on all its rows");

        /* 1. The simulation bias from M replications. */
        LpRegressions *lin_runs = malloc(M * sizeof(LpRegressions)), *nl_runs = malloc(M * sizeof(LpRegressions));
        assert(lin_runs && nl_runs);
        for (int r = 0; r < M; r++) {
            simulate(r, y, switching);
            lin_runs[r] = lp_lin_regressions(y, lin);
            LpNlFit fit = lp_nl_causal(y, switching, nl);
            nl_runs[r] = lp_nl_regressions(y, fit.fz, nl);
            lp_nl_fit_free(&fit);
        }
        LpLinSimulationBias lin_simulation = lp_lin_simulation_bias(lin_runs, M, lin);
        LpNlSimulationBias nl_simulation = lp_nl_simulation_bias(nl_runs, M, nl);
        fprintf(out, "1. Simulation bias from %d replications (status %d linear, %d state-dependent)\n", M,
                lin_simulation.status, nl_simulation.status);

        /* 2. The bias of replication 0 alone. */
        simulate(0, y, switching);
        LpLinFit lin_fit = lp_lin(y, lin);
        LpNlFit nl_fit = lp_nl_causal(y, switching, nl);
        Rng rng = rng_new(6, (uint64_t)rows);
        LpBootstrapOptions options = lp_bootstrap_default_options();
        LpLinBootstrapBias lin_bootstrap = lp_lin_bootstrap_bias(y, lin, lin_fit.d, &rng, options);
        LpNlBootstrapBias nl_bootstrap = lp_nl_bootstrap_bias(y, nl_fit.fz, nl, nl_fit.d, &rng, options);
        fprintf(out, "2. Bootstrap of replication 0: linear l %d, B %d, redrawn %d, rule met %d (status %d); "
                     "state-dependent l %d, B %d, redrawn %d, rule met %d (status %d)\n",
                lin_bootstrap.l, lin_bootstrap.B, lin_bootstrap.redrawn, lin_bootstrap.rule_met, lin_bootstrap.status,
                nl_bootstrap.l, nl_bootstrap.B, nl_bootstrap.redrawn, nl_bootstrap.rule_met, nl_bootstrap.status);

        /* 3. The response of variable 1 to shock 1, its two bias estimates and
           the response less b_d. */
        fprintf(out, "3. Response of variable 1 to shock 1 on replication 0\n");
        fprintf(out, "   h  linear: response, simulation bias, b_d, response - b_d | state 2: response, simulation bias, b_d, response - b_d\n");
        for (int h = 0; h <= HOR; h++) {
            double response = (double)TAT3(lin_fit.irf_lin_mean, 0, h, 0), b_d = (double)TAT3(lin_bootstrap.irf_lin_bias, 0, h, 0);
            double response2 = (double)TAT3(nl_fit.irf_s2_mean, 0, h, 0), b_d2 = (double)TAT3(nl_bootstrap.irf_s2_bias, 0, h, 0);
            fprintf(out, "  %2d  %9.5f %9.5f %9.5f %9.5f | %9.5f %9.5f %9.5f %9.5f\n", h, response,
                    (double)TAT3(lin_simulation.irf_lin_bias, 0, h, 0), b_d, response - b_d, response2,
                    (double)TAT3(nl_simulation.irf_s2_bias, 0, h, 0), b_d2, response2 - b_d2);
        }
        fprintf(out, "\n");

        lp_lin_bootstrap_bias_free(&lin_bootstrap);
        lp_nl_bootstrap_bias_free(&nl_bootstrap);
        lp_lin_simulation_bias_free(&lin_simulation);
        lp_nl_simulation_bias_free(&nl_simulation);
        lp_lin_fit_free(&lin_fit);
        lp_nl_fit_free(&nl_fit);
        for (int r = 0; r < M; r++) { lp_regressions_free(&lin_runs[r]); lp_regressions_free(&nl_runs[r]); }
        free(lin_runs); free(nl_runs);
    }
    fclose(out);
    mat_free(y); mat_free(switching);
    return 0;
}

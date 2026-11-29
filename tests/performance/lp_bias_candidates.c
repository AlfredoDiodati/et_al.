/*
A candidate version of lp/lp_bias.h's bootstrap (and of the regression.h and
random/block_bootstrap.h code under it) against a baseline source tree, on
the shape of local projection the scoredriven_validation calibration fits.

Each tree is compiled into its own copy of tests/performance/lp_bias_arm.c.
Series j, one per hardware thread: 5 variables over 400 periods, each an
AR(1) with coefficient 0.5 on its own lag and 0.1 on the previous variable's,
standard normal errors, a random walk around 100 as the switching series,
rng_new(20261230, j). Models: lp_lin, and lp_nl_causal at lambda 1600 and
gamma 2, lagged, both with 4 lags, 15 horizons and unit shocks; each on each
horizon's own rows and on common rows. The bootstrap runs exactly B draws
(step = max_draws = B), from rng_new(20261231, j).

1. Agreement: every b_d and setting of every series from both trees,
   compared byte for byte; the count of differing values and the largest gap,
   as a share of the largest b_d of its series, are reported, and the binary
   exits 1 when any value differs.
2. Time: the wall time of one parallel region in which every thread runs its
   own series, the clock read once per region. One discarded region per tree
   first, then 3 pairs with the baseline first and 3 with the candidate
   first; the ratio candidate / baseline within each pair is reported.

Writes out/lp_bias_candidates_report.txt.
   make bench-lp_bias_candidates LP_BIAS_BASELINE=<tree>
*/
#include "lp_bias_arm.h"
#include <assert.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

void lp_bias_arm_baseline(int series, int state_dependent, int common, int draws, double *out);
void lp_bias_arm_candidate(int series, int state_dependent, int common, int draws, double *out);
typedef void (*Arm)(int, int, int, int, double *);

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

static double region(Arm arm, int workers, int state_dependent, int common, int draws, double *out) {
    double start = now();
    #pragma omp parallel for num_threads(workers) schedule(static, 1)
    for (int j = 0; j < workers; j++) arm(j, state_dependent, common, draws, out + (size_t)j * LP_BIAS_ARM_VALUES);
    return now() - start;
}

int main(void) {
    mkdir("out", 0777);
    int workers = omp_get_max_threads();
    double *a = malloc((size_t)workers * LP_BIAS_ARM_VALUES * sizeof(double));
    double *b = malloc((size_t)workers * LP_BIAS_ARM_VALUES * sizeof(double));
    FILE *report = fopen("out/lp_bias_candidates_report.txt", "w");
    assert(a && b && report);
    fprintf(report, "%d threads, each bootstrapping its own series side by side; seconds per parallel region\n\n", workers);
    const char *names[4] = { "linear, own rows", "state-dependent, own rows", "linear, common rows", "state-dependent, common rows" };
    const int draws[4] = { 600, 300, 1500, 800 };
    int failed = 0;
    for (int config = 0; config < 4; config++) {
        int state_dependent = config % 2, common = config / 2;
        region(lp_bias_arm_baseline, workers, state_dependent, common, draws[config], a);
        region(lp_bias_arm_candidate, workers, state_dependent, common, draws[config], b);
        /* a gap is measured against the largest b_d of its series, since
           single entries of b_d can be arbitrarily close to zero */
        long differ = 0;
        double worst = 0;
        for (int j = 0; j < workers; j++) {
            const double *x = a + (size_t)j * LP_BIAS_ARM_VALUES, *y = b + (size_t)j * LP_BIAS_ARM_VALUES;
            double scale = 0;
            for (int i = 0; i < LP_BIAS_ARM_VALUES - 5; i++) scale = fmax(scale, fabs(x[i]));
            for (int i = 0; i < LP_BIAS_ARM_VALUES; i++)
                if (memcmp(&x[i], &y[i], sizeof(double))) {
                    differ++;
                    worst = fmax(worst, fabs(x[i] - y[i]) / fmax(i < LP_BIAS_ARM_VALUES - 5 ? scale : fabs(x[i]), 1e-300));
                }
        }
        if (differ) failed = 1;
        fprintf(report, "%s, B = %d: %ld of %ld values differ (largest gap %.2e of the series' largest b_d)\n  candidate / baseline:",
                names[config], draws[config], differ, (long)workers * LP_BIAS_ARM_VALUES, worst);
        for (int order = 0; order < 2; order++)
            for (int pair = 0; pair < 3; pair++) {
                double base, candidate;
                if (order == 0) {
                    base = region(lp_bias_arm_baseline, workers, state_dependent, common, draws[config], a);
                    candidate = region(lp_bias_arm_candidate, workers, state_dependent, common, draws[config], b);
                } else {
                    candidate = region(lp_bias_arm_candidate, workers, state_dependent, common, draws[config], b);
                    base = region(lp_bias_arm_baseline, workers, state_dependent, common, draws[config], a);
                }
                fprintf(report, " %s %.3f/%.3f = %.3f;", order ? "(candidate first)" : "(baseline first)", candidate, base, candidate / base);
            }
        fprintf(report, "\n\n");
        fflush(report);
    }
    fclose(report);
    FILE *back = fopen("out/lp_bias_candidates_report.txt", "r");
    char line[4096];
    while (fgets(line, sizeof line, back)) fputs(line, stdout);
    fclose(back);
    free(a); free(b);
    return failed;
}

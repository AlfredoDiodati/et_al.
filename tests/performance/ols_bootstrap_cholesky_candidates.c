/*
Which factor and solve ols_bootstrap_draw should use, measured with every
hardware thread running its own bootstrap side by side, as a Monte Carlo of
bootstrap bias estimates runs it.

Three versions of one draw, identical up to the part named:

- shipped: regression.h's ols_bootstrap_draw, the scaled normal equations
  factored and solved by the scalar loops _ols_scaled_cholesky and
  _ols_scaled_cholesky_solve, in the object's own buffers;
- potrf: the same accumulation and scaling, factored by linalg/factor.h's
  _potrf and solved by _potrs (blocked, through ?syrk, ?gemm and ?trsm, with
  the scratch _potrf_unblocked allocates), the pivot rule applied to the
  factor afterwards;
- original: the code this was ported from (scoredriven_validation's
  montecarlo/lp_regressions.h), whose accumulation copies the four rows into
  fixed-size stack arrays rather than into the object's heap scratch.

Data: per thread j, a K = 5 series of T = 397 periods, every variable an
AR(1) with coefficient 0.5 and standard normal errors, rng_new(20261207, j),
and a logistic weight F_t = 1 / (1 + exp(-z_t)) of an independent AR(1) z_t.
Designs as lp/lp.h and lp/lp_nl.h build them at 4 lags: linear 1 + 20
columns, state-dependent 1 + 40 columns ([1, lags (1 - F), lags F]). Horizon
h = 1..15 regresses the 5 variables h - 1 periods ahead on the first
393 - h + 1 rows, so 393 to 379 rows. One draw is a circular block draw of
every horizon's rows at block length 3 followed by the draw of every horizon,
the 5 first-lag coefficients (10 for the state-dependent model) listed. The
counts come from rng_new(20261208, j) and are the same for the three
versions, whose outputs are compared.

Timed: the wall time of one parallel region in which every thread runs 400
draws of its own series, read once per region. Each pair of versions is run 3
times in one order and 3 times in the other, alternating within the pair, and
the ratio within each run of a pair is reported. Built at float64
(STAT_CFLAGS), since _potrf works in mreal and the draws in double.

make bench-ols_bootstrap_cholesky_candidates; writes
out/ols_bootstrap_cholesky_candidates_report.txt.
*/
#include "../../regression.h"
#include "../../random/block_bootstrap.h"
#include <cblas.h>
#include <omp.h>
#include <sys/stat.h>
#include <time.h>

#define K 5
#define P 4
#define T 397
#define HOR 15
#define DRAWS 400
#define BLOCK 3
#define N_MAX (1 + 2 * K * P)

_Static_assert(sizeof(mreal) == sizeof(double), "built at float64 only");

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

typedef struct {
    Mat x[2], targets; /* designs over the 393 rows, and y_{t+h-1} for h = 1..15 */
    OlsBootstrap horizon[2][HOR];
    int columns[2][2 * K], f[2];
    int *rows, *counts;
    Mat delta, linear;
    double sum[3][2]; /* a checksum of every delta, per version and model */
} Job;

static Job job_new(int j) {
    Job job = {0};
    Rng rng = rng_new(20261207, (uint64_t)j);
    double y[K][T], z = 0;
    double weight[T];
    for (int k = 0; k < K; k++) y[k][0] = rng_normal(&rng);
    for (int t = 0; t < T; t++) {
        if (t) for (int k = 0; k < K; k++) y[k][t] = 0.5 * y[k][t - 1] + rng_normal(&rng);
        z = 0.8 * z + rng_normal(&rng);
        weight[t] = 1 / (1 + exp(-z));
    }
    int rows = T - P;
    job.x[0] = mat_new(rows, 1 + K * P);
    job.x[1] = mat_new(rows, 1 + 2 * K * P);
    job.targets = mat_new(rows, K * HOR);
    for (int r = 0; r < rows; r++) {
        int t = r + P;
        AT(job.x[0], r, 0) = 1;
        AT(job.x[1], r, 0) = 1;
        for (int lag = 1; lag <= P; lag++)
            for (int k = 0; k < K; k++) {
                int c = (lag - 1) * K + k;
                double v = y[k][t - lag];
                AT(job.x[0], r, 1 + c) = v;
                AT(job.x[1], r, 1 + c) = v * (1 - weight[t]);
                AT(job.x[1], r, 1 + K * P + c) = v * weight[t];
            }
        for (int h = 1; h <= HOR; h++)
            for (int k = 0; k < K; k++) AT(job.targets, r, (h - 1) * K + k) = t + h - 1 < T ? y[k][t + h - 1] : 0;
    }
    for (int model = 0; model < 2; model++) {
        job.f[model] = (model + 1) * K;
        for (int s = 0; s <= model; s++)
            for (int m = 0; m < K; m++) job.columns[model][s * K + m] = 1 + s * K * P + m;
        for (int h = 1; h <= HOR; h++) {
            int m = rows - h + 1;
            Mat x = mat_slice(job.x[model], 0, m, 0, job.x[model].c);
            Mat target = mat_slice(job.targets, 0, m, (h - 1) * K, h * K);
            job.horizon[model][h - 1] = ols_bootstrap_new(x, target, job.columns[model], job.f[model]);
            assert(job.horizon[model][h - 1].status == 0);
        }
    }
    job.rows = malloc((size_t)rows * sizeof(int));
    job.counts = malloc((size_t)rows * sizeof(int));
    job.delta = mat_new(N_MAX, K);
    job.linear = mat_new(2 * K, K);
    return job;
}

/* The potrf version of ols_bootstrap_draw. */
static int draw_potrf(OlsBootstrap *b, const int *counts, double *delta) {
    const int n = b->n, q = b->q;
    _ols_frequency_accumulate(b->x, b->u, q, counts, b->gram, b->cross, b->rows);
    for (int r = 0; r < b->f; r++) {
        double *out = b->linear_rows + (size_t)r * q;
        for (int j = 0; j < q; j++) out[j] = 0;
        for (int e = 0; e < n; e++)
            for (int j = 0; j < q; j++) out[j] += b->first_rows[(size_t)r * n + e] * b->cross[(size_t)e * q + j];
    }
    for (int a = 0; a < n; a++) b->scale[a] = b->gram[a * n + a] > 0 ? 1 / sqrt(b->gram[a * n + a]) : 1;
    for (int a = 0; a < n; a++)
        for (int e = a; e < n; e++) {
            b->gram[a * n + e] *= b->scale[a] * b->scale[e];
            b->gram[e * n + a] = b->gram[a * n + e];
        }
    if (_potrf(b->gram, n, n)) return 1;
    double tolerance = mat_rank_tolerance(n);
    for (int k = 0; k < n; k++)
        if (b->gram[k * n + k] * b->gram[k * n + k] <= tolerance) return k + 1;
    for (int a = 0; a < n; a++)
        for (int j = 0; j < q; j++) b->cross[a * q + j] *= b->scale[a];
    _potrs(n, q, b->gram, n, b->cross, q);
    for (int a = 0; a < n; a++)
        for (int j = 0; j < q; j++) delta[a * q + j] = b->cross[a * q + j] * b->scale[a];
    return 0;
}

/* The original accumulation, with its stack arrays sized at compile time. */
static void original_accumulate(Mat x, Mat y, int q, const int *counts, double *restrict gram, double *restrict cross) {
    const int m = x.r, n = x.c;
    for (int i = 0; i < n * n; i++) gram[i] = 0;
    for (int i = 0; i < n * q; i++) cross[i] = 0;
    double rows_x[4][N_MAX], rows_cx[4][N_MAX], rows_y[4][K];
    int n_drawn = 0;
    for (int i = 0; i <= m; i++) {
        if (i < m && counts[i]) {
            const double c = counts[i];
            const mreal *xi = &AT(x, i, 0);
            for (int e = 0; e < n; e++) {
                rows_x[n_drawn][e] = xi[e];
                rows_cx[n_drawn][e] = c * xi[e];
            }
            const mreal *yi = &AT(y, i, 0);
            for (int j = 0; j < q; j++) rows_y[n_drawn][j] = yi[j];
            n_drawn++;
        }
        if (n_drawn < 4 && !(i == m && n_drawn)) continue;
        for (int r = n_drawn; r < 4; r++) {
            for (int e = 0; e < n; e++) rows_x[r][e] = rows_cx[r][e] = 0;
            for (int j = 0; j < q; j++) rows_y[r][j] = 0;
        }
        for (int a = 0; a < n; a++) {
            const double s0 = rows_cx[0][a], s1 = rows_cx[1][a], s2 = rows_cx[2][a], s3 = rows_cx[3][a];
            double *restrict g = gram + a * n, *restrict r = cross + a * q;
            for (int e = a; e < n; e++)
                g[e] += s0 * rows_x[0][e] + s1 * rows_x[1][e] + s2 * rows_x[2][e] + s3 * rows_x[3][e];
            for (int j = 0; j < q; j++)
                r[j] += s0 * rows_y[0][j] + s1 * rows_y[1][j] + s2 * rows_y[2][j] + s3 * rows_y[3][j];
        }
        n_drawn = 0;
    }
}

static int draw_original(OlsBootstrap *b, const int *counts, double *delta) {
    const int n = b->n, q = b->q;
    original_accumulate(b->x, b->u, q, counts, b->gram, b->cross);
    for (int r = 0; r < b->f; r++) {
        double *out = b->linear_rows + (size_t)r * q;
        for (int j = 0; j < q; j++) out[j] = 0;
        for (int e = 0; e < n; e++)
            for (int j = 0; j < q; j++) out[j] += b->first_rows[(size_t)r * n + e] * b->cross[(size_t)e * q + j];
    }
    int status = _ols_scaled_cholesky(b->gram, b->scale, n);
    if (status) return status;
    _ols_scaled_cholesky_solve(b->gram, b->scale, n, b->cross, q);
    for (int i = 0; i < n * q; i++) delta[i] = b->cross[i];
    return 0;
}

/* DRAWS draws of every horizon of one model with one version; returns 0 or
   the number of rejected draws. */
static int run(Job *job, int model, int version) {
    Rng rng = rng_new(20261208, (uint64_t)model);
    int rejected = 0;
    double *delta = job->delta.d, sum = 0;
    for (int b = 0; b < DRAWS; b++)
        for (int h = 1; h <= HOR; h++) {
            OlsBootstrap *o = &job->horizon[model][h - 1];
            circular_block_bootstrap_rows(&rng, o->m, BLOCK, job->rows);
            for (int i = 0; i < o->m; i++) job->counts[i] = 0;
            for (int i = 0; i < o->m; i++) job->counts[job->rows[i]]++;
            int status;
            if (version == 0) {
                Mat d = { o->n, K, K, job->delta.d }, l = { o->f, K, K, job->linear.d };
                status = ols_bootstrap_draw(o, job->counts, d, l);
            } else if (version == 1) status = draw_potrf(o, job->counts, delta);
            else status = draw_original(o, job->counts, delta);
            if (status) { rejected++; continue; }
            for (int i = 0; i < o->n * K; i++) sum += delta[i];
        }
    job->sum[version][model] = sum;
    return rejected;
}

static double time_version(Job *jobs, int workers, int model, int version) {
    int rejected = 0;
    double start = now();
    #pragma omp parallel for num_threads(workers) schedule(static, 1) reduction(+:rejected)
    for (int j = 0; j < workers; j++) rejected += run(&jobs[j], model, version);
    double elapsed = now() - start;
    assert(rejected == 0 && "a draw had no Cholesky factor");
    return elapsed;
}

int main(void) {
    mkdir("out", 0777);
    openblas_set_num_threads(1);
    int workers = omp_get_max_threads();
    Job *jobs = malloc((size_t)workers * sizeof(Job));
    for (int j = 0; j < workers; j++) jobs[j] = job_new(j);
    FILE *report = fopen("out/ols_bootstrap_cholesky_candidates_report.txt", "w");
    assert(report);
    const char *name[3] = { "shipped", "potrf", "original" };
    const char *model_name[2] = { "linear, 21 regressors", "state-dependent, 41 regressors" };
    fprintf(report, "%d threads, each running %d draws of all %d horizons of its own series side by side;\n"
                    "wall time of the whole parallel region in seconds, OpenBLAS (%s) at 1 thread per caller\n\n",
            workers, DRAWS, HOR, openblas_get_parallel() == OPENBLAS_OPENMP ? "OpenMP" : "pthread or sequential");
    for (int model = 0; model < 2; model++) {
        for (int j = 0; j < workers; j++) { run(&jobs[j], model, 0); }
        fprintf(report, "%s\n", model_name[model]);
        for (int other = 1; other <= 2; other++) {
            fprintf(report, "  %s against shipped:", name[other]);
            for (int order = 0; order < 2; order++)
                for (int pair = 0; pair < 3; pair++) {
                    double a, b;
                    if (order == 0) { a = time_version(jobs, workers, model, 0); b = time_version(jobs, workers, model, other); }
                    else { b = time_version(jobs, workers, model, other); a = time_version(jobs, workers, model, 0); }
                    fprintf(report, " %s %.3f/%.3f = %.2f;", order ? "(other first)" : "(shipped first)", b, a, b / a);
                }
            double gap = 0;
            for (int j = 0; j < workers; j++)
                gap = fmax(gap, fabs(jobs[j].sum[other][model] - jobs[j].sum[0][model]) / fmax(1, fabs(jobs[j].sum[0][model])));
            fprintf(report, "\n  checksum of every delta, largest relative gap to shipped over threads: %.2e\n", gap);
        }
        fprintf(report, "\n");
    }
    fclose(report);
    FILE *back = fopen("out/ols_bootstrap_cholesky_candidates_report.txt", "r");
    char line[2048];
    while (fgets(line, sizeof line, back)) fputs(line, stdout);
    fclose(back);
    return 0;
}

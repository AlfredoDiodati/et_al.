/*
Can every header in this library be included in one translation unit.

This project is header-only and C has one flat namespace. Nothing anywhere -
no test, no example, no benchmark - includes more than four of these headers at
once, and the four that do are all from the same family. So two headers that
both define a function named fit, an object-like macro redefined with different
text, or a header that only compiles because whatever included it first
happened to pull in <string.h>, are all invisible today and all land on the
first user who includes two modules together.

docs/IMPLEMENTING_A_MODEL.md's policy already anticipates the first of
those: "the prefix comes back when the file moves into a shared library,
because C has one flat namespace and two models cannot both export fit."
Nothing enforced it until this file.

There are two translation units on purpose. This one includes every header in
declaration order; header_composition_reverse.c includes them in the opposite
order and the two are linked into one binary. Two units rather than two orders
in one file, because a duplicate external symbol is a link-time failure and one
unit cannot produce it. The reverse order matters separately: a header that
compiles only when something else came first passes in one order and fails in
the other.

The binary is built twice, once at float64 and once at float32 (the Makefile's
header_composition and header_composition_f32 targets), because the two select
different bodies through MAT_DOUBLE and only one can be compiled at a time.
float32 is what an install produces by default, so it is the configuration a
user most often compiles against.

Compiling is most of the assertion. What runs is a handful of calls, one per
module, chosen to be the cheapest thing each header offers - enough that the
linker has to resolve a symbol from every one of them rather than discarding
the lot as unused.
*/

/* Root headers, then every subdirectory, in the order README.md's "Directory
   structure" lists them. */
#include "../../linalg/mat.h"
#include "../../linalg/tensor.h"
#include "../../linalg/factor.h"
#include "../../linalg/decomp.h"
#include "../../linalg/solver.h"
#include "../../ad.h"
#include "../../special.h"
#include "../../random/random.h"
#include "../../stats.h"
#include "../../regression.h"
#include "../../json.h"
#include "../../frame/gzip.h"
#include "../../basis/poly.h"
#include "../../basis/spline.h"
#include "../../filter/hp.h"
#include "../../filter/kalman.h"
#include "../../ss/dynamic_factor.h"
#include "../../inference/mcs.h"
#include "../../inference/fast_mcs.h"
#include "../../inference/unit_root.h"
#include "../../inference/cointegration.h"
#include "../../inference/qlr_test.h"
#include "../../inference/sign_restrictions.h"
#include "../../dist/broadcast.h"
#include "../../dist/gauss.h"
#include "../../dist/chi_squared.h"
#include "../../dist/student.h"
#include "../../dist/mv/gauss.h"
#include "../../dist/mv/student.h"
#include "../../dist/mv/student_traced.h"
#include "../../dist/mv/matgauss.h"
#include "../../solver/optimizer.h"
#include "../../solver/adam.h"
#include "../../solver/lbfgs.h"
#include "../../solver/brent.h"
#include "../../frame/frame.h"
#include "../../frame/csv.h"
#include "../../frame/txt.h"
#include "../../frame/npy.h"
#include "../../frame/npz.h"
#include "../../frame/rdata.h"
#include "../../frame/sql.h"
#include "../../frame/join.h"
#include "../../cluster/cluster.h"
#include "../../nn/mlp.h"
#include "../../sd/qvarma.h"
#include "../../sd/score_driven_location.h"
#include "../../varima/var.h"
#include "../../lp/lp.h"
#include "../../lp/lp_nl.h"
#include "../../lp/lp_nl_causal.h"

#include <stdio.h>

int reverse_order_unit_compiles(void);

/* One call per module, so every header contributes at least one symbol the
   linker has to find. The values are checked where checking is a line rather
   than a fixture: this file's subject is composition, and the modules' own
   suites are where their numbers are verified. */
static int touch_every_module(void) {
    int problems = 0;

    Mat a = mat_lit(2, 2, 4.f, 1.f, 1.f, 3.f);
    Mat identity = mat_eye(2);
    Mat product = mat_mul(a, identity);
    if (MABS(AT(product, 0, 0) - 4.f) > 1e-4f) problems++;

    /* linalg/tensor.h: a rank-2 tensor is the same buffer as the Mat above,
       so this also checks that the two headers agree about the layout rather
       than only that both linked. */
    Tensor ta = mat_as_tensor(a);
    Tensor scaled = tensor_scale(ta, (mreal)2);
    if (MABS(TAT2(scaled, 0, 0) - 8.f) > 1e-4f) problems++;
    if (MABS(tensor_sum(ta) - 9.f) > 1e-4f) problems++;
    tensor_free(scaled);

    Mat chol = mat_chol(a, NULL);
    if (chol.r != 2) problems++;
    if (mat_det(a) <= 0) problems++;

    Vec b = mat_lit(2, 1, 1.f, 2.f);
    Vec x = vec_solve(a, b);
    if (x.r != 2) problems++;

    Tape *tape = tape_new();
    Node *leaf = ad_leaf(tape, b);
    Node *squared = ad_emul(tape, leaf, leaf);
    Node *total = ad_sum(tape, squared);
    tape_backward(tape, total);
    tape_free(tape);

    if (gauss_standard_cdf(0) < 0.4 || gauss_standard_cdf(0) > 0.6) problems++;
    if (gauss_standard_quantile(0.5) != 0) problems++;
    if (chi_squared_sf(0, 3) != 1) problems++;
    if (special_digamma(1) > 0) problems++;

    Rng rng = rng_new(1ull, 0);
    if (rng_uniform(&rng) < 0 || rng_uniform(&rng) >= 1) problems++;

    if (MABS(stats_mean(b) - 1.5f) > 1e-4f) problems++;

    Mat ones = mat_lit(2, 1, 1.f, 1.f), pair = mat_lit(2, 1, 1.f, 3.f);
    OlsFit fit = ols(ones, pair);
    if (fit.status != 0 || MABS(AT(fit.coefficients, 0, 0) - 2.0f) > 1e-4f) problems++;
    ols_free(&fit);
    mat_free(ones); mat_free(pair);

    JsonValue *root = json_object();
    json_object_set(root, "n", json_number(1));
    json_free(root);

    Mat at_zero = mat_lit(1, 1, 0.f), zero_loc = mat_lit(1, 1, 0.f);
    Mat unit_scale = mat_lit(1, 1, 1.f), five = mat_lit(1, 1, 5.f);
    Mat gauss_density = gauss_logpdf(at_zero, zero_loc, unit_scale);
    Mat student_density = student_logpdf(at_zero, zero_loc, unit_scale, five);
    if (AT(gauss_density, 0, 0) > 0) problems++;
    if (AT(student_density, 0, 0) > 0) problems++;
    mat_free(student_density); mat_free(gauss_density);
    mat_free(five); mat_free(unit_scale); mat_free(zero_loc); mat_free(at_zero);

    Mat covariance = mat_eye(2);
    Mat observation = mat_new(1, 2); /* one observation of a two-vector, per dist/mv's row convention */
    AT(observation, 0, 0) = 0; AT(observation, 0, 1) = 0;
    Mat mean = mat_new(1, 2);
    AT(mean, 0, 0) = 0; AT(mean, 0, 1) = 0;
    Mat mv_density = mvgauss_logpdf(observation, mean, covariance);
    if (mv_density.r != 1) problems++;
    {
        Tape *tape = tape_new();
        Mat nu_value = mat_lit(1, 1, 5.f);
        Node *nu = ad_leaf(tape, nu_value);
        if (mvstudent_lognorm_traced(tape, nu, 2)->val.d[0] >= 0) problems++;
        mat_free(nu_value);
        tape_free(tape);
    }

    AdamHyperparams adam_hp = adam_hyperparams_default();
    Optimizer optimizer = adam_optimizer_init(&adam_hp, 2, 1);
    Vec gradient = mat_lit(2, 1, 0.1f, -0.1f);
    optimizer.step(optimizer.state, b, gradient);
    optimizer.free(optimizer.state);

    LbfgsOptions lbfgs_options = lbfgs_default_options();
    if (lbfgs_options.max_iterations <= 0) problems++;

    BrentOptions brent_options = brent_default_options();
    if (brent_options.max_evaluations <= 0) problems++;
    {
        Mat band = mat_lit(2, 2, 4.0f, 2.0f, 5.0f, 0.0f);
        Mat factor = mat_band_chol(band, NULL);
        if (mat_band_chol_logdet(factor) <= 0) problems++;
        mat_free(factor);
        mat_free(band);
    }

    DataFrame frame = df_new(2);
    df_add_numeric_col(&frame, "value", b);
    if (df_col_numeric(&frame, "value").r != 2) problems++;
    DataFrame queried = df_sql(&frame, "SELECT value FROM df");
    if (queried.r != 2) problems++;
    DataFrame joined = df_join(&frame, &frame, "value", JOIN_INNER);
    if (joined.r < 1) problems++;

    if (frame_npz_utf8_to_ucs4("ab", NULL) != 2) problems++;
    if (adf_max_lags(100) < 1) problems++;
    if (kpss_bandwidth(100) < 1) problems++;
    if (mcs_options_default().bootstrap < 1) problems++;
    {
        /* inference/fast_mcs.h has no call cheaper than a whole run, so
           the smallest one: two models, one draw. */
        DataFrame two = df_new(3);
        Vec column = vec_new(3);
        for (int i = 0; i < 3; i++) AT(column, i, 0) = (mreal)i;
        df_add_numeric_col(&two, "first", column);
        df_add_numeric_col(&two, "second", column);
        MCSOptions tr = mcs_options_default();
        tr.stat = MCS_TR;
        tr.bootstrap = 1;
        tr.block_length = 1;
        MCSResult fast = fast_mcs(&two, tr);
        if (fast.n_rounds != 1) problems++;
        mcs_free(&fast);
        mat_free(column);
        df_free(&two);
    }

    /* basis/: a design matrix from each of the two headers, both of which
       must agree with linalg/ about rows being observations. */
    Mat sample = mat_lit(1, 5, 1.f, 2.f, 3.f, 4.f, 5.f);
    PolyBasis polynomial = poly_basis(sample, 2);
    if (polynomial.basis.r != 5 || polynomial.basis.c != 2) problems++;
    poly_free(&polynomial);
    BsBasis bs_of_sample = bs_basis(sample, (BsOptions){ .degree = 1 });
    if (bs_of_sample.basis.c != 1) problems++;
    bs_free(&bs_of_sample);
    mat_free(sample);

    QlrCriticalValues qlr = qlr_critical_values_lookup(0, (mreal)0.99, 1);
    (void)qlr;

    Mat rotation_identity = mat_eye(2), no_signs = mat_new(2, 2);
    if (!sign_restrictions_hold(rotation_identity, rotation_identity, no_signs)) problems++;
    mat_free(rotation_identity); mat_free(no_signs);

    ClusterOptions cluster_options = cluster_options_default();
    if (cluster_options.port <= 0) problems++;

    int sizes[3] = { 1, 2, 1 };
    Rng mlp_rng = rng_new(2ull, 0);
    MLP net = mlp_init(&mlp_rng, 3, sizes, ad_tanh, ad_identity);
    mlp_free(&net);

    QvarmaParams qvarma_shape = qvarma_params_new(3, 1, 1, 1, 1, 1, 0, 0);
    if (qvarma_n_theta(&qvarma_shape) < 1) problems++;
    qvarma_params_free(&qvarma_shape);

    SdlocParams sdloc_shape = sdloc_params_new(sdloc_spec(2, 2, SDLOC_SCORE_FULL, SDLOC_INVERTIBILITY_IMPOSED, (mreal)0.05));
    if (sdloc_n_theta(sdloc_shape.spec) < 1) problems++;
    sdloc_params_free(&sdloc_shape);

    Mat hp_series = mat_lit(4, 1, 1.f, 2.f, 3.f, 4.f);
    Mat hp_line = mat_hp_trend(hp_series, 1600, 0);
    if (MABS(AT(hp_line, 3, 0) - 4.f) > 1e-2f) problems++;
    mat_free(hp_line); mat_free(hp_series);

    /* a random walk with unit variance: P_next = T P T' + Q = 2 */
    Mat kalman_unit = mat_eye(1), kalman_a = mat_new(1, 1), kalman_P = mat_eye(1);
    Mat kalman_a_next = mat_new(1, 1), kalman_P_next = mat_new(1, 1);
    KalmanSystem kalman_system;
    memset(&kalman_system, 0, sizeof kalman_system);
    kalman_system.T = kalman_unit;
    kalman_system.Q = kalman_unit;
    kalman_predict(&kalman_system, kalman_a, kalman_P, kalman_a_next, kalman_P_next);
    if (MABS(AT(kalman_P_next, 0, 0) - 2.f) > 1e-6f) problems++;
    mat_free(kalman_unit); mat_free(kalman_a); mat_free(kalman_P); mat_free(kalman_a_next); mat_free(kalman_P_next);

    DynamicFactorSpec dynamic_factor_spec = { 2, 3 };
    DynamicFactor dynamic_factor_shape = dynamic_factor_new(dynamic_factor_spec);
    if (dynamic_factor_n_theta(dynamic_factor_spec) != 7) problems++;
    dynamic_factor_free(&dynamic_factor_shape);

    VarSpec var_spec = { 2, 1, VAR_SIGMA_ML };
    Mat var_nu = mat_new(2, 1), var_A = mat_new(2, 2), var_Sigma = mat_eye(2);
    Var var_model = var_new(&var_spec, var_nu, var_A, var_Sigma);
    Mat shock = var_shock_matrix(&var_model);
    if (AT(shock, 1, 1) != 1) problems++;
    mat_free(shock); var_free(&var_model); mat_free(var_nu); mat_free(var_A); mat_free(var_Sigma);

    Mat lp_data = mat_new(2, 16);
    for (int t = 0; t < 16; t++) { AT(lp_data, 0, t) = (mreal)sin(0.7 * t); AT(lp_data, 1, t) = (mreal)cos(1.3 * t); }
    LpSpec lp_spec = { 2, 1, 3, LP_SHOCK_UNIT, VAR_SIGMA_ML, LP_ROWS_PER_HORIZON };
    LpLinFit lp_fit = lp_lin(lp_data, lp_spec);
    if (lp_fit.irf_lin_mean.shape[1] != 4) problems++;
    Mat lp_weight = mat_new(16, 1);
    for (int t = 0; t < 16; t++) lp_weight.d[t] = (mreal)(0.5 + 0.4 * sin(0.9 * t));
    LpNlSpec lp_nl_spec = { lp_spec, 1, 0, 0, 0, 1, 0 };
    LpNlFit lp_nl_fit = lp_nl(lp_data, lp_weight, lp_nl_spec);
    if (lp_nl_fit.irf_s1_mean.shape[1] != 4) problems++;
    LpNlFit lp_nl_causal_fit = lp_nl_causal(lp_data, lp_weight, lp_nl_spec);
    if (lp_nl_causal_fit.irf_s1_mean.shape[1] != 4 || lp_nl_causal_fit.causal_hp != 1) problems++;
    lp_nl_fit_free(&lp_nl_fit); lp_nl_fit_free(&lp_nl_causal_fit); mat_free(lp_weight);
    lp_lin_fit_free(&lp_fit); mat_free(lp_data);

    df_free(&joined); df_free(&queried); df_free(&frame);
    mat_free(mv_density); mat_free(mean); mat_free(observation); mat_free(covariance);
    mat_free(gradient); mat_free(x); mat_free(b); mat_free(chol);
    mat_free(product); mat_free(identity); mat_free(a);
    return problems;
}

int main(void) {
    printf("header composition: every header in one translation unit, %s build\n\n",
           sizeof(mreal) == sizeof(double) ? "float64" : "float32");

    int problems = touch_every_module();
    problems += reverse_order_unit_compiles();

    if (problems) {
        printf("\nFAILED, %d problems\n", problems);
        return 1;
    }
    puts("every header included together, in both orders, and every module reachable from one binary");
    puts("\nPASSED, 0 failures");
    return 0;
}

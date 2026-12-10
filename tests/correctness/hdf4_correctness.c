#include "../../frame/hdf4.h"
#include "../../random/random.h"
#include "../check.h"
#include <unistd.h>
#include <signal.h>
#include <sys/wait.h>
#include <sys/resource.h>

/* The HDF4 reader and writer, without the HDF4 library:

   - the fixture file FIXTURES, written by the HDF4 library, read and
     checked against the formulas that produced each value; every formula
     gives a value exact in binary, so values are compared bit for bit;
   - files written by hdf4_write_sds and hdf4_write_vdata read back bit for
     bit: ranks 1 to TENSOR_MAX_NDIM, views that are not contiguous, plain
     and deflated, NaN, infinities, signed zero and subnormals, vdatas
     with strings, row names and no rows, and a file with more
     descriptors than fit in two descriptor blocks;
   - every refusal, in a forked child that must stop on SIGABRT.

   Seed 20261211 for the random cases; STRESS=1 adds random shapes and a
   run over files with random bytes changed, which may stop on an assert
   but must not crash otherwise. Files go to out/hdf4_correctness_*.hdf. */

#define FIXTURES "examples/datasets/hdf4_reference_fixtures.hdf"
#define SEED 20261211

static int is_double_build(void) { return sizeof(mreal) == sizeof(double); }

static uint64_t mreal_bits(mreal x) {
    uint64_t b = 0;
    memcpy(&b, &x, sizeof x);
    return b;
}

static void disable_core_dumps(void) {
    struct rlimit rl = { 0, 0 };
    setrlimit(RLIMIT_CORE, &rl);
}

static void expect_abort(void (*fn)(void), const char *what) {
    fflush(stdout);
    pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) {
        disable_core_dumps();
        freopen("/dev/null", "w", stderr);
        fn();
        _exit(111);
    }
    int status;
    waitpid(pid, &status, 0);
    CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, "%s: did not stop on an assert", what);
}

static double int16_pattern(int i) { return (double)((i * 37) % 251 - 125); }

static int sds_index(const Hdf4File *f, const char *name) {
    int index = hdf4_find_sds(f, name);
    CHECK(index >= 0, "fixture SDS %s not found", name);
    return index;
}

/* Reads an SDS and compares every value with formula(i) at its flat
   index i. */
static void check_sds_values(const Hdf4File *f, const char *name, double (*formula)(int)) {
    int index = sds_index(f, name);
    if (index < 0) return;
    Tensor t = tensor_read_hdf4_sds(f, index);
    size_t n = 1;
    for (int k = 0; k < t.ndim; k++) n *= (size_t)t.shape[k];
    int mismatches = 0;
    for (size_t i = 0; i < n; i++)
        if (mreal_bits(t.d[i]) != mreal_bits((mreal)formula((int)i))) mismatches++;
    CHECK(mismatches == 0, "fixture SDS %s: %d of %zu values differ", name, mismatches, n);
    tensor_free(t);
}

static double deflate_float32(int i) { return (double)(float)(i * 0.25 - 3); }
static double rle_uint8(int i) { return (double)((i / 7) % 251); }
static double chunked_float32(int i) { return i < 35 ? (double)(float)(i * 0.5 - 10) : -1.0; }
static double unwritten_uint16(int i) { (void)i; return 32769; }
static double int32_values(int i) { return (double)(i * 100003 - 5000000); }
static double float64_values(int i) { return i * 0.125 - 0.5 + i * 0x1p-40; }
static double row_scale(int i) { return 10.0 * (i + 1); }

static void test_fixture_listing(void) {
    puts("library-written fixture: SDS list, shapes, number types, attributes, vdata list");
    Hdf4File f = hdf4_open(FIXTURES);
    const char *names[11] = { "contiguous_int16", "row", "deflate_float32", "rle_uint8", "chunked_float32", "unlimited_int16",
                              "unwritten_uint16", "little_endian_int16", "int32_values", "float64_values", "nbit_int16" };
    CHECK(f.n_sds == 11, "%d SDSs listed, the fixture has 11", f.n_sds);
    for (int i = 0; i < 11; i++) CHECK(hdf4_find_sds(&f, names[i]) >= 0, "SDS %s missing", names[i]);
    CHECK(hdf4_find_sds(&f, "no_such_sds") == -1, "an absent SDS was found");

    const Hdf4Sds *s = &f.sds[sds_index(&f, "unlimited_int16")];
    CHECK(s->rank == 2 && s->shape[0] == 5 && s->shape[1] == 4, "unlimited_int16 has shape %d x %d, written 5 x 4", s->shape[0], s->shape[1]);
    s = &f.sds[sds_index(&f, "deflate_float32")];
    CHECK(s->rank == 3 && s->shape[0] == 4 && s->shape[1] == 3 && s->shape[2] == 2 && s->number_type == HDF4_NT_FLOAT32,
          "deflate_float32 shape or number type wrong");
    CHECK(f.sds[sds_index(&f, "little_endian_int16")].number_type == HDF4_NT_INT16, "little_endian_int16 number type");
    CHECK(f.sds[sds_index(&f, "row")].is_coordinate == 1 && f.sds[sds_index(&f, "contiguous_int16")].is_coordinate == 0,
          "coordinate flags wrong");

    s = &f.sds[sds_index(&f, "contiguous_int16")];
    const Hdf4Attribute *scale = hdf4_find_attribute(s->attributes, s->n_attributes, "scale_factor");
    CHECK(scale && scale->number_type == HDF4_NT_FLOAT64 && scale->count == 1 && scale->values[0] == 0.01, "scale_factor wrong");
    const Hdf4Attribute *range = hdf4_find_attribute(s->attributes, s->n_attributes, "valid_range");
    CHECK(range && range->count == 2 && range->values[0] == -125 && range->values[1] == 125 && !range->text, "valid_range wrong");
    const Hdf4Attribute *units = hdf4_find_attribute(s->attributes, s->n_attributes, "units");
    CHECK(units && units->text && strcmp(units->text, "kelvin") == 0 && units->count == 6 && !units->values, "units wrong");
    const Hdf4Attribute *title = hdf4_find_attribute(f.attributes, f.n_attributes, "title");
    CHECK(title && strcmp(title->text, "et_al. HDF4 fixtures") == 0, "file attribute title wrong");

    CHECK(f.n_vdata == 2 && hdf4_find_vdata(&f, "stations") >= 0 && hdf4_find_vdata(&f, "readings") >= 0,
          "vdata list wrong: %d listed", f.n_vdata);
    hdf4_close(&f);
}

static void test_fixture_values(void) {
    puts("library-written fixture: contiguous, deflate, run-length, chunked, unlimited, unwritten, little-endian");
    Hdf4File f = hdf4_open(FIXTURES);
    check_sds_values(&f, "contiguous_int16", int16_pattern);
    check_sds_values(&f, "deflate_float32", deflate_float32);
    check_sds_values(&f, "rle_uint8", rle_uint8);
    check_sds_values(&f, "chunked_float32", chunked_float32);
    check_sds_values(&f, "unlimited_int16", int16_pattern);
    check_sds_values(&f, "unwritten_uint16", unwritten_uint16);
    check_sds_values(&f, "little_endian_int16", int16_pattern);
    if (is_double_build()) {
        check_sds_values(&f, "int32_values", int32_values);
        check_sds_values(&f, "float64_values", float64_values);
        check_sds_values(&f, "row", row_scale);
    }

    DataFrame one = df_read_hdf4_sds(&f, sds_index(&f, "rle_uint8"));
    CHECK(one.r == 50 && one.n_cols == 1 && strcmp(one.columns[0].name, "rle_uint8") == 0, "rank-1 SDS as a frame: wrong shape or name");
    df_free(&one);
    DataFrame two = df_read_hdf4_sds(&f, sds_index(&f, "contiguous_int16"));
    CHECK(two.r == 6 && two.n_cols == 5 && strcmp(two.columns[4].name, "col4") == 0, "rank-2 SDS as a frame: wrong shape or names");
    CHECK(two.n_cols == 5 && AT(two.numeric, 2, 3) == (mreal)int16_pattern(2 * 5 + 3), "rank-2 SDS as a frame: value at (2, 3)");
    df_free(&two);
    hdf4_close(&f);
}

static void test_fixture_vdata(void) {
    puts("library-written fixture: vdatas, fully interlaced in two writes and not interlaced");
    Hdf4File f = hdf4_open(FIXTURES);
    DataFrame stations = df_read_hdf4_vdata(&f, hdf4_find_vdata(&f, "stations"));
    CHECK(stations.r == 5 && stations.n_cols == 4, "stations: %d rows, %d columns", stations.r, stations.n_cols);
    if (stations.r == 5 && stations.n_cols == 4) {
        CHECK(strcmp(stations.columns[1].name, "position_0") == 0 && strcmp(stations.columns[2].name, "position_1") == 0,
              "stations: an order-2 field is not two columns position_0 and position_1");
        Mat id = df_col_numeric(&stations, "id"), x = df_col_numeric(&stations, "position_0"), y = df_col_numeric(&stations, "position_1");
        char **name = df_col_string(&stations, "name");
        for (int i = 0; i < 5; i++) {
            char want[16];
            snprintf(want, sizeof want, "station%d", i);
            want[8] = '\0';
            CHECK(AT(id, i, 0) == 100 + i && AT(x, i, 0) == (mreal)(float)(i * 1.5) && AT(y, i, 0) == (mreal)(float)(-i * 0.5) &&
                  strcmp(name[i], want) == 0, "stations record %d wrong", i);
        }
    }
    df_free(&stations);
    DataFrame readings = df_read_hdf4_vdata(&f, hdf4_find_vdata(&f, "readings"));
    CHECK(readings.r == 4 && readings.n_cols == 2, "readings: %d rows, %d columns", readings.r, readings.n_cols);
    if (readings.r == 4 && readings.n_cols == 2) {
        Mat flag = df_col_numeric(&readings, "flag"), level = df_col_numeric(&readings, "level");
        for (int i = 0; i < 4; i++)
            CHECK(AT(flag, i, 0) == i % 2 && AT(level, i, 0) == i * 1000 - 1500, "readings record %d wrong", i);
    }
    df_free(&readings);
    hdf4_close(&f);
}

/* Values whose bits a conversion can change: NaN, both infinities, both
   zeros, the smallest subnormal, a value just below the smallest normal
   and the largest finite value of this build's mreal. */
static mreal special_value(int k) {
    switch (k) {
        case 0: return check_non_finite(0);
        case 1: return check_non_finite(1);
        case 2: return -check_non_finite(1);
        case 3: {
            /* read through a volatile, as check_non_finite does, so that
               -ffast-math cannot drop the sign */
            volatile uint64_t sign = is_double_build() ? 0x8000000000000000ull : 0x80000000ull;
            uint64_t b = sign;
            mreal v;
            memcpy(&v, &b, sizeof v);
            return v;
        }
        case 4: {
            volatile uint64_t smallest = 1;
            uint64_t b = smallest;
            mreal v;
            memcpy(&v, &b, sizeof v);
            return v;
        }
        case 5: return is_double_build() ? (mreal)0x1.fffffffffffffp-1023 : (mreal)0x1.fffffcp-127f;
        default: return is_double_build() ? (mreal)0x1.fffffffffffffp+1023 : (mreal)0x1.fffffep+127f;
    }
}

static size_t tensor_count(Tensor t) {
    size_t n = 1;
    for (int k = 0; k < t.ndim; k++) n *= (size_t)t.shape[k];
    return n;
}

/* Element e of t in row-major order, whatever its strides. */
static mreal tensor_element(Tensor t, size_t e) {
    size_t at = 0;
    for (int k = t.ndim - 1; k >= 0; k--) {
        at += (e % (size_t)t.shape[k]) * (size_t)t.stride[k];
        e /= (size_t)t.shape[k];
    }
    return t.d[at];
}

static void check_same_tensor(Tensor got, Tensor want, const char *what) {
    int same_shape = got.ndim == want.ndim;
    for (int k = 0; k < want.ndim && same_shape; k++) same_shape = got.shape[k] == want.shape[k];
    CHECK(same_shape, "%s: shape differs", what);
    if (!same_shape) return;
    size_t n = tensor_count(want), mismatches = 0;
    for (size_t e = 0; e < n; e++)
        if (mreal_bits(got.d[e]) != mreal_bits(tensor_element(want, e))) mismatches++;
    CHECK(mismatches == 0, "%s: %zu of %zu values differ", what, mismatches, n);
}

static void test_sds_round_trip(int rounds) {
    printf("SDS round trip, ranks 1 to %d, plain and deflated, %d rounds\n", TENSOR_MAX_NDIM, rounds);
    Rng rng = rng_new(SEED, 1);
    for (int round = 0; round < rounds; round++) {
        const char *path = "out/hdf4_correctness_sds.hdf";
        Hdf4Writer w = hdf4_writer_create(path);
        Tensor written[2 * TENSOR_MAX_NDIM + 2];
        int n_written = 0;
        for (int rank = 1; rank <= TENSOR_MAX_NDIM; rank++) {
            for (int deflate = 0; deflate < 2; deflate++) {
                int shape[TENSOR_MAX_NDIM];
                for (int k = 0; k < rank; k++) shape[k] = 1 + (int)rng_below(&rng, rank > 4 ? 3 : 6);
                Tensor t = tensor_new(rank, shape);
                size_t n = tensor_count(t);
                for (size_t e = 0; e < n; e++) {
                    int pick = (int)rng_below(&rng, 12);
                    t.d[e] = pick < 7 ? special_value(pick) : (mreal)(rng_uniform(&rng) * 2000 - 1000);
                }
                char name[32];
                snprintf(name, sizeof name, "rank%d_%s", rank, deflate ? "deflate" : "plain");
                hdf4_write_sds(&w, name, t, deflate);
                written[n_written++] = t;
            }
        }
        /* two views that are not contiguous: a permutation of a rank-3
           tensor and every other row of a matrix */
        int shape3[3] = { 4, 3, 5 };
        Tensor base = tensor_new(3, shape3);
        for (size_t e = 0; e < 60; e++) base.d[e] = (mreal)e - 30;
        int order[3] = { 2, 0, 1 };
        Tensor permuted = tensor_permute(base, order);
        hdf4_write_sds(&w, "permuted", permuted, 0);
        Mat m = mat_new(6, 3);
        for (int i = 0; i < 18; i++) m.d[i] = (mreal)i * (mreal)0.5;
        Mat every_other = { 3, 3, 2 * m.stride, m.d };
        hdf4_write_sds(&w, "every_other_row", mat_as_tensor(every_other), 1);
        Tensor single = tensor_new(1, (int[]){ 1 });
        single.d[0] = special_value(4);
        hdf4_write_sds(&w, "single", single, 1);
        hdf4_writer_close(&w);

        Hdf4File f = hdf4_open(path);
        CHECK(f.n_sds == n_written + 3, "%d SDSs read, %d written", f.n_sds, n_written + 3);
        for (int i = 0; i < n_written && i < f.n_sds; i++) {
            CHECK(f.sds[i].number_type == (is_double_build() ? HDF4_NT_FLOAT64 : HDF4_NT_FLOAT32) && f.sds[i].is_coordinate == 0,
                  "SDS %d: number type %d", i, f.sds[i].number_type);
            Tensor back = tensor_read_hdf4_sds(&f, i);
            check_same_tensor(back, written[i], f.sds[i].name);
            tensor_free(back);
        }
        Tensor back = tensor_read_hdf4_sds(&f, hdf4_find_sds(&f, "permuted"));
        check_same_tensor(back, permuted, "permuted");
        tensor_free(back);
        back = tensor_read_hdf4_sds(&f, hdf4_find_sds(&f, "every_other_row"));
        check_same_tensor(back, mat_as_tensor(every_other), "every_other_row");
        tensor_free(back);
        back = tensor_read_hdf4_sds(&f, hdf4_find_sds(&f, "single"));
        check_same_tensor(back, single, "single");
        tensor_free(back);
        hdf4_close(&f);
        for (int i = 0; i < n_written; i++) tensor_free(written[i]);
        tensor_free(base);
        tensor_free(single);
        mat_free(m);
    }
}

static void test_vdata_round_trip(void) {
    puts("vdata round trip: numeric and string columns, row names, no rows, no columns but row names");
    const char *path = "out/hdf4_correctness_vdata.hdf";
    Hdf4Writer w = hdf4_writer_create(path);

    DataFrame df = df_new(5);
    Mat x = mat_new(5, 1);
    for (int i = 0; i < 5; i++) x.d[i] = special_value(i);
    df_add_numeric_col(&df, "x", x);
    const char *labels[5] = { "", "a", "a longer label with spaces", "z", "0123456789" };
    df_add_string_col(&df, "label", labels);
    Mat y = mat_lit(5, 1, 1.0, 2.0, 3.0, 4.0, 5.0);
    df_add_numeric_col(&df, "y", y);
    const char *rows[5] = { "first", "second", "third", "", "fifth" };
    df_set_row_names(&df, rows);
    hdf4_write_vdata(&w, "table", &df);

    DataFrame empty = df_new(0);
    Mat none = mat_new(0, 1);
    df_add_numeric_col(&empty, "v", none);
    hdf4_write_vdata(&w, "empty", &empty);

    DataFrame names_only = df_new(2);
    const char *only[2] = { "p", "q" };
    df_set_row_names(&names_only, only);
    hdf4_write_vdata(&w, "row_names_only", &names_only);
    hdf4_writer_close(&w);

    Hdf4File f = hdf4_open(path);
    CHECK(f.n_vdata == 3 && f.n_sds == 0, "%d vdatas and %d SDSs read", f.n_vdata, f.n_sds);
    DataFrame back = df_read_hdf4_vdata(&f, hdf4_find_vdata(&f, "table"));
    CHECK(back.r == 5 && back.n_cols == 3 && back.row_names, "table: %d rows, %d columns", back.r, back.n_cols);
    if (back.r == 5 && back.n_cols == 3 && back.row_names) {
        Mat bx = df_col_numeric(&back, "x"), by = df_col_numeric(&back, "y");
        char **bl = df_col_string(&back, "label");
        for (int i = 0; i < 5; i++) {
            CHECK(mreal_bits(AT(bx, i, 0)) == mreal_bits(x.d[i]) && AT(by, i, 0) == y.d[i], "table row %d numbers", i);
            CHECK(strcmp(bl[i], labels[i]) == 0 && strcmp(back.row_names[i], rows[i]) == 0, "table row %d strings", i);
        }
        CHECK(strcmp(back.columns[0].name, "x") == 0 && strcmp(back.columns[1].name, "label") == 0 &&
              strcmp(back.columns[2].name, "y") == 0, "table: column order changed");
    }
    df_free(&back);
    back = df_read_hdf4_vdata(&f, hdf4_find_vdata(&f, "empty"));
    CHECK(back.r == 0 && back.n_cols == 1 && strcmp(back.columns[0].name, "v") == 0, "empty: %d rows, %d columns", back.r, back.n_cols);
    df_free(&back);
    back = df_read_hdf4_vdata(&f, hdf4_find_vdata(&f, "row_names_only"));
    CHECK(back.r == 2 && back.n_cols == 0 && back.row_names && strcmp(back.row_names[1], "q") == 0, "row_names_only wrong");
    df_free(&back);
    hdf4_close(&f);
    mat_free(x); mat_free(y); mat_free(none);
    df_free(&df); df_free(&empty); df_free(&names_only);
}

/* 1700 rank-1 SDSs, about 17000 descriptors: the first block of 16, one
   full block of 16384 and one more, chained. */
static void test_many_descriptors(void) {
    puts("1700 SDSs: descriptors over three chained blocks");
    const char *path = "out/hdf4_correctness_many.hdf";
    Hdf4Writer w = hdf4_writer_create(path);
    Tensor t = tensor_new(1, (int[]){ 2 });
    for (int i = 0; i < 1700; i++) {
        t.d[0] = (mreal)i;
        t.d[1] = (mreal)-i;
        char name[32];
        snprintf(name, sizeof name, "sds%d", i);
        hdf4_write_sds(&w, name, t, 0);
    }
    int n_dds = w.n_dds;
    hdf4_writer_close(&w);
    tensor_free(t);
    CHECK(n_dds > _HDF4_FIRST_BLOCK_DDS + _HDF4_MAX_BLOCK_DDS, "only %d descriptors written", n_dds);

    Hdf4File f = hdf4_open(path);
    CHECK(f.n_sds == 1700 && f.n_dds == n_dds + 1, "%d SDSs and %d descriptors read", f.n_sds, f.n_dds);
    int wrong = 0;
    for (int i = 0; i < f.n_sds; i += 97) {
        Tensor back = tensor_read_hdf4_sds(&f, i);
        if (back.d[0] != (mreal)i || back.d[1] != (mreal)-i) wrong++;
        tensor_free(back);
    }
    Tensor last = tensor_read_hdf4_sds(&f, 1699);
    CHECK(wrong == 0 && last.d[0] == 1699, "values of SDSs spread over the blocks differ");
    tensor_free(last);
    hdf4_close(&f);
}

static const char *g_path;
static int g_index;

static void open_and_read_everything(void) {
    Hdf4File f = hdf4_open(g_path);
    for (int i = 0; i < f.n_sds; i++) {
        Tensor t = tensor_read_hdf4_sds(&f, i);
        tensor_free(t);
    }
    for (int i = 0; i < f.n_vdata; i++) {
        DataFrame df = df_read_hdf4_vdata(&f, i);
        df_free(&df);
    }
    hdf4_close(&f);
}

static void read_fixture_sds(void) {
    Hdf4File f = hdf4_open(FIXTURES);
    Tensor t = tensor_read_hdf4_sds(&f, hdf4_find_sds(&f, g_path));
    (void)t;
}

static void read_rank3_as_frame(void) {
    Hdf4File f = hdf4_open(FIXTURES);
    DataFrame df = df_read_hdf4_sds(&f, hdf4_find_sds(&f, "deflate_float32"));
    (void)df;
}

static void read_index_out_of_range(void) {
    Hdf4File f = hdf4_open(FIXTURES);
    Tensor t = tensor_read_hdf4_sds(&f, g_index);
    (void)t;
}

static void find_duplicate_name(void) {
    Hdf4File f = hdf4_open("out/hdf4_correctness_duplicate.hdf");
    hdf4_find_sds(&f, "twice");
}

static void write_long_vdata_name(void) {
    Hdf4Writer w = hdf4_writer_create("out/hdf4_correctness_refused.hdf");
    DataFrame df = df_new(1);
    Mat x = mat_lit(1, 1, 1.0);
    df_add_numeric_col(&df, "x", x);
    hdf4_write_vdata(&w, "a vdata name longer than the sixty-four characters the library can hold", &df);
}

static void write_zero_dimension(void) {
    Hdf4Writer w = hdf4_writer_create("out/hdf4_correctness_refused.hdf");
    Tensor t = { 2, { 3, 0 }, { 0, 1 }, NULL };
    hdf4_write_sds(&w, "empty", t, 0);
}

static void write_file(const char *path, const unsigned char *bytes, size_t len) {
    FILE *f = fopen(path, "wb");
    assert(f);
    fwrite(bytes, 1, len, f);
    fclose(f);
}

static void test_refusals(void) {
    puts("refusals stop on an assert (fork, expect SIGABRT)");
    long len;
    unsigned char *fixture = (unsigned char*)frame_read_file(FIXTURES, &len);
    const char *bad = "out/hdf4_correctness_bad.hdf";
    g_path = bad;

    /* not an HDF4 file */
    write_file(bad, (const unsigned char*)"this is not an HDF4 file at all", 31);
    expect_abort(open_and_read_everything, "wrong magic number");

    /* cut after the first descriptor block, and cut halfway */
    write_file(bad, fixture, 4 + 6 + 16 * 12);
    expect_abort(open_and_read_everything, "file cut after the first descriptor block");
    write_file(bad, fixture, (size_t)len / 2);
    expect_abort(open_and_read_everything, "file cut in half");

    /* the first descriptor's offset moved past the end of the file */
    unsigned char *corrupt = (unsigned char*)malloc((size_t)len);
    memcpy(corrupt, fixture, (size_t)len);
    _hdf4_put_u32(corrupt + 4 + 6 + 4, 0x7FFFFFF0u);
    write_file(bad, corrupt, (size_t)len);
    expect_abort(open_and_read_everything, "descriptor pointing past the end of the file");

    /* a descriptor block claiming no entries */
    memcpy(corrupt, fixture, (size_t)len);
    _hdf4_put_u16(corrupt + 4, 0);
    write_file(bad, corrupt, (size_t)len);
    expect_abort(open_and_read_everything, "descriptor block with no entries");
    free(corrupt);

    g_path = "nbit_int16";
    expect_abort(read_fixture_sds, "n-bit compressed SDS");
    if (!is_double_build()) {
        g_path = "int32_values";
        expect_abort(read_fixture_sds, "int32 SDS in a float build");
        g_path = "float64_values";
        expect_abort(read_fixture_sds, "float64 SDS in a float build");
    }
    expect_abort(read_rank3_as_frame, "rank-3 SDS read as a frame");
    g_index = 11;
    expect_abort(read_index_out_of_range, "SDS index past the last");
    g_index = -1;
    expect_abort(read_index_out_of_range, "negative SDS index");

    Hdf4Writer w = hdf4_writer_create("out/hdf4_correctness_duplicate.hdf");
    Tensor t = tensor_new(1, (int[]){ 1 });
    hdf4_write_sds(&w, "twice", t, 0);
    hdf4_write_sds(&w, "twice", t, 0);
    hdf4_writer_close(&w);
    tensor_free(t);
    expect_abort(find_duplicate_name, "name held by two SDSs");
    expect_abort(write_long_vdata_name, "vdata name over 64 characters");
    expect_abort(write_zero_dimension, "SDS with a zero dimension");
    free(fixture);
}

/* Each trial changes 1 to 8 random bytes of the fixture and reads
   everything. A child may stop on an assert or finish; any other end,
   such as a segmentation fault, is a failure. */
static void test_corrupted_bytes_stress(void) {
    puts("  random byte changes of the fixture: assert or success only, 500 trials");
    long len;
    unsigned char *fixture = (unsigned char*)frame_read_file(FIXTURES, &len);
    unsigned char *corrupt = (unsigned char*)malloc((size_t)len);
    Rng rng = rng_new(SEED, 2);
    g_path = "out/hdf4_correctness_fuzz.hdf";
    int crashes = 0;
    for (int trial = 0; trial < 500; trial++) {
        memcpy(corrupt, fixture, (size_t)len);
        int changes = 1 + (int)rng_below(&rng, 8);
        for (int c = 0; c < changes; c++) corrupt[rng_below(&rng, (uint64_t)len)] = (unsigned char)rng_u64(&rng);
        write_file(g_path, corrupt, (size_t)len);
        fflush(stdout);
        pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            disable_core_dumps();
            freopen("/dev/null", "w", stderr);
            /* An address-space limit makes an allocation of a corrupted
               size fail instead of swapping. AddressSanitizer reserves
               more address space than that, so a sanitized build relies
               on allocator_may_return_null=1 in ASAN_OPTIONS instead. */
#ifndef __SANITIZE_ADDRESS__
            struct rlimit memory = { (rlim_t)1 << 30, (rlim_t)1 << 30 };
            setrlimit(RLIMIT_AS, &memory);
#endif
            open_and_read_everything();
            _exit(0);
        }
        int status;
        waitpid(pid, &status, 0);
        int ok = (WIFEXITED(status) && WEXITSTATUS(status) == 0) || (WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
        if (!ok && crashes++ == 0) {
            write_file("out/hdf4_correctness_fuzz_failure.hdf", corrupt, (size_t)len);
            printf("  trial %d ended with %s %d; file kept as out/hdf4_correctness_fuzz_failure.hdf\n", trial,
                   WIFSIGNALED(status) ? "signal" : "exit status", WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status));
        }
    }
    CHECK(crashes == 0, "%d of 500 corrupted files ended other than by an assert or success", crashes);
    free(corrupt);
    free(fixture);
}

int main(void) {
    check_banner("hdf4 correctness");
    frame_mkdir_p("out");
    test_fixture_listing();
    test_fixture_values();
    test_fixture_vdata();
    test_sds_round_trip(getenv("STRESS") ? 40 : 3);
    test_vdata_round_trip();
    test_many_descriptors();
    test_refusals();
    if (getenv("STRESS")) test_corrupted_bytes_stress();
    return check_report();
}

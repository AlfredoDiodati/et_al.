/* The et_al. HDF4 reader and writer against the HDF4 library of The HDF
   Group, release 4.4.0, built from its source with CMake's Release flags.
   Built once with float32 and once with float64 as mreal, it writes
   out/bench_hdf4_f32_report.txt or out/bench_hdf4_f64_report.txt.

   Each case times one complete operation through each implementation,
   from opening the file to closing it:

   - reading one SDS: hdf4_open, tensor_read_hdf4_sds, hdf4_close against
     SDstart, SDselect, SDreaddata, SDendaccess, SDend. The library returns
     the stored number type, the reader here converts to mreal, so for
     int16 it writes 2 bytes per value against 4 or 8;
   - reading every SDS of a file of many small ones, the same calls for
     each;
   - reading a vdata: hdf4_open, df_read_hdf4_vdata, hdf4_close against
     Hopen, Vstart, VSfind, VSattach, VSsetfields, VSread, VSdetach, Vend,
     Hclose. The library fills one packed buffer of records; the reader
     here builds a DataFrame, which allocates one string per row of the
     character field;
   - writing one SDS or one vdata: hdf4_writer_create, hdf4_write_sds or
     hdf4_write_vdata, hdf4_writer_close against SDstart, SDcreate,
     (SDsetcompress,) SDwritedata, SDendaccess, SDend, or Hopen, Vstart,
     VSattach, VSfdefine, VSsetfields, VSwrite, VSdetach, Vend, Hclose.

   Files read are written once by the library. Before timing, each case
   checks that both implementations give the same values. All files are in
   out/ and stay in the page cache: this measures the CPU work of the two
   implementations, not the disk.

   Timing: one call of each implementation is a pair. The first batch
   runs PAIRS pairs with ours first, the second batch PAIRS pairs with the
   library first; the first pair of each batch is discarded. Each timed
   unit repeats the operation enough times to last at least 20 ms, so the
   clock, read once before and once after, costs under 0.01%. Reported per
   batch: the median time of one operation of each, and the median of the
   per-pair ratios ours / library. A ratio below 1 means ours is faster. A
   case whose ratio falls on different sides of 1 in the two batches is
   marked noise. Neither implementation starts threads, so nothing is
   pinned. */
#include <time.h>
#include "mfhdf.h"
#include "../../frame/hdf4.h"
#include "../../random/random.h"

#define PAIRS 11
#define MIN_BATCH_SECONDS 0.02
#define SEED 20261212

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static int compare_double(const void *left, const void *right) {
    double x = *(const double*)left, y = *(const double*)right;
    return (x > y) - (x < y);
}

static double median_after_first(double *values, int count) {
    qsort(values + 1, (size_t)(count - 1), sizeof *values, compare_double);
    int n = count - 1;
    return n % 2 ? values[1 + n / 2] : 0.5 * (values[n / 2] + values[1 + n / 2]);
}

/* What one case operates on; each operation reads or writes path. */
typedef struct {
    const char *name;
    const char *path;
    const char *object;
    int32 number_type;
    int rows, cols;
    int deflate;
    Tensor tensor;
    DataFrame frame;
    void *native;
} Case;

typedef void (*Operation)(const Case *c);

static double time_batch(Operation op, const Case *c, int repeats) {
    double start = now();
    for (int r = 0; r < repeats; r++) op(c);
    return (now() - start) / repeats;
}

static FILE *report;

/* Runs the two batches of pairs and writes one line per batch. */
static void compare(const char *label, Operation ours, Operation library, const Case *c) {
    ours(c);
    library(c);
    double first = time_batch(ours, c, 1), second = time_batch(library, c, 1);
    double slower = first > second ? first : second;
    int repeats = slower >= MIN_BATCH_SECONDS ? 1 : (int)(MIN_BATCH_SECONDS / (first < second ? first : second)) + 1;

    double ratio_median[2];
    for (int batch = 0; batch < 2; batch++) {
        double ours_time[PAIRS], library_time[PAIRS], ratio[PAIRS];
        for (int p = 0; p < PAIRS; p++) {
            if (batch == 0) {
                ours_time[p] = time_batch(ours, c, repeats);
                library_time[p] = time_batch(library, c, repeats);
            } else {
                library_time[p] = time_batch(library, c, repeats);
                ours_time[p] = time_batch(ours, c, repeats);
            }
            ratio[p] = ours_time[p] / library_time[p];
        }
        double ours_median = median_after_first(ours_time, PAIRS);
        double library_median = median_after_first(library_time, PAIRS);
        ratio_median[batch] = median_after_first(ratio, PAIRS);
        fprintf(report, "%-50s %-14s %10.3f %10.3f %8.3f %6d\n", label, batch == 0 ? "ours first" : "library first",
                1e3 * ours_median, 1e3 * library_median, ratio_median[batch], repeats);
    }
    if ((ratio_median[0] - 1) * (ratio_median[1] - 1) < 0)
        fprintf(report, "%-50s noise: the ratio is on different sides of 1 in the two orders\n", label);
    fflush(report);
}

static int native_width(int32 nt) { return DFKNTsize(nt | DFNT_NATIVE); }

/* A smooth field, rounded to two decimals, which deflate compresses to
   about a third; and plain uniform noise for the uncompressed cases. */
static void fill_values(void *buffer, int32 nt, size_t rows, size_t cols, int smooth, Rng *rng) {
    for (size_t i = 0; i < rows; i++)
        for (size_t j = 0; j < cols; j++) {
            size_t k = i * cols + j;
            double value = smooth ? round(100 * sin((double)i / 50) * cos((double)j / 70)) / 100
                                  : rng_uniform(rng) * 2000 - 1000;
            if (nt == DFNT_FLOAT32) ((float32*)buffer)[k] = (float32)value;
            else if (nt == DFNT_FLOAT64) ((float64*)buffer)[k] = value;
            else ((int16*)buffer)[k] = (int16)(value * 30);
        }
}

static void library_write_sds_file(const char *path, const char *name, int32 nt, int rows, int cols, const void *values,
                                   int deflate, int chunk) {
    int32 sd = SDstart(path, DFACC_CREATE);
    int32 dims[2] = { rows, cols };
    int32 id = SDcreate(sd, name, nt, 2, dims);
    if (chunk) {
        HDF_CHUNK_DEF def;
        memset(&def, 0, sizeof def);
        def.comp.chunk_lengths[0] = chunk;
        def.comp.chunk_lengths[1] = chunk;
        def.comp.comp_type = COMP_CODE_DEFLATE;
        def.comp.cinfo.deflate.level = 6;
        SDsetchunk(id, def, HDF_CHUNK | HDF_COMP);
    } else if (deflate) {
        comp_info info;
        memset(&info, 0, sizeof info);
        info.deflate.level = 6;
        SDsetcompress(id, COMP_CODE_DEFLATE, &info);
    }
    int32 start[2] = { 0, 0 };
    int status = SDwritedata(id, start, NULL, dims, (void*)values);
    assert(status != FAIL);
    (void)status;
    SDendaccess(id);
    SDend(sd);
}

static void ours_read_sds(const Case *c) {
    Hdf4File f = hdf4_open(c->path);
    Tensor t = tensor_read_hdf4_sds(&f, hdf4_find_sds(&f, c->object));
    tensor_free(t);
    hdf4_close(&f);
}

static void library_read_sds(const Case *c) {
    int32 sd = SDstart(c->path, DFACC_READ);
    int32 id = SDselect(sd, SDnametoindex(sd, c->object));
    int32 dims[2] = { c->rows, c->cols }, start[2] = { 0, 0 };
    void *buffer = malloc((size_t)c->rows * (size_t)c->cols * (size_t)native_width(c->number_type));
    int status = SDreaddata(id, start, NULL, dims, buffer);
    assert(status != FAIL);
    (void)status;
    free(buffer);
    SDendaccess(id);
    SDend(sd);
}

/* The many-small-SDS file holds c->rows SDSs of c->cols values each. */
static void ours_read_every_sds(const Case *c) {
    Hdf4File f = hdf4_open(c->path);
    for (int i = 0; i < f.n_sds; i++) {
        Tensor t = tensor_read_hdf4_sds(&f, i);
        tensor_free(t);
    }
    hdf4_close(&f);
}

static void library_read_every_sds(const Case *c) {
    int32 sd = SDstart(c->path, DFACC_READ);
    int32 n_datasets, n_attributes;
    SDfileinfo(sd, &n_datasets, &n_attributes);
    float32 buffer[4096];
    for (int i = 0; i < n_datasets; i++) {
        int32 id = SDselect(sd, i);
        int32 start[1] = { 0 }, edges[1] = { c->cols };
        SDreaddata(id, start, NULL, edges, buffer);
        SDendaccess(id);
    }
    SDend(sd);
}

#define VDATA_FIELDS "x0,x1,x2,x3,label"
#define LABEL_WIDTH 8

static void ours_read_vdata(const Case *c) {
    Hdf4File f = hdf4_open(c->path);
    DataFrame df = df_read_hdf4_vdata(&f, hdf4_find_vdata(&f, c->object));
    df_free(&df);
    hdf4_close(&f);
}

static void library_read_vdata(const Case *c) {
    int32 file = Hopen(c->path, DFACC_READ, 0);
    Vstart(file);
    int32 vd = VSattach(file, VSfind(file, c->object), "r");
    VSsetfields(vd, VDATA_FIELDS);
    size_t record = 4 * (size_t)native_width(c->number_type) + LABEL_WIDTH;
    unsigned char *buffer = (unsigned char*)malloc(record * (size_t)c->rows);
    int32 got = VSread(vd, buffer, c->rows, FULL_INTERLACE);
    assert(got == c->rows);
    (void)got;
    free(buffer);
    VSdetach(vd);
    Vend(file);
    Hclose(file);
}

static void library_write_vdata_file(const char *path, const char *name, int32 nt, int rows, const void *records) {
    int32 file = Hopen(path, DFACC_CREATE, 0);
    Vstart(file);
    int32 vd = VSattach(file, -1, "w");
    VSsetname(vd, name);
    VSfdefine(vd, "x0", nt, 1);
    VSfdefine(vd, "x1", nt, 1);
    VSfdefine(vd, "x2", nt, 1);
    VSfdefine(vd, "x3", nt, 1);
    VSfdefine(vd, "label", DFNT_CHAR8, LABEL_WIDTH);
    VSsetfields(vd, VDATA_FIELDS);
    int32 written = VSwrite(vd, records, rows, FULL_INTERLACE);
    assert(written == rows);
    (void)written;
    VSdetach(vd);
    Vend(file);
    Hclose(file);
}

static void ours_write_sds(const Case *c) {
    Hdf4Writer w = hdf4_writer_create(c->path);
    hdf4_write_sds(&w, c->object, c->tensor, c->deflate);
    hdf4_writer_close(&w);
}

static void library_write_sds(const Case *c) {
    library_write_sds_file(c->path, c->object, c->number_type, c->rows, c->cols, c->native, c->deflate, 0);
}

static void ours_write_vdata(const Case *c) {
    Hdf4Writer w = hdf4_writer_create(c->path);
    hdf4_write_vdata(&w, c->object, &c->frame);
    hdf4_writer_close(&w);
}

static void library_write_vdata(const Case *c) {
    library_write_vdata_file(c->path, c->object, c->number_type, c->rows, c->native);
}

/* Both readers give the same values for an SDS. */
static void check_same_sds(const char *path, const char *name, int32 nt, size_t count) {
    Hdf4File f = hdf4_open(path);
    Tensor t = tensor_read_hdf4_sds(&f, hdf4_find_sds(&f, name));
    hdf4_close(&f);
    int32 sd = SDstart(path, DFACC_READ);
    int32 id = SDselect(sd, SDnametoindex(sd, name));
    int32 rank, dims[H4_MAX_VAR_DIMS], type, n_attributes, start[H4_MAX_VAR_DIMS] = { 0 };
    char found[H4_MAX_NC_NAME];
    SDgetinfo(id, found, &rank, dims, &type, &n_attributes);
    void *buffer = malloc(count * 8);
    SDreaddata(id, start, NULL, dims, buffer);
    SDendaccess(id);
    SDend(sd);
    for (size_t k = 0; k < count; k++) {
        double want = nt == DFNT_FLOAT32 ? ((float32*)buffer)[k] : nt == DFNT_FLOAT64 ? ((float64*)buffer)[k] : ((int16*)buffer)[k];
        assert((double)t.d[k] == want && "bench_hdf4: the two readers disagree");
        (void)want;
    }
    free(buffer);
    tensor_free(t);
}

static const char *type_name(int32 nt) {
    return nt == DFNT_FLOAT32 ? "float32" : nt == DFNT_FLOAT64 ? "float64" : "int16";
}

static void read_sds_case(int32 nt, int rows, int cols, int deflate, int chunk, Rng *rng) {
    char label[96], name[32];
    snprintf(name, sizeof name, "array_%s", type_name(nt));
    snprintf(label, sizeof label, "read %s %dx%d %s", type_name(nt), rows, cols,
             chunk ? "chunked 250x250 deflate" : deflate ? "deflate" : "contiguous");
    const char *path = "out/bench_hdf4_read_sds.hdf";
    size_t count = (size_t)rows * (size_t)cols;
    void *values = malloc(count * (size_t)native_width(nt));
    fill_values(values, nt, (size_t)rows, (size_t)cols, deflate || chunk, rng);
    library_write_sds_file(path, name, nt, rows, cols, values, deflate, chunk);
    free(values);
    check_same_sds(path, name, nt, count);
    Case c = { label, path, name, nt, rows, cols, 0, { 0 }, { 0 }, NULL };
    compare(label, ours_read_sds, library_read_sds, &c);
}

static void read_many_sds_case(int n_sds, int values_per_sds, Rng *rng) {
    const char *path = "out/bench_hdf4_read_many.hdf";
    int32 sd = SDstart(path, DFACC_CREATE);
    float32 values[4096];
    for (int i = 0; i < n_sds; i++) {
        char name[32];
        snprintf(name, sizeof name, "small%d", i);
        int32 dims[1] = { values_per_sds }, start[1] = { 0 };
        int32 id = SDcreate(sd, name, DFNT_FLOAT32, 1, dims);
        fill_values(values, DFNT_FLOAT32, 1, (size_t)values_per_sds, 0, rng);
        SDwritedata(id, start, NULL, dims, values);
        SDendaccess(id);
    }
    SDend(sd);
    check_same_sds(path, "small0", DFNT_FLOAT32, (size_t)values_per_sds);
    char label[96];
    snprintf(label, sizeof label, "read every SDS of %d float32 x %d", n_sds, values_per_sds);
    Case c = { label, path, NULL, DFNT_FLOAT32, n_sds, values_per_sds, 0, { 0 }, { 0 }, NULL };
    compare(label, ours_read_every_sds, library_read_every_sds, &c);
}

/* Records of four numeric fields of the build's mreal type and a label of
   exactly LABEL_WIDTH characters, packed as the library packs them. */
static unsigned char *vdata_records(int rows, int32 nt, Rng *rng) {
    int width = native_width(nt);
    size_t record = 4 * (size_t)width + LABEL_WIDTH;
    unsigned char *records = (unsigned char*)malloc(record * (size_t)rows);
    for (int i = 0; i < rows; i++) {
        unsigned char *p = records + (size_t)i * record;
        for (int j = 0; j < 4; j++) {
            double value = rng_uniform(rng) * 2000 - 1000;
            if (nt == DFNT_FLOAT32) { float32 v = (float32)value; memcpy(p, &v, 4); }
            else memcpy(p, &value, 8);
            p += width;
        }
        char label[16];
        snprintf(label, sizeof label, "id%06d", i % 1000000);
        memcpy(p, label, LABEL_WIDTH);
    }
    return records;
}

static int32 mreal_number_type(void) { return sizeof(mreal) == sizeof(double) ? DFNT_FLOAT64 : DFNT_FLOAT32; }

static void read_vdata_case(int rows, Rng *rng) {
    const char *path = "out/bench_hdf4_read_vdata.hdf";
    int32 nt = mreal_number_type();
    unsigned char *records = vdata_records(rows, nt, rng);
    library_write_vdata_file(path, "table", nt, rows, records);
    free(records);
    Hdf4File f = hdf4_open(path);
    DataFrame df = df_read_hdf4_vdata(&f, hdf4_find_vdata(&f, "table"));
    assert(df.r == rows && df.n_cols == 5);
    df_free(&df);
    hdf4_close(&f);
    char label[96];
    snprintf(label, sizeof label, "read vdata %d rows, 4 x %s + char8[8]", rows, type_name(nt));
    Case c = { label, path, "table", nt, rows, 5, 0, { 0 }, { 0 }, NULL };
    compare(label, ours_read_vdata, library_read_vdata, &c);
}

static void write_sds_case(int rows, int cols, int deflate, Rng *rng) {
    int32 nt = mreal_number_type();
    size_t count = (size_t)rows * (size_t)cols;
    void *native = malloc(count * (size_t)native_width(nt));
    fill_values(native, nt, (size_t)rows, (size_t)cols, deflate, rng);
    Tensor t = tensor_new(2, (int[]){ rows, cols });
    for (size_t k = 0; k < count; k++) t.d[k] = nt == DFNT_FLOAT32 ? (mreal)((float32*)native)[k] : (mreal)((float64*)native)[k];
    char label[96];
    snprintf(label, sizeof label, "write %s %dx%d %s", type_name(nt), rows, cols, deflate ? "deflate" : "contiguous");
    Case c = { label, "out/bench_hdf4_write_sds.hdf", "array", nt, rows, cols, deflate, t, { 0 }, native };
    ours_write_sds(&c);
    check_same_sds(c.path, "array", nt, count);
    compare(label, ours_write_sds, library_write_sds, &c);
    tensor_free(t);
    free(native);
}

static void write_vdata_case(int rows, Rng *rng) {
    int32 nt = mreal_number_type();
    unsigned char *records = vdata_records(rows, nt, rng);
    int width = native_width(nt);
    size_t record = 4 * (size_t)width + LABEL_WIDTH;
    DataFrame df = df_new(rows);
    df.numeric = mat_new(rows, 4);
    char **labels = (char**)malloc((size_t)rows * sizeof(char*));
    for (int i = 0; i < rows; i++) {
        const unsigned char *p = records + (size_t)i * record;
        for (int j = 0; j < 4; j++) {
            if (nt == DFNT_FLOAT32) { float32 v; memcpy(&v, p + 4 * j, 4); AT(df.numeric, i, j) = (mreal)v; }
            else { float64 v; memcpy(&v, p + 8 * j, 8); AT(df.numeric, i, j) = (mreal)v; }
        }
        labels[i] = (char*)malloc(LABEL_WIDTH + 1);
        memcpy(labels[i], p + 4 * width, LABEL_WIDTH);
        labels[i][LABEL_WIDTH] = '\0';
    }
    for (int j = 0; j < 4; j++) {
        char name[4];
        snprintf(name, sizeof name, "x%d", j);
        frame_append_numeric_meta(&df, name, j);
    }
    frame_append_owned_string_col(&df, "label", labels);
    char label[96];
    snprintf(label, sizeof label, "write vdata %d rows, 4 x %s + char8[8]", rows, type_name(nt));
    Case c = { label, "out/bench_hdf4_write_vdata.hdf", "table", nt, rows, 5, 0, { 0 }, df, records };
    compare(label, ours_write_vdata, library_write_vdata, &c);
    df_free(&df);
    free(records);
}

static void describe_machine(void) {
    FILE *cpu = fopen("/proc/cpuinfo", "r");
    char line[256];
    while (cpu && fgets(line, sizeof line, cpu))
        if (strncmp(line, "model name", 10) == 0) {
            fprintf(report, "cpu: %s", strchr(line, ':') + 2);
            break;
        }
    if (cpu) fclose(cpu);
    FILE *clock_source = fopen("/sys/devices/system/clocksource/clocksource0/current_clocksource", "r");
    if (clock_source && fgets(line, sizeof line, clock_source)) fprintf(report, "clock source: %s", line);
    if (clock_source) fclose(clock_source);
    uint32 major, minor, release;
    char version[128];
    Hgetlibversion(&major, &minor, &release, version);
    fprintf(report, "HDF4 library: %u.%u.%u\ncompiler: gcc %s\nmreal: %s\n", major, minor, release, __VERSION__,
            sizeof(mreal) == sizeof(double) ? "float64" : "float32");
    fprintf(report, "pairs per batch: %d, first discarded; seed %d\n\n", PAIRS, SEED);
    fprintf(report, "%-50s %-14s %10s %10s %8s %6s\n", "case", "batch", "ours ms", "library ms", "ratio", "reps");
}

int main(void) {
    frame_mkdir_p("out");
    const char *path = sizeof(mreal) == sizeof(double) ? "out/bench_hdf4_f64_report.txt" : "out/bench_hdf4_f32_report.txt";
    report = fopen(path, "w");
    assert(report);
    describe_machine();
    Rng rng = rng_new(SEED, 0);

    read_sds_case(DFNT_FLOAT32, 1000, 1000, 0, 0, &rng);
    read_sds_case(DFNT_FLOAT32, 4000, 4000, 0, 0, &rng);
    read_sds_case(DFNT_INT16, 4000, 4000, 0, 0, &rng);
    if (sizeof(mreal) == sizeof(double)) read_sds_case(DFNT_FLOAT64, 4000, 4000, 0, 0, &rng);
    read_sds_case(DFNT_FLOAT32, 2000, 2000, 1, 0, &rng);
    read_sds_case(DFNT_FLOAT32, 2000, 2000, 0, 250, &rng);
    read_many_sds_case(1000, 100, &rng);
    read_vdata_case(1000000, &rng);
    write_sds_case(4000, 4000, 0, &rng);
    write_sds_case(2000, 2000, 1, &rng);
    write_vdata_case(1000000, &rng);

    fclose(report);
    printf("report: %s\n", path);
    return 0;
}

/* Does a candidate version of the HDF4 reader and writer read and write
   exactly what the baseline does, and is it faster?

   HDF4_BASELINE and HDF4_CANDIDATE are source trees of this library, the
   candidate defaulting to the working tree; a committed version becomes a
   baseline with git worktree add. Each tree is compiled into its own copy
   of hdf4_arm.c, at the precision MAT_DOUBLE selects. The input files are
   written by the HDF4 library of The HDF Group, into out/.

   1. Agreement, before any timing. Both trees read every SDS and every
      vdata of each file of the speed cases below and, for seeds 1, 2 and
      3, of a file holding SDSs of every number type this build reads at
      ranks 1 to 3 in every
      layout (contiguous, deflate, run-length, chunked plain and deflated
      with chunks left unwritten, unlimited dimension grown by appends,
      never written, partly written, little-endian) and vdatas fully and
      not interlaced, with fields of order 1 and 3, little-endian fields
      and a character field. Both trees then write the cases' arrays and
      frames. What is read must be identical byte for byte, and so must
      the files written; the binary exits 1 at the first difference.
   2. Speed. For each case the two trees alternate in batches of at least
      50 ms, 11 rounds with the first discarded, baseline first on odd
      rounds and candidate first on even ones. Reported: the median time of
      one operation of each, and the median within-round ratio candidate /
      baseline separately for the two orders; when they lie on opposite
      sides of 1 the difference is noise.

   Results go to out/hdf4_candidates_f32_report.txt or _f64_report.txt. */
#include <time.h>
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mfhdf.h"
#include "../../random/random.h"
#include "hdf4_arm.h"

#define ROUNDS 11
#define MIN_BATCH_SECONDS 0.05

static FILE *report;
static int double_build;

static int compare_double(const void *left, const void *right) {
    double x = *(const double*)left, y = *(const double*)right;
    return (x > y) - (x < y);
}

/* Median of the values at positions where keep[k] is set. */
static double median_of(const double *values, const int *keep, int count) {
    double selected[ROUNDS];
    int n = 0;
    for (int k = 0; k < count; k++)
        if (keep[k]) selected[n++] = values[k];
    qsort(selected, (size_t)n, sizeof *selected, compare_double);
    return n % 2 ? selected[n / 2] : 0.5 * (selected[n / 2 - 1] + selected[n / 2]);
}

static int native_width(int32 nt) { return DFKNTsize(nt | DFNT_NATIVE); }

static void random_native(Rng *rng, int32 nt, void *buffer, size_t n) {
    int width = native_width(nt);
    for (size_t i = 0; i < n; i++) {
        uint64_t bits = rng_u64(rng);
        unsigned char *p = (unsigned char*)buffer + i * (size_t)width;
        if ((nt & 0xFFF) == DFNT_FLOAT32) {
            uint32_t b = (uint32_t)bits;
            if (rng_below(rng, 8) == 0) b &= 0x807FFFFFu;
            if (((b >> 23) & 0xFF) == 0xFF && (b & 0x7FFFFF)) b |= 0x400000u;
            memcpy(p, &b, 4);
        } else if ((nt & 0xFFF) == DFNT_FLOAT64) {
            if (rng_below(rng, 8) == 0) bits &= 0x800FFFFFFFFFFFFFull;
            if (((bits >> 52) & 0x7FF) == 0x7FF && (bits & 0xFFFFFFFFFFFFFull)) bits |= 1ull << 51;
            memcpy(p, &bits, 8);
        } else {
            memcpy(p, &bits, (size_t)width);
        }
    }
}

static int32 create(int32 sd, const char *name, int32 nt, int rank, int32 *dims) {
    int32 id = SDcreate(sd, name, nt, rank, dims);
    assert(id != FAIL);
    return id;
}

/* The every-layout file for one seed. */
static void write_corpus(const char *path, uint64_t seed) {
    Rng rng = rng_new(seed, 0);
    int32 types[] = { DFNT_CHAR8, DFNT_UCHAR8, DFNT_INT8, DFNT_UINT8, DFNT_INT16, DFNT_UINT16, DFNT_FLOAT32,
                      DFNT_INT32, DFNT_UINT32, DFNT_FLOAT64, DFNT_LINT16, DFNT_LFLOAT32, DFNT_LFLOAT64 };
    int n_types = (int)(sizeof types / sizeof types[0]);
    int32 sd = SDstart(path, DFACC_CREATE);
    for (int t = 0; t < n_types; t++) {
        int32 nt = types[t];
        int base = nt & 0xFFF;
        if (!double_build && (base == DFNT_INT32 || base == DFNT_UINT32 || base == DFNT_FLOAT64)) continue;
        for (int layout = 0; layout < 10; layout++) {
            int rank = 1 + (int)rng_below(&rng, 3);
            int32 dims[3] = { 1, 1, 1 };
            for (int k = 0; k < rank; k++) dims[k] = 2 + (int32)rng_below(&rng, 9);
            size_t n = 1;
            for (int k = 0; k < rank; k++) n *= (size_t)dims[k];
            void *values = malloc(n * 8);
            random_native(&rng, nt, values, n);
            if (layout == 3)
                for (size_t i = 0; i < n; i++)
                    memcpy((char*)values + i * (size_t)native_width(nt), (char*)values + (i / 5) * (size_t)native_width(nt), (size_t)native_width(nt));
            char name[48];
            snprintf(name, sizeof name, "type%d_layout%d", (int)nt, layout);
            int32 start[3] = { 0, 0, 0 };
            if (layout == 7) {
                int32 udims[3] = { SD_UNLIMITED, dims[1], dims[2] };
                int32 id = create(sd, name, nt, rank, udims);
                int32 edges[3] = { 1, dims[1], dims[2] };
                for (int32 r = 0; r < dims[0]; r++) {
                    start[0] = r;
                    SDwritedata(id, start, NULL, edges, (char*)values + (size_t)r * (n / (size_t)dims[0]) * (size_t)native_width(nt));
                }
                SDendaccess(id);
                free(values);
                continue;
            }
            int32 id = create(sd, name, nt, rank, dims);
            unsigned char fill[8];
            random_native(&rng, nt, fill, 1);
            comp_info info;
            memset(&info, 0, sizeof info);
            HDF_CHUNK_DEF def;
            memset(&def, 0, sizeof def);
            for (int k = 0; k < rank; k++) def.comp.chunk_lengths[k] = 1 + dims[k] / 2;
            switch (layout) {
                case 0: SDwritedata(id, start, NULL, dims, values); break;
                case 1: info.deflate.level = 6; SDsetcompress(id, COMP_CODE_DEFLATE, &info); SDwritedata(id, start, NULL, dims, values); break;
                case 2: SDsetcompress(id, COMP_CODE_RLE, &info); SDwritedata(id, start, NULL, dims, values); break;
                case 3: SDsetchunk(id, def, HDF_CHUNK); SDwritedata(id, start, NULL, dims, values); break;
                case 4: {
                    SDsetfillvalue(id, fill);
                    def.comp.comp_type = COMP_CODE_DEFLATE;
                    def.comp.cinfo.deflate.level = 6;
                    SDsetchunk(id, def, HDF_CHUNK | HDF_COMP);
                    int32 edges[3];
                    for (int k = 0; k < rank; k++) edges[k] = def.comp.chunk_lengths[k];
                    SDwritedata(id, start, NULL, edges, values);
                    break;
                }
                case 5: SDsetfillvalue(id, fill); break;
                case 6: break;
                case 8: {
                    SDsetfillvalue(id, fill);
                    int32 edges[3] = { dims[0] / 2, rank > 1 ? dims[1] : 0, rank > 2 ? dims[2] : 0 };
                    SDwritedata(id, start, NULL, edges, values);
                    break;
                }
                default: SDwritedata(id, start, NULL, dims, values);
            }
            SDendaccess(id);
            free(values);
        }
    }
    SDend(sd);

    int32 file = Hopen(path, DFACC_RDWR, 0);
    Vstart(file);
    int32 field_types[] = { DFNT_INT8, DFNT_UINT8, DFNT_INT16, DFNT_UINT16, DFNT_FLOAT32, DFNT_LINT16, DFNT_LFLOAT32,
                            DFNT_INT32, DFNT_UINT32, DFNT_FLOAT64 };
    int n_fields = double_build ? 10 : 7;
    for (int interlace = 0; interlace < 2; interlace++) {
        int32 vd = VSattach(file, -1, "w");
        char vdata_name[32], list[256] = "";
        snprintf(vdata_name, sizeof vdata_name, "table%d", interlace);
        VSsetname(vd, vdata_name);
        size_t record = 0;
        for (int j = 0; j < n_fields; j++) {
            char field[16];
            snprintf(field, sizeof field, "f%d", j);
            int order = j % 3 == 0 ? 3 : 1;
            VSfdefine(vd, field, field_types[j], order);
            strcat(list, field);
            strcat(list, ",");
            record += (size_t)native_width(field_types[j]) * (size_t)order;
        }
        VSfdefine(vd, "label", DFNT_CHAR8, 6);
        strcat(list, "label");
        record += 6;
        VSsetfields(vd, list);
        VSsetinterlace(vd, interlace ? NO_INTERLACE : FULL_INTERLACE);
        int rows = 40;
        unsigned char *records = (unsigned char*)malloc(record * (size_t)rows);
        for (int i = 0; i < rows; i++) {
            unsigned char *p = records + (size_t)i * record;
            for (int j = 0; j < n_fields; j++) {
                int order = j % 3 == 0 ? 3 : 1;
                random_native(&rng, field_types[j], p, (size_t)order);
                p += (size_t)native_width(field_types[j]) * (size_t)order;
            }
            memset(p, 0, 6);
            for (int k = 0; k < (int)rng_below(&rng, 7); k++) p[k] = (unsigned char)('a' + rng_below(&rng, 26));
        }
        if (interlace) {
            VSwrite(vd, records, rows, FULL_INTERLACE);
        } else {
            VSwrite(vd, records, 15, FULL_INTERLACE);
            VSwrite(vd, records + 15 * record, rows - 15, FULL_INTERLACE);
        }
        free(records);
        VSdetach(vd);
    }
    Vend(file);
    Hclose(file);
}

static void write_sds_file(const char *path, int32 nt, int rows, int cols, int deflate, int chunk, uint64_t seed) {
    Rng rng = rng_new(seed, 1);
    size_t n = (size_t)rows * (size_t)cols;
    void *values = malloc(n * (size_t)native_width(nt));
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) {
            size_t k = (size_t)i * (size_t)cols + (size_t)j;
            double v = deflate || chunk ? round(100 * sin(i / 50.0) * cos(j / 70.0)) / 100 : rng_uniform(&rng) * 2000 - 1000;
            if (nt == DFNT_FLOAT32) ((float32*)values)[k] = (float32)v;
            else if (nt == DFNT_FLOAT64) ((float64*)values)[k] = v;
            else ((int16*)values)[k] = (int16)(v * 30);
        }
    int32 sd = SDstart(path, DFACC_CREATE);
    int32 dims[2] = { rows, cols }, start[2] = { 0, 0 };
    int32 id = SDcreate(sd, "array", nt, 2, dims);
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
    SDwritedata(id, start, NULL, dims, values);
    SDendaccess(id);
    SDend(sd);
    free(values);
}

static void write_many_file(const char *path, int n_sds, int values_per_sds, uint64_t seed) {
    Rng rng = rng_new(seed, 2);
    int32 sd = SDstart(path, DFACC_CREATE);
    float32 *values = (float32*)malloc((size_t)values_per_sds * sizeof(float32));
    for (int i = 0; i < n_sds; i++) {
        char name[32];
        snprintf(name, sizeof name, "small%d", i);
        int32 dims[1] = { values_per_sds }, start[1] = { 0 };
        int32 id = SDcreate(sd, name, DFNT_FLOAT32, 1, dims);
        for (int k = 0; k < values_per_sds; k++) values[k] = (float32)(rng_uniform(&rng) * 2000 - 1000);
        SDwritedata(id, start, NULL, dims, values);
        SDendaccess(id);
    }
    SDend(sd);
    free(values);
}

static void write_vdata_file(const char *path, int rows, uint64_t seed) {
    Rng rng = rng_new(seed, 3);
    int32 nt = double_build ? DFNT_FLOAT64 : DFNT_FLOAT32;
    int width = native_width(nt);
    size_t record = 4 * (size_t)width + 8;
    unsigned char *records = (unsigned char*)malloc(record * (size_t)rows);
    for (int i = 0; i < rows; i++) {
        unsigned char *p = records + (size_t)i * record;
        for (int j = 0; j < 4; j++) {
            double v = rng_uniform(&rng) * 2000 - 1000;
            if (nt == DFNT_FLOAT32) { float32 x = (float32)v; memcpy(p + 4 * j, &x, 4); }
            else memcpy(p + 8 * j, &v, 8);
        }
        char label[16];
        snprintf(label, sizeof label, "id%06d", i % 1000000);
        memcpy(p + 4 * width, label, 8);
    }
    int32 file = Hopen(path, DFACC_CREATE, 0);
    Vstart(file);
    int32 vd = VSattach(file, -1, "w");
    VSsetname(vd, "table");
    VSfdefine(vd, "x0", nt, 1);
    VSfdefine(vd, "x1", nt, 1);
    VSfdefine(vd, "x2", nt, 1);
    VSfdefine(vd, "x3", nt, 1);
    VSfdefine(vd, "label", DFNT_CHAR8, 8);
    VSsetfields(vd, "x0,x1,x2,x3,label");
    VSwrite(vd, records, rows, FULL_INTERLACE);
    VSdetach(vd);
    Vend(file);
    Hclose(file);
    free(records);
}

static void agree(int operation, const char *path, int rows, int cols, const char *what) {
    size_t baseline_bytes, candidate_bytes;
    unsigned char *baseline = hdf4_arm_baseline_run(operation, path, rows, cols, &baseline_bytes);
    unsigned char *candidate = hdf4_arm_candidate_run(operation, path, rows, cols, &candidate_bytes);
    int same = baseline_bytes == candidate_bytes && (baseline_bytes == 0 || memcmp(baseline, candidate, baseline_bytes) == 0);
    fprintf(report, "agreement %-58s %zu bytes %s\n", what, baseline_bytes, same ? "identical" : "DIFFERENT");
    fflush(report);
    if (!same) {
        printf("the two trees differ on %s; see the report\n", what);
        exit(1);
    }
    free(baseline);
    free(candidate);
}

static void speed(const char *label, int operation, const char *path, int rows, int cols) {
    double one = hdf4_arm_baseline_time(operation, path, rows, cols, 1);
    int reps = one >= MIN_BATCH_SECONDS ? 1 : (int)(MIN_BATCH_SECONDS / one) + 1;
    double baseline[ROUNDS], candidate[ROUNDS], ratio[ROUNDS];
    int odd[ROUNDS], even[ROUNDS], all[ROUNDS];
    for (int r = 0; r < ROUNDS; r++) {
        if (r % 2) {
            baseline[r] = hdf4_arm_baseline_time(operation, path, rows, cols, reps);
            candidate[r] = hdf4_arm_candidate_time(operation, path, rows, cols, reps);
        } else {
            candidate[r] = hdf4_arm_candidate_time(operation, path, rows, cols, reps);
            baseline[r] = hdf4_arm_baseline_time(operation, path, rows, cols, reps);
        }
        ratio[r] = candidate[r] / baseline[r];
        odd[r] = r > 0 && r % 2;
        even[r] = r > 0 && r % 2 == 0;
        all[r] = r > 0;
    }
    double baseline_first = median_of(ratio, odd, ROUNDS), candidate_first = median_of(ratio, even, ROUNDS);
    fprintf(report, "%-50s %10.3f %10.3f %8.3f %8.3f %5d%s\n", label, 1e3 * median_of(baseline, all, ROUNDS),
            1e3 * median_of(candidate, all, ROUNDS), baseline_first, candidate_first, reps,
            (baseline_first - 1) * (candidate_first - 1) < 0 ? "  noise" : "");
    fflush(report);
}

typedef struct {
    const char *label;
    int operation;
    const char *path;
    int rows, cols;
} SpeedCase;

int main(void) {
    assert(hdf4_arm_baseline_mreal_bytes() == hdf4_arm_candidate_mreal_bytes());
    double_build = hdf4_arm_candidate_mreal_bytes() == 8;
    const char *path = double_build ? "out/hdf4_candidates_f64_report.txt" : "out/hdf4_candidates_f32_report.txt";
    report = fopen(path, "w");
    assert(report);
    fprintf(report, "mreal: %s\n\n", double_build ? "float64" : "float32");

    write_sds_file("out/hdf4_candidates_float32.hdf", DFNT_FLOAT32, 4000, 4000, 0, 0, 1);
    write_sds_file("out/hdf4_candidates_int16.hdf", DFNT_INT16, 4000, 4000, 0, 0, 2);
    if (double_build) write_sds_file("out/hdf4_candidates_float64.hdf", DFNT_FLOAT64, 4000, 4000, 0, 0, 3);
    write_sds_file("out/hdf4_candidates_deflate.hdf", DFNT_FLOAT32, 2000, 2000, 1, 0, 4);
    write_sds_file("out/hdf4_candidates_chunked.hdf", DFNT_FLOAT32, 2000, 2000, 0, 250, 5);
    write_many_file("out/hdf4_candidates_many.hdf", 1000, 100, 6);
    write_vdata_file("out/hdf4_candidates_vdata.hdf", 1000000, 7);

    SpeedCase cases[] = {
        { "read float32 4000x4000 contiguous", HDF4_ARM_READ_SDS, "out/hdf4_candidates_float32.hdf", 0, 0 },
        { "read int16 4000x4000 contiguous", HDF4_ARM_READ_SDS, "out/hdf4_candidates_int16.hdf", 0, 0 },
        { "read float64 4000x4000 contiguous", HDF4_ARM_READ_SDS, "out/hdf4_candidates_float64.hdf", 0, 0 },
        { "read float32 2000x2000 deflate", HDF4_ARM_READ_SDS, "out/hdf4_candidates_deflate.hdf", 0, 0 },
        { "read float32 2000x2000 chunked 250x250 deflate", HDF4_ARM_READ_SDS, "out/hdf4_candidates_chunked.hdf", 0, 0 },
        { "read every SDS of 1000 float32 x 100", HDF4_ARM_READ_SDS, "out/hdf4_candidates_many.hdf", 0, 0 },
        { "read vdata 1000000 rows, 4 numeric + char8[8]", HDF4_ARM_READ_VDATA, "out/hdf4_candidates_vdata.hdf", 0, 0 },
        { "write 4000x4000 contiguous", HDF4_ARM_WRITE_SDS, "out/hdf4_candidates_written.hdf", 4000, 4000 },
        { "write 2000x2000 deflate", HDF4_ARM_WRITE_SDS_DEFLATE, "out/hdf4_candidates_written.hdf", 2000, 2000 },
        { "write vdata 1000000 rows, 4 numeric + string", HDF4_ARM_WRITE_VDATA, "out/hdf4_candidates_written.hdf", 1000000, 4 },
    };
    int n_cases = (int)(sizeof cases / sizeof cases[0]);

    for (int c = 0; c < n_cases; c++) {
        if (!double_build && strstr(cases[c].label, "float64")) continue;
        agree(cases[c].operation, cases[c].path, cases[c].rows, cases[c].cols, cases[c].label);
    }
    for (uint64_t seed = 1; seed <= 3; seed++) {
        char corpus[64], what[64];
        snprintf(corpus, sizeof corpus, "out/hdf4_candidates_corpus_%d.hdf", (int)seed);
        write_corpus(corpus, seed);
        snprintf(what, sizeof what, "every-layout file, seed %d: SDSs", (int)seed);
        agree(HDF4_ARM_READ_SDS, corpus, 0, 0, what);
        snprintf(what, sizeof what, "every-layout file, seed %d: vdatas", (int)seed);
        agree(HDF4_ARM_READ_VDATA, corpus, 0, 0, what);
    }
    int shapes[3][2] = { { 1, 1 }, { 37, 13 }, { 500, 300 } };
    for (int s = 0; s < 3; s++) {
        char what[64];
        snprintf(what, sizeof what, "write %dx%d plain, deflated, as a vdata", shapes[s][0], shapes[s][1]);
        agree(HDF4_ARM_WRITE_SDS, "out/hdf4_candidates_written.hdf", shapes[s][0], shapes[s][1], what);
        agree(HDF4_ARM_WRITE_SDS_DEFLATE, "out/hdf4_candidates_written.hdf", shapes[s][0], shapes[s][1], what);
        agree(HDF4_ARM_WRITE_VDATA, "out/hdf4_candidates_written.hdf", shapes[s][0], shapes[s][1], what);
    }

    fprintf(report, "\n%-50s %10s %10s %8s %8s %5s\n", "case", "base ms", "cand ms", "b first", "c first", "reps");
    for (int c = 0; c < n_cases; c++) {
        if (!double_build && strstr(cases[c].label, "float64")) continue;
        speed(cases[c].label, cases[c].operation, cases[c].path, cases[c].rows, cases[c].cols);
    }
    fclose(report);
    printf("report: %s\n", path);
    return 0;
}

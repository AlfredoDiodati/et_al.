/* Where a read through the et_al. HDF4 reader spends its time, stage by
   stage, next to the whole read through the HDF4 library on the same file.

   Files, written by the library with seed 20261213 into out/:
   - float32 4000 x 4000 and int16 4000 x 4000, contiguous, uniform values
     on (-1000, 1000) (int16: 30 times that, truncated);
   - float32 2000 x 2000 deflated at level 6, holding
     round(100 sin(i / 50) cos(j / 70)) / 100;
   - a vdata of 1000000 records: 4 fields of the build's mreal type,
     uniform on (-1000, 1000), and an 8-character field.

   Each stage is timed with the processor's time-stamp counter, which
   costs tens of cycles to read, against stages of milliseconds; cycles are
   converted to milliseconds by timing 200 ms of the monotonic clock with
   the same counter. The stages call the reader's internal functions in
   the order its public read functions call them, so this file has to
   follow that order when it changes. 7 repetitions of each read, the
   first discarded, median reported. Written to
   out/hdf4_read_stages_f32_report.txt or out/hdf4_read_stages_f64_report.txt. */
#include <time.h>
#include <x86intrin.h>
#include "mfhdf.h"
#include "../../frame/hdf4.h"
#include "../../random/random.h"

#define REPS 7
#define MAX_STAGES 12
#define SEED 20261213

static double ms_per_cycle;
static FILE *report;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static void calibrate(void) {
    double start = now();
    uint64_t cycles = __rdtsc();
    while (now() - start < 0.2) {}
    ms_per_cycle = 1e3 * (now() - start) / (double)(__rdtsc() - cycles);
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

/* Stage times of the repetitions, stage s of repetition r at [s][r]. */
typedef struct {
    const char *names[MAX_STAGES];
    double ms[MAX_STAGES][REPS];
    int n_stages;
    uint64_t mark;
} Stages;

static void stage_start(Stages *st) { st->mark = __rdtsc(); }

static void stage_end(Stages *st, int stage, const char *name, int rep) {
    uint64_t t = __rdtsc();
    st->names[stage] = name;
    st->ms[stage][rep] = ms_per_cycle * (double)(t - st->mark);
    if (stage + 1 > st->n_stages) st->n_stages = stage + 1;
    st->mark = __rdtsc();
}

static void print_stages(const char *title, Stages *st, double library_ms) {
    double total = 0;
    fprintf(report, "%s\n", title);
    for (int s = 0; s < st->n_stages; s++) {
        double m = median_after_first(st->ms[s], REPS);
        total += m;
        fprintf(report, "  %-52s %9.3f ms\n", st->names[s], m);
    }
    fprintf(report, "  %-52s %9.3f ms\n", "sum of the stage medians", total);
    fprintf(report, "  %-52s %9.3f ms\n\n", "whole read through the HDF4 library (median)", library_ms);
    fflush(report);
}

static int native_width(int32 nt) { return DFKNTsize(nt | DFNT_NATIVE); }

static void write_sds(const char *path, int32 nt, int rows, int cols, int deflate, Rng *rng) {
    size_t count = (size_t)rows * (size_t)cols;
    void *values = malloc(count * (size_t)native_width(nt));
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++) {
            size_t k = (size_t)i * (size_t)cols + (size_t)j;
            double v = deflate ? round(100 * sin(i / 50.0) * cos(j / 70.0)) / 100 : rng_uniform(rng) * 2000 - 1000;
            if (nt == DFNT_FLOAT32) ((float32*)values)[k] = (float32)v;
            else ((int16*)values)[k] = (int16)(v * 30);
        }
    int32 sd = SDstart(path, DFACC_CREATE);
    int32 dims[2] = { rows, cols }, start[2] = { 0, 0 };
    int32 id = SDcreate(sd, "array", nt, 2, dims);
    if (deflate) {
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

static double library_read_sds_ms(const char *path, int32 nt, int rows, int cols) {
    double times[REPS];
    void *buffer = malloc((size_t)rows * (size_t)cols * (size_t)native_width(nt));
    for (int r = 0; r < REPS; r++) {
        uint64_t t = __rdtsc();
        int32 sd = SDstart(path, DFACC_READ);
        int32 id = SDselect(sd, 0);
        int32 dims[2] = { rows, cols }, start[2] = { 0, 0 };
        SDreaddata(id, start, NULL, dims, buffer);
        SDendaccess(id);
        SDend(sd);
        times[r] = ms_per_cycle * (double)(__rdtsc() - t);
    }
    free(buffer);
    return median_after_first(times, REPS);
}

/* The stages of tensor_read_hdf4_sds and _hdf4_sds_raw for a contiguous
   or a deflated SDS. */
static void sds_stages(const char *title, const char *path, int32 nt, int rows, int cols) {
    Stages st = { 0 };
    for (int r = 0; r < REPS; r++) {
        stage_start(&st);
        Hdf4File f = hdf4_open(path);
        stage_end(&st, 0, "hdf4_open", r);
        const Hdf4Sds *sds = &f.sds[0];
        int width = _hdf4_type_width(sds->number_type);
        size_t total = _hdf4_sds_count(sds);
        unsigned char *raw = (unsigned char*)_hdf4_alloc(_hdf4_mul(total, (size_t)width));
        unsigned char fill_bytes[8];
        _hdf4_encode_value(sds->number_type, sds->_little_endian, _hdf4_default_fill(sds->number_type), fill_bytes);
        for (size_t i = 0; i < total; i++) memcpy(raw + i * (size_t)width, fill_bytes, (size_t)width);
        stage_end(&st, 1, "allocate the raw array and fill it with the fill value", r);
        const Hdf4DataDescriptor *descriptor = _hdf4_find_dd(&f, _HDF4_TAG_SD, (unsigned)sds->_data_ref);
        unsigned char *data;
        size_t len;
        if (_hdf4_is_special_tag(descriptor->tag)) {
            unsigned char *header = _hdf4_read_dd(&f, descriptor);
            unsigned char *stream;
            size_t stream_len;
            _hdf4_element(&f, _HDF4_TAG_COMPRESSED, _hdf4_u16(header + 8), &stream, &stream_len);
            stage_end(&st, 2, "read the compressed stream (malloc and fread)", r);
            data = gzip_inflate_zlib(stream, stream_len, (size_t)_hdf4_s32(header + 4), &len);
            stage_end(&st, 3, "gzip_inflate_zlib", r);
            free(stream);
            free(header);
        } else {
            _hdf4_element(&f, _HDF4_TAG_SD, (unsigned)sds->_data_ref, &data, &len);
            stage_end(&st, 2, "read the element (malloc and fread)", r);
            stage_end(&st, 3, "(no decompression)", r);
        }
        memcpy(raw, data, len);
        free(data);
        stage_end(&st, 4, "copy the element into the raw array, free it", r);
        Tensor t = _tensor_new_uninit(sds->rank, sds->shape);
        stage_end(&st, 5, "allocate the tensor", r);
        _hdf4_to_mreal(t.d, raw, total, sds->number_type, sds->_little_endian);
        stage_end(&st, 6, "_hdf4_to_mreal", r);
        free(raw);
        tensor_free(t);
        hdf4_close(&f);
        stage_end(&st, 7, "free the raw array and the tensor, hdf4_close", r);
    }
    print_stages(title, &st, library_read_sds_ms(path, nt, rows, cols));
}

#define LABEL_WIDTH 8

static int32 mreal_type(void) { return sizeof(mreal) == sizeof(double) ? DFNT_FLOAT64 : DFNT_FLOAT32; }

static void write_vdata(const char *path, int rows, Rng *rng) {
    int32 nt = mreal_type();
    int width = native_width(nt);
    size_t record = 4 * (size_t)width + LABEL_WIDTH;
    unsigned char *records = (unsigned char*)malloc(record * (size_t)rows);
    for (int i = 0; i < rows; i++) {
        unsigned char *p = records + (size_t)i * record;
        for (int j = 0; j < 4; j++) {
            double v = rng_uniform(rng) * 2000 - 1000;
            if (nt == DFNT_FLOAT32) { float32 x = (float32)v; memcpy(p + 4 * j, &x, 4); }
            else memcpy(p + 8 * j, &v, 8);
        }
        char label[16];
        snprintf(label, sizeof label, "id%06d", i % 1000000);
        memcpy(p + 4 * width, label, LABEL_WIDTH);
    }
    int32 file = Hopen(path, DFACC_CREATE, 0);
    Vstart(file);
    int32 vd = VSattach(file, -1, "w");
    VSsetname(vd, "table");
    VSfdefine(vd, "x0", nt, 1);
    VSfdefine(vd, "x1", nt, 1);
    VSfdefine(vd, "x2", nt, 1);
    VSfdefine(vd, "x3", nt, 1);
    VSfdefine(vd, "label", DFNT_CHAR8, LABEL_WIDTH);
    VSsetfields(vd, "x0,x1,x2,x3,label");
    VSwrite(vd, records, rows, FULL_INTERLACE);
    VSdetach(vd);
    Vend(file);
    Hclose(file);
    free(records);
}

static double library_read_vdata_ms(const char *path, int rows) {
    double times[REPS];
    size_t record = 4 * (size_t)native_width(mreal_type()) + LABEL_WIDTH;
    unsigned char *buffer = (unsigned char*)malloc(record * (size_t)rows);
    for (int r = 0; r < REPS; r++) {
        uint64_t t = __rdtsc();
        int32 file = Hopen(path, DFACC_READ, 0);
        Vstart(file);
        int32 vd = VSattach(file, VSfind(file, "table"), "r");
        VSsetfields(vd, "x0,x1,x2,x3,label");
        VSread(vd, buffer, rows, FULL_INTERLACE);
        VSdetach(vd);
        Vend(file);
        Hclose(file);
        times[r] = ms_per_cycle * (double)(__rdtsc() - t);
    }
    free(buffer);
    return median_after_first(times, REPS);
}

/* The stages of df_read_hdf4_vdata: the records, the numeric fields, the
   character field, the frame's release. */
static void vdata_stages(const char *path, int rows) {
    Stages st = { 0 };
    for (int r = 0; r < REPS; r++) {
        stage_start(&st);
        Hdf4File f = hdf4_open(path);
        stage_end(&st, 0, "hdf4_open", r);
        const Hdf4Vdata *vdata = &f.vdata[0];
        unsigned char *records = _hdf4_vdata_records(&f, vdata);
        stage_end(&st, 1, "read the records (malloc and fread)", r);
        size_t record_size = _hdf4_record_size(vdata);
        Mat numeric = mat_new(rows, 4);
        stage_end(&st, 2, "allocate and zero the numeric block", r);
        int type = vdata->field_types[0];
        int width = _hdf4_type_width(type);
        mreal *column = (mreal*)malloc((size_t)rows * sizeof(mreal));
        unsigned char *gathered = (unsigned char*)malloc((size_t)rows * 8);
        double gather = 0, convert = 0, scatter = 0;
        for (int j = 0; j < 4; j++) {
            uint64_t t0 = __rdtsc();
            for (int i = 0; i < rows; i++)
                memcpy(gathered + (size_t)i * (size_t)width, records + (size_t)i * record_size + (size_t)j * (size_t)width, (size_t)width);
            uint64_t t1 = __rdtsc();
            _hdf4_to_mreal(column, gathered, (size_t)rows, type, 0);
            uint64_t t2 = __rdtsc();
            for (int i = 0; i < rows; i++) AT(numeric, i, j) = column[i];
            uint64_t t3 = __rdtsc();
            gather += ms_per_cycle * (double)(t1 - t0);
            convert += ms_per_cycle * (double)(t2 - t1);
            scatter += ms_per_cycle * (double)(t3 - t2);
        }
        st.names[3] = "gather 4 numeric fields into column buffers";
        st.ms[3][r] = gather;
        st.names[4] = "_hdf4_to_mreal on the 4 columns";
        st.ms[4][r] = convert;
        st.names[5] = "copy the 4 columns into the numeric block";
        st.ms[5][r] = scatter;
        stage_start(&st);
        char **values = (char**)malloc((size_t)rows * sizeof(char*));
        for (int i = 0; i < rows; i++) {
            const char *at = (const char*)(records + (size_t)i * record_size + 4 * (size_t)width);
            size_t len = 0;
            while (len < LABEL_WIDTH && at[len] != '\0') len++;
            values[i] = (char*)malloc(len + 1);
            memcpy(values[i], at, len);
            values[i][len] = '\0';
        }
        stage_end(&st, 6, "allocate and copy 1000000 strings", r);
        for (int i = 0; i < rows; i++) free(values[i]);
        free(values);
        stage_end(&st, 7, "free 1000000 strings", r);
        free(column);
        free(gathered);
        free(records);
        mat_free(numeric);
        hdf4_close(&f);
        stage_end(&st, 8, "free the buffers, hdf4_close", r);
    }
    print_stages("read vdata 1000000 records, 4 numeric fields and char8[8]", &st, library_read_vdata_ms(path, rows));
}

int main(void) {
    frame_mkdir_p("out");
    const char *path = sizeof(mreal) == sizeof(double) ? "out/hdf4_read_stages_f64_report.txt" : "out/hdf4_read_stages_f32_report.txt";
    report = fopen(path, "w");
    assert(report);
    calibrate();
    fprintf(report, "mreal: %s; %d repetitions, first discarded, median; time-stamp counter at %.3f GHz\n\n",
            sizeof(mreal) == sizeof(double) ? "float64" : "float32", REPS, 1e-6 / ms_per_cycle);
    Rng rng = rng_new(SEED, 0);
    write_sds("out/hdf4_read_stages_float32.hdf", DFNT_FLOAT32, 4000, 4000, 0, &rng);
    sds_stages("read float32 4000 x 4000 contiguous", "out/hdf4_read_stages_float32.hdf", DFNT_FLOAT32, 4000, 4000);
    write_sds("out/hdf4_read_stages_int16.hdf", DFNT_INT16, 4000, 4000, 0, &rng);
    sds_stages("read int16 4000 x 4000 contiguous", "out/hdf4_read_stages_int16.hdf", DFNT_INT16, 4000, 4000);
    write_sds("out/hdf4_read_stages_deflate.hdf", DFNT_FLOAT32, 2000, 2000, 1, &rng);
    sds_stages("read float32 2000 x 2000 deflate", "out/hdf4_read_stages_deflate.hdf", DFNT_FLOAT32, 2000, 2000);
    write_vdata("out/hdf4_read_stages_vdata.hdf", 1000000, &rng);
    vdata_stages("out/hdf4_read_stages_vdata.hdf", 1000000);
    fclose(report);
    printf("report: %s\n", path);
    return 0;
}

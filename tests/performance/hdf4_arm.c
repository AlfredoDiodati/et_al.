/* One side of tests/performance/hdf4_candidates.c: the operations of the
   HDF4 reader and writer of the source tree on the include path, exported
   under the prefix HDF4_ARM_ENTRY. */
#include <time.h>
#include "frame/hdf4.h"
#include "hdf4_arm.h"

#ifndef HDF4_ARM_ENTRY
#error "define HDF4_ARM_ENTRY as hdf4_arm_baseline or hdf4_arm_candidate"
#endif
#define HDF4_ARM_JOIN(a, b) a##b
#define HDF4_ARM_NAME(a, b) HDF4_ARM_JOIN(a, b)

typedef struct {
    unsigned char *data;
    size_t n, cap;
} Image;

static void image_put(Image *image, const void *bytes, size_t n) {
    if (image->n + n > image->cap) {
        image->cap = 2 * (image->n + n) + 64;
        image->data = (unsigned char*)realloc(image->data, image->cap);
    }
    memcpy(image->data + image->n, bytes, n);
    image->n += n;
}

static void image_put_string(Image *image, const char *text) { image_put(image, text, strlen(text) + 1); }

/* The value written at row i and column j: the smooth field of the
   benchmark against the HDF4 library, round(100 sin(i / 50) cos(j / 70)) /
   100, which deflate compresses to about a third. */
static mreal arm_value(int i, int j) {
    return (mreal)(round(100 * sin(i / 50.0) * cos(j / 70.0)) / 100);
}

static void read_sds(const char *path, Image *image) {
    Hdf4File f = hdf4_open(path);
    for (int i = 0; i < f.n_sds; i++) {
        Tensor t = tensor_read_hdf4_sds(&f, i);
        if (image) {
            image_put(image, &t.ndim, sizeof t.ndim);
            image_put(image, t.shape, (size_t)t.ndim * sizeof(int));
            size_t count = 1;
            for (int k = 0; k < t.ndim; k++) count *= (size_t)t.shape[k];
            image_put(image, t.d, count * sizeof(mreal));
        }
        tensor_free(t);
    }
    hdf4_close(&f);
}

static void read_vdata(const char *path, Image *image) {
    Hdf4File f = hdf4_open(path);
    for (int v = 0; v < f.n_vdata; v++) {
        DataFrame df = df_read_hdf4_vdata(&f, v);
        if (image) {
            image_put(image, &df.r, sizeof df.r);
            image_put(image, &df.n_cols, sizeof df.n_cols);
            for (int i = 0; i < df.r; i++)
                for (int j = 0; j < df.numeric.c; j++) image_put(image, &AT(df.numeric, i, j), sizeof(mreal));
            for (int c = 0; c < df.n_cols; c++) image_put_string(image, df.columns[c].name);
            for (int s = 0; s < df.n_string; s++)
                for (int i = 0; i < df.r; i++) image_put_string(image, df.string_cols[s][i]);
            if (df.row_names)
                for (int i = 0; i < df.r; i++) image_put_string(image, df.row_names[i]);
        }
        df_free(&df);
    }
    hdf4_close(&f);
}

/* What a write writes, built before any timing starts: a rows x cols
   tensor, or a frame of cols numeric columns and a string column "label"
   of values id0, id1, ..., id99999 repeating. */
typedef struct {
    Tensor tensor;
    DataFrame frame;
} Input;

static Input build_input(int operation, int rows, int cols) {
    Input input;
    memset(&input, 0, sizeof input);
    if (operation == HDF4_ARM_WRITE_SDS || operation == HDF4_ARM_WRITE_SDS_DEFLATE) {
        input.tensor = tensor_new(2, (int[]){ rows, cols });
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) input.tensor.d[(size_t)i * (size_t)cols + (size_t)j] = arm_value(i, j);
    } else if (operation == HDF4_ARM_WRITE_VDATA) {
        input.frame = df_new(rows);
        input.frame.numeric = mat_new(rows, cols);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++) AT(input.frame.numeric, i, j) = arm_value(i, j);
        for (int j = 0; j < cols; j++) {
            char name[16];
            snprintf(name, sizeof name, "x%d", j);
            frame_append_numeric_meta(&input.frame, name, j);
        }
        char **labels = (char**)malloc((size_t)rows * sizeof(char*) + 1);
        for (int i = 0; i < rows; i++) {
            labels[i] = (char*)malloc(16);
            snprintf(labels[i], 16, "id%d", i % 100000);
        }
        frame_append_owned_string_col(&input.frame, "label", labels);
    }
    return input;
}

static void free_input(int operation, Input *input) {
    if (operation == HDF4_ARM_WRITE_SDS || operation == HDF4_ARM_WRITE_SDS_DEFLATE) tensor_free(input->tensor);
    else if (operation == HDF4_ARM_WRITE_VDATA) df_free(&input->frame);
}

static void run(int operation, const char *path, const Input *input, Image *image) {
    Hdf4Writer w;
    switch (operation) {
        case HDF4_ARM_READ_SDS: read_sds(path, image); break;
        case HDF4_ARM_READ_VDATA: read_vdata(path, image); break;
        case HDF4_ARM_WRITE_SDS:
        case HDF4_ARM_WRITE_SDS_DEFLATE:
            w = hdf4_writer_create(path);
            hdf4_write_sds(&w, "array", input->tensor, operation == HDF4_ARM_WRITE_SDS_DEFLATE);
            hdf4_writer_close(&w);
            break;
        case HDF4_ARM_WRITE_VDATA:
            w = hdf4_writer_create(path);
            hdf4_write_vdata(&w, "table", &input->frame);
            hdf4_writer_close(&w);
            break;
        default: assert(0);
    }
}

unsigned char *HDF4_ARM_NAME(HDF4_ARM_ENTRY, _run)(int operation, const char *path, int rows, int cols, size_t *bytes) {
    Image image = { NULL, 0, 0 };
    Input input = build_input(operation, rows, cols);
    run(operation, path, &input, &image);
    free_input(operation, &input);
    if (operation == HDF4_ARM_WRITE_SDS || operation == HDF4_ARM_WRITE_SDS_DEFLATE || operation == HDF4_ARM_WRITE_VDATA) {
        long size;
        char *file = frame_read_file(path, &size);
        image_put(&image, file, (size_t)size);
        free(file);
    }
    *bytes = image.n;
    return image.data;
}

double HDF4_ARM_NAME(HDF4_ARM_ENTRY, _time)(int operation, const char *path, int rows, int cols, int reps) {
    Input input = build_input(operation, rows, cols);
    struct timespec start, end;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (int r = 0; r < reps; r++) run(operation, path, &input, NULL);
    clock_gettime(CLOCK_MONOTONIC, &end);
    free_input(operation, &input);
    return ((double)(end.tv_sec - start.tv_sec) + 1e-9 * (double)(end.tv_nsec - start.tv_nsec)) / reps;
}

int HDF4_ARM_NAME(HDF4_ARM_ENTRY, _mreal_bytes)(void) { return (int)sizeof(mreal); }

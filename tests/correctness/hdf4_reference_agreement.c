#include "mfhdf.h"
#include "../../frame/hdf4.h"
#include "../../random/random.h"
#include "../check.h"

/* Agreement of the et_al. HDF4 reader and writer with the HDF4 library of
   The HDF Group. Two directions:

   - files written by the library, read by both: every SDS number type,
     every storage layout the reader accepts (contiguous, deflate,
     run-length, chunked with and without deflate, unlimited dimension
     grown by appends, never written, partly written, little-endian),
     attributes, coordinate variables, and vdatas with both interlaces;
   - files written by hdf4_write_sds and hdf4_write_vdata, read by the
     library: SDSs plain and deflated, and a vdata with numeric, string
     and row-name fields.

   Values are compared bit for bit as doubles, which needs a double build:
   the library's value is converted from its bits by integer arithmetic
   written here, independently of the reader. Random data come from seed
   20261210; STRESS=1 repeats the random cases with more shapes. Files go
   to out/hdf4_reference_agreement_*.hdf. */

#ifndef MAT_DOUBLE
#error "build with -DMAT_DOUBLE: the comparison is bit for bit in double"
#endif

#define SEED 20261210

static int stress_rounds(void) { return getenv("STRESS") ? 20 : 3; }

static uint64_t double_bits(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    return b;
}

static double bits_double(uint64_t b) {
    double x;
    memcpy(&x, &b, sizeof x);
    return x;
}

/* float32 bits to float64 bits by moving the fields: subnormals are
   normalized by shifting the fraction until its leading bit reaches the
   implicit position. */
static uint64_t float32_to_double_bits(uint32_t b) {
    uint64_t sign = (uint64_t)(b >> 31) << 63;
    uint32_t exponent = (b >> 23) & 0xFF, fraction = b & 0x7FFFFF;
    if (exponent == 0xFF) return sign | ((uint64_t)0x7FF << 52) | ((uint64_t)fraction << 29);
    if (exponent == 0) {
        if (fraction == 0) return sign;
        int e = -126;
        while (!(fraction & 0x800000)) { fraction <<= 1; e--; }
        fraction &= 0x7FFFFF;
        return sign | ((uint64_t)(e + 1023) << 52) | ((uint64_t)fraction << 29);
    }
    return sign | ((uint64_t)(exponent - 127 + 1023) << 52) | ((uint64_t)fraction << 29);
}

/* The double value of element i of a buffer of native values of a
   library number type. Copied out with memcpy, since a field of a packed
   vdata record need not be aligned. */
static double native_value(int32 nt, const void *buffer, size_t i) {
    const char *p = (const char*)buffer;
    switch (nt & 0xFFF) {
        case DFNT_CHAR8: case DFNT_UCHAR8: case DFNT_UINT8: { uint8_t v; memcpy(&v, p + i, 1); return v; }
        case DFNT_INT8: { int8_t v; memcpy(&v, p + i, 1); return v; }
        case DFNT_INT16: { int16_t v; memcpy(&v, p + 2 * i, 2); return v; }
        case DFNT_UINT16: { uint16_t v; memcpy(&v, p + 2 * i, 2); return v; }
        case DFNT_INT32: { int32_t v; memcpy(&v, p + 4 * i, 4); return v; }
        case DFNT_UINT32: { uint32_t v; memcpy(&v, p + 4 * i, 4); return v; }
        case DFNT_FLOAT32: {
            uint32_t b;
            memcpy(&b, p + 4 * i, 4);
            return bits_double(float32_to_double_bits(b));
        }
        case DFNT_FLOAT64: { double v; memcpy(&v, p + 8 * i, 8); return v; }
    }
    assert(0);
    return 0;
}

static int native_width(int32 nt) { return DFKNTsize(nt | DFNT_NATIVE); }

/* Random values of a number type: the extremes, zero and one often, the
   whole bit range otherwise. A float NaN is made quiet, since converting
   a signalling NaN sets its quiet bit and the comparison is by bits. */
static void random_values(Rng *rng, int32 nt, void *buffer, size_t n) {
    int width = native_width(nt);
    for (size_t i = 0; i < n; i++) {
        uint64_t bits = rng_u64(rng);
        int pick = (int)rng_below(rng, 10);
        unsigned char *p = (unsigned char*)buffer + i * (size_t)width;
        switch (nt & 0xFFF) {
            case DFNT_FLOAT32: {
                uint32_t b = (uint32_t)bits;
                if (pick == 0) b &= 0x807FFFFFu;
                if (pick == 1) b = 0x80000000u;
                if (pick == 2) b = 0x7F800000u | (b & 0x80000000u);
                if (((b >> 23) & 0xFF) == 0xFF && (b & 0x7FFFFF)) b |= 0x400000u;
                memcpy(p, &b, 4);
                break;
            }
            case DFNT_FLOAT64: {
                if (pick == 0) bits &= 0x800FFFFFFFFFFFFFull;
                if (pick == 1) bits = 0;
                if (((bits >> 52) & 0x7FF) == 0x7FF && (bits & 0xFFFFFFFFFFFFFull)) bits |= 1ull << 51;
                memcpy(p, &bits, 8);
                break;
            }
            default:
                if (pick == 0) bits = 0;
                if (pick == 1) bits = ~(uint64_t)0;
                if (pick == 2) bits = (uint64_t)1 << (8 * width - 1);
                if (pick == 3) bits = ((uint64_t)1 << (8 * width - 1)) - 1;
                memcpy(p, &bits, (size_t)width);
        }
    }
}

static const int32 all_types[] = { DFNT_CHAR8, DFNT_UCHAR8, DFNT_INT8, DFNT_UINT8, DFNT_INT16, DFNT_UINT16,
                                   DFNT_INT32, DFNT_UINT32, DFNT_FLOAT32, DFNT_FLOAT64 };
#define N_TYPES ((int)(sizeof all_types / sizeof all_types[0]))

static void compare_attributes(int32 id, int32 n_attributes, const Hdf4Attribute *ours, int n_ours, const char *where) {
    CHECK(n_attributes == n_ours, "%s: %d attributes, library %d", where, n_ours, (int)n_attributes);
    if (n_attributes != n_ours) return;
    for (int a = 0; a < n_ours; a++) {
        char name[H4_MAX_NC_NAME];
        int32 nt, count;
        SDattrinfo(id, a, name, &nt, &count);
        CHECK(strcmp(name, ours[a].name) == 0, "%s: attribute %d named %s, library %s", where, a, ours[a].name, name);
        CHECK((nt & 0xFFF) == ours[a].number_type, "%s/%s: number type %d, library %d", where, name, ours[a].number_type, (int)nt);
        /* The library writes a uchar8 attribute with one value per record
           but reads it back as character data, whose count is the values
           per record, 1: it reports the first value only. The et_al. reader
           reads every value, so the library's values are compared with
           the first of ours. */
        int library_truncates = (nt & 0xFFF) == DFNT_UCHAR8 && count == 1 && ours[a].count > 1;
        CHECK(count == ours[a].count || library_truncates, "%s/%s: count %d, library %d", where, name, ours[a].count, (int)count);
        if (count != ours[a].count && !library_truncates) continue;
        void *values = malloc((size_t)ours[a].count * 8 + 1);
        SDreadattr(id, a, values);
        if (ours[a].text) {
            CHECK(memcmp(values, ours[a].text, (size_t)count) == 0, "%s/%s: text differs", where, name);
        } else {
            for (int i = 0; i < count; i++)
                CHECK(double_bits(native_value(nt, values, (size_t)i)) == double_bits(ours[a].values[i]),
                      "%s/%s[%d]: %.17g, library %.17g", where, name, i, ours[a].values[i], native_value(nt, values, (size_t)i));
        }
        free(values);
    }
}

/* Every SDS and attribute of path, through the library and through
   the et_al. reader. Returns the number of SDSs compared. */
static int compare_sds_file(const char *path) {
    int32 sd = SDstart(path, DFACC_READ);
    assert(sd != FAIL);
    int32 n_datasets, n_global;
    SDfileinfo(sd, &n_datasets, &n_global);
    Hdf4File f = hdf4_open(path);
    CHECK(f.n_sds == n_datasets, "%s: %d SDSs, library %d", path, f.n_sds, (int)n_datasets);
    compare_attributes(sd, n_global, f.attributes, f.n_attributes, path);

    for (int i = 0; i < n_datasets && i < f.n_sds; i++) {
        int32 id = SDselect(sd, i);
        char name[H4_MAX_NC_NAME];
        int32 rank, dims[H4_MAX_VAR_DIMS], nt, n_attributes;
        SDgetinfo(id, name, &rank, dims, &nt, &n_attributes);
        const Hdf4Sds *s = &f.sds[i];
        CHECK(strcmp(name, s->name) == 0, "%s: SDS %d named %s, library %s", path, i, s->name, name);
        CHECK(rank == s->rank, "%s/%s: rank %d, library %d", path, name, s->rank, (int)rank);
        CHECK((nt & 0xFFF) == s->number_type, "%s/%s: number type %d, library %d", path, name, s->number_type, (int)nt);
        CHECK(SDiscoordvar(id) == s->is_coordinate, "%s/%s: coordinate flag %d, library %d", path, name, s->is_coordinate, SDiscoordvar(id));
        compare_attributes(id, n_attributes, s->attributes, s->n_attributes, name);
        size_t total = 1;
        int same_shape = rank == s->rank;
        for (int k = 0; k < rank && same_shape; k++) {
            same_shape = dims[k] == s->shape[k];
            total *= (size_t)dims[k];
        }
        CHECK(same_shape, "%s/%s: shape differs from the library's", path, name);
        if (!same_shape) { SDendaccess(id); continue; }

        void *expected = malloc(total * 8 + 1);
        int32 start[H4_MAX_VAR_DIMS] = { 0 };
        if (total > 0) {
            int status = SDreaddata(id, start, NULL, dims, expected);
            CHECK(status != FAIL, "%s/%s: library read failed", path, name);
        }
        Tensor t = tensor_read_hdf4_sds(&f, i);
        size_t mismatches = 0, first = 0;
        for (size_t e = 0; e < total; e++)
            if (double_bits(t.d[e]) != double_bits(native_value(nt, expected, e))) {
                if (!mismatches) first = e;
                mismatches++;
            }
        CHECK(mismatches == 0, "%s/%s: %zu of %zu values differ, first at %zu: %.17g, library %.17g", path, name,
              mismatches, total, first, (double)t.d[first], native_value(nt, expected, first));
        tensor_free(t);
        free(expected);
        SDendaccess(id);
    }
    hdf4_close(&f);
    SDend(sd);
    return (int)n_datasets;
}

static int32 create_sds(int32 sd, const char *name, int32 nt, int rank, const int32 *dims) {
    int32 id = SDcreate(sd, name, nt, rank, (int32*)dims);
    assert(id != FAIL);
    return id;
}

static void write_all(int32 id, int rank, const int32 *dims, const void *values) {
    int32 start[H4_MAX_VAR_DIMS] = { 0 };
    int status = SDwritedata(id, start, NULL, (int32*)dims, (void*)values);
    assert(status != FAIL);
    (void)status;
    (void)rank;
}

static size_t product(int rank, const int32 *dims) {
    size_t n = 1;
    for (int k = 0; k < rank; k++) n *= (size_t)dims[k];
    return n;
}

static void random_shape(Rng *rng, int rank, int32 *dims) {
    for (int k = 0; k < rank; k++) dims[k] = 1 + (int32)rng_below(rng, 7);
}

/* One SDS per number type and rank 1 to 4, each with an attribute of its
   own type, a text attribute and an empty-text check on the file. */
static void library_written_types(Rng *rng, int round) {
    char path[128];
    snprintf(path, sizeof path, "out/hdf4_reference_agreement_types_%d.hdf", round);
    int32 sd = SDstart(path, DFACC_CREATE);
    char text[] = "global text attribute";
    SDsetattr(sd, "title", DFNT_CHAR8, (int32)strlen(text), text);
    double global_values[3] = { 1.5, -2.25, 1e300 };
    SDsetattr(sd, "constants", DFNT_FLOAT64, 3, global_values);
    for (int t = 0; t < N_TYPES; t++) {
        for (int rank = 1; rank <= 4; rank++) {
            int32 dims[4];
            random_shape(rng, rank, dims);
            char name[64];
            snprintf(name, sizeof name, "type%d_rank%d", (int)all_types[t], rank);
            int32 id = create_sds(sd, name, all_types[t], rank, dims);
            size_t n = product(rank, dims);
            void *values = malloc(n * 8);
            random_values(rng, all_types[t], values, n);
            write_all(id, rank, dims, values);
            unsigned char attribute[5 * 8];
            int32 count = 1 + (int32)rng_below(rng, 5);
            random_values(rng, all_types[t], attribute, (size_t)count);
            SDsetattr(id, "values", all_types[t], count, attribute);
            SDsetattr(id, "units", DFNT_CHAR8, 6, "metres");
            free(values);
            SDendaccess(id);
        }
    }
    SDend(sd);
    printf("  types round %d: %d SDSs compared\n", round, compare_sds_file(path));
}

/* Every storage layout, for three number types and a rank-3 shape whose
   chunks do not divide it evenly. */
static void library_written_layouts(Rng *rng) {
    const char *path = "out/hdf4_reference_agreement_layouts.hdf";
    int32 sd = SDstart(path, DFACC_CREATE);
    int32 layout_types[] = { DFNT_INT16, DFNT_FLOAT64, DFNT_UINT8, DFNT_FLOAT32 };
    for (int t = 0; t < 4; t++) {
        int32 nt = layout_types[t];
        int32 dims[3] = { 13, 7, 5 };
        size_t n = product(3, dims);
        int width = native_width(nt);
        void *values = malloc(n * (size_t)width);
        random_values(rng, nt, values, n);
        /* runs of equal values, so run-length coding has runs to find */
        void *runs = malloc(n * (size_t)width);
        for (size_t i = 0; i < n; i++) memcpy((char*)runs + i * (size_t)width, (char*)values + (i / 9) * (size_t)width, (size_t)width);
        char name[64];
        int32 id;

        snprintf(name, sizeof name, "contiguous_%d", (int)nt);
        id = create_sds(sd, name, nt, 3, dims);
        write_all(id, 3, dims, values);
        SDendaccess(id);

        for (int level = 1; level <= 9; level += 4) {
            snprintf(name, sizeof name, "deflate%d_%d", level, (int)nt);
            id = create_sds(sd, name, nt, 3, dims);
            comp_info c;
            memset(&c, 0, sizeof c);
            c.deflate.level = level;
            SDsetcompress(id, COMP_CODE_DEFLATE, &c);
            write_all(id, 3, dims, level == 5 ? runs : values);
            SDendaccess(id);
        }

        snprintf(name, sizeof name, "rle_%d", (int)nt);
        id = create_sds(sd, name, nt, 3, dims);
        {
            comp_info c;
            memset(&c, 0, sizeof c);
            SDsetcompress(id, COMP_CODE_RLE, &c);
        }
        write_all(id, 3, dims, runs);
        SDendaccess(id);

        snprintf(name, sizeof name, "chunked_%d", (int)nt);
        id = create_sds(sd, name, nt, 3, dims);
        {
            HDF_CHUNK_DEF def;
            memset(&def, 0, sizeof def);
            def.chunk_lengths[0] = 4; def.chunk_lengths[1] = 3; def.chunk_lengths[2] = 2;
            SDsetchunk(id, def, HDF_CHUNK);
        }
        write_all(id, 3, dims, values);
        SDendaccess(id);

        snprintf(name, sizeof name, "chunked_deflate_%d", (int)nt);
        id = create_sds(sd, name, nt, 3, dims);
        {
            HDF_CHUNK_DEF def;
            memset(&def, 0, sizeof def);
            def.comp.chunk_lengths[0] = 5; def.comp.chunk_lengths[1] = 7; def.comp.chunk_lengths[2] = 1;
            def.comp.comp_type = COMP_CODE_DEFLATE;
            def.comp.cinfo.deflate.level = 6;
            SDsetchunk(id, def, HDF_CHUNK | HDF_COMP);
        }
        write_all(id, 3, dims, values);
        SDendaccess(id);

        /* a fill value set before chunking, then one slab of 4 x 3 x 2
           written at (4, 3, 2): the other chunks are never written */
        snprintf(name, sizeof name, "chunked_partial_%d", (int)nt);
        id = create_sds(sd, name, nt, 3, dims);
        {
            unsigned char fill[8];
            random_values(rng, nt, fill, 1);
            SDsetfillvalue(id, fill);
            HDF_CHUNK_DEF def;
            memset(&def, 0, sizeof def);
            def.chunk_lengths[0] = 4; def.chunk_lengths[1] = 3; def.chunk_lengths[2] = 2;
            SDsetchunk(id, def, HDF_CHUNK);
            int32 start[3] = { 4, 3, 2 }, edges[3] = { 4, 3, 2 };
            SDwritedata(id, start, NULL, edges, values);
        }
        SDendaccess(id);

        /* one slab of a contiguous SDS; the rest is the fill value */
        snprintf(name, sizeof name, "contiguous_partial_%d", (int)nt);
        id = create_sds(sd, name, nt, 3, dims);
        {
            unsigned char fill[8];
            random_values(rng, nt, fill, 1);
            SDsetfillvalue(id, fill);
            int32 start[3] = { 0, 0, 0 }, edges[3] = { 6, 7, 5 };
            SDwritedata(id, start, NULL, edges, values);
        }
        SDendaccess(id);

        snprintf(name, sizeof name, "unwritten_fill_%d", (int)nt);
        id = create_sds(sd, name, nt, 3, dims);
        {
            unsigned char fill[8];
            random_values(rng, nt, fill, 1);
            SDsetfillvalue(id, fill);
        }
        SDendaccess(id);

        snprintf(name, sizeof name, "unwritten_default_%d", (int)nt);
        id = create_sds(sd, name, nt, 3, dims);
        SDendaccess(id);

        /* an unlimited first dimension grown by three appends of 2, 5 and
           1 records, stored in linked blocks */
        snprintf(name, sizeof name, "unlimited_%d", (int)nt);
        {
            int32 udims[3] = { SD_UNLIMITED, 7, 5 };
            id = create_sds(sd, name, nt, 3, udims);
            int32 counts[3] = { 2, 5, 1 }, at = 0;
            for (int a = 0; a < 3; a++) {
                int32 start[3] = { at, 0, 0 }, edges[3] = { counts[a], 7, 5 };
                SDwritedata(id, start, NULL, edges, (char*)values + (size_t)at * 35 * (size_t)width);
                at += counts[a];
            }
            SDendaccess(id);
        }

        /* unlimited and chunked, grown by two appends */
        snprintf(name, sizeof name, "unlimited_chunked_%d", (int)nt);
        {
            int32 udims[2] = { SD_UNLIMITED, 6 };
            id = create_sds(sd, name, nt, 2, udims);
            HDF_CHUNK_DEF def;
            memset(&def, 0, sizeof def);
            def.chunk_lengths[0] = 3; def.chunk_lengths[1] = 4;
            SDsetchunk(id, def, HDF_CHUNK);
            int32 start[2] = { 0, 0 }, edges[2] = { 4, 6 };
            SDwritedata(id, start, NULL, edges, values);
            start[0] = 4; edges[0] = 3;
            SDwritedata(id, start, NULL, edges, (char*)values + 24 * (size_t)width);
            SDendaccess(id);
        }

        free(values);
        free(runs);
    }

    /* little-endian number types */
    int32 little[] = { DFNT_LINT16, DFNT_LUINT32, DFNT_LFLOAT32, DFNT_LFLOAT64 };
    for (int t = 0; t < 4; t++) {
        int32 dims[2] = { 9, 4 };
        void *values = malloc(36 * 8);
        random_values(rng, little[t], values, 36);
        char name[64];
        snprintf(name, sizeof name, "little_endian_%d", (int)(little[t] & 0xFFF));
        int32 id = create_sds(sd, name, little[t], 2, dims);
        write_all(id, 2, dims, values);
        SDendaccess(id);
        free(values);
    }

    /* a named dimension with a scale, which the library stores as a
       coordinate variable named after the dimension */
    {
        int32 dims[2] = { 6, 3 };
        int32 id = create_sds(sd, "with_scale", DFNT_FLOAT32, 2, dims);
        float values[18];
        for (int i = 0; i < 18; i++) values[i] = (float)i * 0.5f;
        write_all(id, 2, dims, values);
        int32 dim = SDgetdimid(id, 0);
        SDsetdimname(dim, "time");
        int32 scale[6] = { 2000, 2001, 2002, 2003, 2004, 2005 };
        SDsetdimscale(dim, 6, DFNT_INT32, scale);
        SDendaccess(id);
    }
    SDend(sd);
    printf("  layouts: %d SDSs compared\n", compare_sds_file(path));
}

/* A vdata of fields of every number type, order 1 and 3, and a character
   field of order 10, written in three calls so the records span linked
   blocks, once fully interlaced and once not. */
static void library_written_vdata(Rng *rng) {
    const char *path = "out/hdf4_reference_agreement_vdata.hdf";
    int32 file = Hopen(path, DFACC_CREATE, 0);
    Vstart(file);
    int32 numeric_types[] = { DFNT_INT8, DFNT_UINT8, DFNT_INT16, DFNT_UINT16, DFNT_INT32, DFNT_UINT32,
                              DFNT_FLOAT32, DFNT_FLOAT64, DFNT_LINT16, DFNT_LFLOAT64 };
    int n_numeric = 10;
    char field_list[1024] = "";
    int32 orders[11];
    int32 types[11];
    char names[11][32];
    for (int j = 0; j < n_numeric; j++) {
        types[j] = numeric_types[j];
        orders[j] = j % 3 == 0 ? 3 : 1;
        snprintf(names[j], sizeof names[j], "field%d", j);
    }
    types[n_numeric] = DFNT_CHAR8;
    orders[n_numeric] = 10;
    snprintf(names[n_numeric], sizeof names[n_numeric], "label");
    int n_fields = n_numeric + 1;
    size_t record = 0;
    for (int j = 0; j < n_fields; j++) {
        if (j) strcat(field_list, ",");
        strcat(field_list, names[j]);
        record += (size_t)native_width(types[j]) * (size_t)orders[j];
    }

    int32 interlaces[2] = { FULL_INTERLACE, NO_INTERLACE };
    int32 n_records = 0;
    unsigned char *expected[2];
    for (int v = 0; v < 2; v++) {
        int32 vd = VSattach(file, -1, "w");
        char vdata_name[32];
        snprintf(vdata_name, sizeof vdata_name, "table_interlace%d", (int)interlaces[v]);
        VSsetname(vd, vdata_name);
        VSsetclass(vd, v ? "observations" : "");
        for (int j = 0; j < n_fields; j++) VSfdefine(vd, names[j], types[j], orders[j]);
        VSsetfields(vd, field_list);
        VSsetinterlace(vd, interlaces[v]);
        /* The library writes a non-interlaced vdata in one call only. */
        int32 counts[3] = { 4, 9, 2 };
        int n_calls = interlaces[v] == FULL_INTERLACE ? 3 : 1;
        if (n_calls == 1) counts[0] = 15;
        n_records = 15;
        expected[v] = (unsigned char*)malloc(record * (size_t)n_records);
        size_t at = 0;
        for (int c = 0; c < n_calls; c++) {
            unsigned char *chunk = expected[v] + at * record;
            for (int32 i = 0; i < counts[c]; i++) {
                unsigned char *p = chunk + (size_t)i * record;
                for (int j = 0; j < n_fields; j++) {
                    int width = native_width(types[j]);
                    if (types[j] == DFNT_CHAR8) {
                        int len = (int)rng_below(rng, 11);
                        memset(p, 0, 10);
                        for (int k = 0; k < len; k++) p[k] = (unsigned char)('a' + rng_below(rng, 26));
                    } else {
                        random_values(rng, types[j], p, (size_t)orders[j]);
                    }
                    p += (size_t)width * (size_t)orders[j];
                }
            }
            VSwrite(vd, chunk, counts[c], FULL_INTERLACE);
            at += (size_t)counts[c];
        }
        VSdetach(vd);
    }
    int32 empty = VSattach(file, -1, "w");
    VSsetname(empty, "empty_table");
    VSfdefine(empty, "x", DFNT_FLOAT64, 1);
    VSsetfields(empty, "x");
    VSdetach(empty);
    Vend(file);
    Hclose(file);

    Hdf4File f = hdf4_open(path);
    CHECK(f.n_vdata == 3, "vdata: %d vdatas listed, 3 written", f.n_vdata);
    for (int v = 0; v < 2; v++) {
        char vdata_name[32];
        snprintf(vdata_name, sizeof vdata_name, "table_interlace%d", (int)interlaces[v]);
        int index = hdf4_find_vdata(&f, vdata_name);
        CHECK(index >= 0, "vdata %s not found", vdata_name);
        if (index < 0) continue;
        CHECK(strcmp(f.vdata[index].class_name, v ? "observations" : "") == 0, "vdata %s: class %s", vdata_name, f.vdata[index].class_name);

        /* the library's own read of the records, against what was written */
        int32 file_again = Hopen(path, DFACC_READ, 0);
        Vstart(file_again);
        int32 ref = VSfind(file_again, vdata_name);
        int32 vd = VSattach(file_again, ref, "r");
        VSsetfields(vd, field_list);
        unsigned char *library = (unsigned char*)malloc(record * (size_t)n_records);
        int32 got = VSread(vd, library, n_records, FULL_INTERLACE);
        CHECK(got == n_records && memcmp(library, expected[v], record * (size_t)n_records) == 0,
              "vdata %s: the library does not read back what it wrote", vdata_name);
        VSdetach(vd);
        Vend(file_again);
        Hclose(file_again);

        DataFrame df = df_read_hdf4_vdata(&f, index);
        CHECK(df.r == n_records, "vdata %s: %d rows, %d records", vdata_name, df.r, (int)n_records);
        int expected_columns = 0;
        for (int j = 0; j < n_fields; j++) expected_columns += types[j] == DFNT_CHAR8 ? 1 : orders[j];
        CHECK(df.n_cols == expected_columns, "vdata %s: %d columns, expected %d", vdata_name, df.n_cols, expected_columns);
        size_t offset = 0;
        int column = 0;
        for (int j = 0; j < n_fields && df.n_cols == expected_columns; j++) {
            int width = native_width(types[j]);
            if (types[j] == DFNT_CHAR8) {
                char **values = df_col_string(&df, names[j]);
                for (int i = 0; i < n_records; i++) {
                    char want[11] = { 0 };
                    memcpy(want, library + (size_t)i * record + offset, 10);
                    CHECK(strcmp(values[i], want) == 0, "vdata %s/%s[%d]: \"%s\", library \"%s\"", vdata_name, names[j], i, values[i], want);
                }
                column++;
            } else {
                for (int e = 0; e < orders[j]; e++) {
                    const ColumnMeta *meta = &df.columns[column];
                    char want_name[400];
                    if (orders[j] == 1) snprintf(want_name, sizeof want_name, "%s", names[j]);
                    else snprintf(want_name, sizeof want_name, "%s_%d", names[j], e);
                    CHECK(strcmp(meta->name, want_name) == 0, "vdata %s: column %s, expected %s", vdata_name, meta->name, want_name);
                    for (int i = 0; i < n_records; i++) {
                        const unsigned char *p = library + (size_t)i * record + offset + (size_t)e * (size_t)width;
                        double want = native_value(types[j], p, 0);
                        double have = AT(df.numeric, i, meta->index);
                        CHECK(double_bits(have) == double_bits(want), "vdata %s/%s[%d]: %.17g, library %.17g", vdata_name, want_name, i, have, want);
                    }
                    column++;
                }
            }
            offset += (size_t)width * (size_t)orders[j];
        }
        df_free(&df);
        free(library);
        free(expected[v]);
    }
    int index = hdf4_find_vdata(&f, "empty_table");
    CHECK(index >= 0 && f.vdata[index].n_records == 0, "empty vdata not listed with 0 records");
    if (index >= 0) {
        DataFrame df = df_read_hdf4_vdata(&f, index);
        CHECK(df.r == 0 && df.n_cols == 1, "empty vdata: %d rows, %d columns", df.r, df.n_cols);
        df_free(&df);
    }
    hdf4_close(&f);
    printf("  vdata: 3 vdatas compared\n");
}

/* Files written by the et_al. writer: SDSs of rank 1 to 4, one taken through a
   transposed view so it is not contiguous, plain and deflated, and a
   vdata with numeric columns, a string column and row names. */
static void ours_read_by_library(Rng *rng, int round) {
    char path[128];
    snprintf(path, sizeof path, "out/hdf4_reference_agreement_ours_%d.hdf", round);
    Hdf4Writer w = hdf4_writer_create(path);
    Tensor written[8];
    for (int i = 0; i < 8; i++) {
        int rank = 1 + i % 4;
        int shape[4];
        for (int k = 0; k < rank; k++) shape[k] = 1 + (int)rng_below(rng, 9);
        written[i] = tensor_new(rank, shape);
        size_t n = 1;
        for (int k = 0; k < rank; k++) n *= (size_t)shape[k];
        for (size_t e = 0; e < n; e++) written[i].d[e] = (mreal)(rng_uniform(rng) * 2e6 - 1e6);
        if (i == 0) written[i].d[0] = (mreal)0x1p-1070;
        char name[32];
        snprintf(name, sizeof name, "array%d", i);
        hdf4_write_sds(&w, name, written[i], i % 2);
    }
    Mat m = mat_new(5, 3);
    for (int i = 0; i < 15; i++) m.d[i] = (mreal)i - 7.5;
    Mat transposed = mat_T(m);
    hdf4_write_sds(&w, "transposed", mat_as_tensor(transposed), 0);

    DataFrame df = df_new(4);
    Mat x = mat_lit(4, 1, 1.0, -2.5, 3e10, 0.0);
    df_add_numeric_col(&df, "x", x);
    const char *labels[4] = { "alpha", "", "a much longer label", "z" };
    df_add_string_col(&df, "label", labels);
    Mat y = mat_lit(4, 1, 7.0, 8.0, 9.0, 10.0);
    df_add_numeric_col(&df, "y", y);
    const char *rows[4] = { "r1", "r2", "r3", "r4" };
    df_set_row_names(&df, rows);
    hdf4_write_vdata(&w, "frame", &df);
    hdf4_writer_close(&w);

    int32 sd = SDstart(path, DFACC_READ);
    CHECK(sd != FAIL, "%s: the library cannot open it", path);
    int32 n_datasets, n_global;
    SDfileinfo(sd, &n_datasets, &n_global);
    CHECK(n_datasets == 9 && n_global == 0, "%s: library sees %d SDSs and %d attributes", path, (int)n_datasets, (int)n_global);
    for (int i = 0; i < 9 && i < n_datasets; i++) {
        Tensor want = i < 8 ? written[i] : mat_as_tensor(transposed);
        int32 id = SDselect(sd, i);
        char name[H4_MAX_NC_NAME];
        int32 rank, dims[H4_MAX_VAR_DIMS], nt, n_attributes;
        SDgetinfo(id, name, &rank, dims, &nt, &n_attributes);
        CHECK(nt == DFNT_FLOAT64 && rank == want.ndim, "%s SDS %d: number type %d, rank %d", path, i, (int)nt, (int)rank);
        size_t n = 1;
        for (int k = 0; k < rank; k++) {
            CHECK(dims[k] == want.shape[k], "%s SDS %d: dimension %d is %d, written %d", path, i, k, (int)dims[k], want.shape[k]);
            n *= (size_t)dims[k];
        }
        double *values = (double*)malloc(n * sizeof(double));
        int32 start[H4_MAX_VAR_DIMS] = { 0 };
        int status = SDreaddata(id, start, NULL, dims, values);
        CHECK(status != FAIL, "%s SDS %d: library read failed", path, i);
        int index[4] = { 0 };
        size_t mismatches = 0;
        for (size_t e = 0; e < n; e++) {
            size_t at = 0;
            for (int k = 0; k < want.ndim; k++) at += (size_t)index[k] * (size_t)want.stride[k];
            if (double_bits(values[e]) != double_bits(want.d[at])) mismatches++;
            for (int k = want.ndim - 1; k >= 0 && ++index[k] == want.shape[k]; k--) index[k] = 0;
        }
        CHECK(mismatches == 0, "%s SDS %d: %zu of %zu values differ", path, i, mismatches, n);
        free(values);
        SDendaccess(id);
    }
    SDend(sd);

    int32 file = Hopen(path, DFACC_READ, 0);
    Vstart(file);
    int32 ref = VSfind(file, "frame");
    CHECK(ref > 0, "%s: library does not find the vdata", path);
    int32 vd = VSattach(file, ref, "r");
    int32 n_records;
    char fields[256];
    VSinquire(vd, &n_records, NULL, fields, NULL, NULL);
    CHECK(n_records == 4 && strcmp(fields, "x,label,y,__row_names__") == 0, "%s vdata: %d records, fields %s", path, (int)n_records, fields);
    VSsetfields(vd, "x,label,y,__row_names__");
    unsigned char buffer[4 * (8 + 19 + 8 + 2)];
    VSread(vd, buffer, 4, FULL_INTERLACE);
    for (int i = 0; i < 4; i++) {
        const unsigned char *p = buffer + (size_t)i * 37;
        double xv, yv;
        memcpy(&xv, p, 8);
        memcpy(&yv, p + 27, 8);
        char label[20] = { 0 }, row[3] = { 0 };
        memcpy(label, p + 8, 19);
        memcpy(row, p + 35, 2);
        CHECK(xv == x.d[i] && yv == y.d[i] && strcmp(label, labels[i]) == 0 && strcmp(row, rows[i]) == 0,
              "%s vdata record %d: %g %s %g %s", path, i, xv, label, yv, row);
    }
    VSdetach(vd);
    Vend(file);
    Hclose(file);

    for (int i = 0; i < 8; i++) tensor_free(written[i]);
    mat_free(m); mat_free(transposed); mat_free(x); mat_free(y);
    df_free(&df);
    printf("  ours round %d: 9 SDSs and 1 vdata read by the library\n", round);
}

int main(void) {
    check_banner("hdf4 reference agreement");
    Rng rng = rng_new(SEED, 0);
    for (int round = 0; round < stress_rounds(); round++) library_written_types(&rng, round);
    library_written_layouts(&rng);
    library_written_vdata(&rng);
    for (int round = 0; round < stress_rounds(); round++) ours_read_by_library(&rng, round);
    return check_report();
}

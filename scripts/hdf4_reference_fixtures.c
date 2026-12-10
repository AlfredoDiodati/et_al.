#include "mfhdf.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

/* Writes, at the path given as its argument, an HDF4 file made with the
   HDF4 library of The HDF Group, which the et_al. HDF4 reader is tested on
   without the library. Every value is a function of its flat index i
   whose result is exact in binary, so the test can recompute it and
   compare bit for bit. The SDSs, in order:

   - contiguous_int16: 6 x 5 int16, (i * 37) % 251 - 125.
   - deflate_float32: 4 x 3 x 2 float32, i * 0.25 - 3, deflate level 6.
   - rle_uint8: 50 uint8, (i / 7) % 251, run-length coded.
   - chunked_float32: 9 x 7 float32 in chunks of 4 x 3 with deflate, fill
     value -1, rows 0 to 4 written as i * 0.5 - 10 and the rest never
     written.
   - unlimited_int16: unlimited x 4 int16, (i * 37) % 251 - 125, written
     as 3 rows and then 2 rows.
   - unwritten_uint16: 3 x 3 uint16 never written, so every value is the
     default fill 32769.
   - little_endian_int16: 5 int16 stored little-endian, (i * 37) % 251 - 125.
   - int32_values: 4 int32, i * 100003 - 5000000.
   - float64_values: 3 float64, i * 0.125 - 0.5 + i * 2^-40, which a float32
     cannot hold.
   - nbit_int16: 4 int16 with n-bit coding, which the reader refuses.

   contiguous_int16 carries scale_factor (float64, 0.01), valid_range
   (int16, -125 and 125) and units ("kelvin"); the file carries title
   ("et_al. HDF4 fixtures"). Dimension 0 of contiguous_int16 is named
   "row" and has the scale 10, 20, ..., 60, which the library stores as a
   coordinate variable named row, numbered right after contiguous_int16.

   Two vdatas: "stations", fully interlaced, written in two calls of 3
   and 2 records, fields id (int16, 100 + i), position (float32 order 2,
   i * 1.5 and -i * 0.5) and name (char8 order 8, "station" followed by
   the digit i, filling the field with no terminating NUL); and
   "readings", not interlaced, 4 records, fields flag (uint8, i % 2) and
   level (int16, i * 1000 - 1500). */

static double int16_pattern(int i) { return (double)((i * 37) % 251 - 125); }

int main(int argc, char **argv) {
    assert(argc == 2);
    const char *path = argv[1];
    int32 sd = SDstart(path, DFACC_CREATE);
    assert(sd != FAIL);
    const char *title = "et_al. HDF4 fixtures";
    SDsetattr(sd, "title", DFNT_CHAR8, (int32)strlen(title), title);

    {
        int32 dims[2] = { 6, 5 };
        int32 id = SDcreate(sd, "contiguous_int16", DFNT_INT16, 2, dims);
        int16 values[30];
        for (int i = 0; i < 30; i++) values[i] = (int16)int16_pattern(i);
        int32 start[2] = { 0, 0 };
        SDwritedata(id, start, NULL, dims, values);
        float64 scale = 0.01;
        SDsetattr(id, "scale_factor", DFNT_FLOAT64, 1, &scale);
        int16 range[2] = { -125, 125 };
        SDsetattr(id, "valid_range", DFNT_INT16, 2, range);
        SDsetattr(id, "units", DFNT_CHAR8, 6, "kelvin");
        int32 dim = SDgetdimid(id, 0);
        SDsetdimname(dim, "row");
        int32 scale_values[6] = { 10, 20, 30, 40, 50, 60 };
        SDsetdimscale(dim, 6, DFNT_INT32, scale_values);
        SDendaccess(id);
    }
    {
        int32 dims[3] = { 4, 3, 2 };
        int32 id = SDcreate(sd, "deflate_float32", DFNT_FLOAT32, 3, dims);
        comp_info c;
        memset(&c, 0, sizeof c);
        c.deflate.level = 6;
        SDsetcompress(id, COMP_CODE_DEFLATE, &c);
        float32 values[24];
        for (int i = 0; i < 24; i++) values[i] = (float32)(i * 0.25 - 3);
        int32 start[3] = { 0, 0, 0 };
        SDwritedata(id, start, NULL, dims, values);
        SDendaccess(id);
    }
    {
        int32 dims[1] = { 50 };
        int32 id = SDcreate(sd, "rle_uint8", DFNT_UINT8, 1, dims);
        comp_info c;
        memset(&c, 0, sizeof c);
        SDsetcompress(id, COMP_CODE_RLE, &c);
        uint8 values[50];
        for (int i = 0; i < 50; i++) values[i] = (uint8)((i / 7) % 251);
        int32 start[1] = { 0 };
        SDwritedata(id, start, NULL, dims, values);
        SDendaccess(id);
    }
    {
        int32 dims[2] = { 9, 7 };
        int32 id = SDcreate(sd, "chunked_float32", DFNT_FLOAT32, 2, dims);
        float32 fill = -1;
        SDsetfillvalue(id, &fill);
        HDF_CHUNK_DEF def;
        memset(&def, 0, sizeof def);
        def.comp.chunk_lengths[0] = 4;
        def.comp.chunk_lengths[1] = 3;
        def.comp.comp_type = COMP_CODE_DEFLATE;
        def.comp.cinfo.deflate.level = 6;
        SDsetchunk(id, def, HDF_CHUNK | HDF_COMP);
        float32 values[35];
        for (int i = 0; i < 35; i++) values[i] = (float32)(i * 0.5 - 10);
        int32 start[2] = { 0, 0 }, edges[2] = { 5, 7 };
        SDwritedata(id, start, NULL, edges, values);
        SDendaccess(id);
    }
    {
        int32 dims[2] = { SD_UNLIMITED, 4 };
        int32 id = SDcreate(sd, "unlimited_int16", DFNT_INT16, 2, dims);
        int16 values[20];
        for (int i = 0; i < 20; i++) values[i] = (int16)int16_pattern(i);
        int32 start[2] = { 0, 0 }, edges[2] = { 3, 4 };
        SDwritedata(id, start, NULL, edges, values);
        start[0] = 3;
        edges[0] = 2;
        SDwritedata(id, start, NULL, edges, values + 12);
        SDendaccess(id);
    }
    {
        int32 dims[2] = { 3, 3 };
        int32 id = SDcreate(sd, "unwritten_uint16", DFNT_UINT16, 2, dims);
        SDendaccess(id);
    }
    {
        int32 dims[1] = { 5 };
        int32 id = SDcreate(sd, "little_endian_int16", DFNT_LINT16, 1, dims);
        int16 values[5];
        for (int i = 0; i < 5; i++) values[i] = (int16)int16_pattern(i);
        int32 start[1] = { 0 };
        SDwritedata(id, start, NULL, dims, values);
        SDendaccess(id);
    }
    {
        int32 dims[1] = { 4 };
        int32 id = SDcreate(sd, "int32_values", DFNT_INT32, 1, dims);
        int32 values[4];
        for (int i = 0; i < 4; i++) values[i] = i * 100003 - 5000000;
        int32 start[1] = { 0 };
        SDwritedata(id, start, NULL, dims, values);
        SDendaccess(id);
    }
    {
        int32 dims[1] = { 3 };
        int32 id = SDcreate(sd, "float64_values", DFNT_FLOAT64, 1, dims);
        float64 values[3];
        for (int i = 0; i < 3; i++) values[i] = i * 0.125 - 0.5 + i * 0x1p-40;
        int32 start[1] = { 0 };
        SDwritedata(id, start, NULL, dims, values);
        SDendaccess(id);
    }
    {
        int32 dims[1] = { 4 };
        int32 id = SDcreate(sd, "nbit_int16", DFNT_INT16, 1, dims);
        SDsetnbitdataset(id, 9, 10, 1, 0);
        int16 values[4] = { 1, 2, 3, 4 };
        int32 start[1] = { 0 };
        SDwritedata(id, start, NULL, dims, values);
        SDendaccess(id);
    }
    SDend(sd);

    int32 file = Hopen(path, DFACC_RDWR, 0);
    Vstart(file);
    {
        int32 vd = VSattach(file, -1, "w");
        VSsetname(vd, "stations");
        VSfdefine(vd, "id", DFNT_INT16, 1);
        VSfdefine(vd, "position", DFNT_FLOAT32, 2);
        VSfdefine(vd, "name", DFNT_CHAR8, 8);
        VSsetfields(vd, "id,position,name");
        unsigned char records[5][2 + 8 + 8];
        for (int i = 0; i < 5; i++) {
            int16 id = (int16)(100 + i);
            float32 position[2] = { (float32)(i * 1.5), (float32)(-i * 0.5) };
            /* 8 characters in a field of order 8, so no NUL ends them */
            char name[16];
            snprintf(name, sizeof name, "station%d", i);
            memcpy(records[i], &id, 2);
            memcpy(records[i] + 2, position, 8);
            memcpy(records[i] + 10, name, 8);
        }
        VSwrite(vd, (uint8*)records, 3, FULL_INTERLACE);
        VSwrite(vd, (uint8*)records[3], 2, FULL_INTERLACE);
        VSdetach(vd);
    }
    {
        int32 vd = VSattach(file, -1, "w");
        VSsetname(vd, "readings");
        VSfdefine(vd, "flag", DFNT_UINT8, 1);
        VSfdefine(vd, "level", DFNT_INT16, 1);
        VSsetfields(vd, "flag,level");
        VSsetinterlace(vd, NO_INTERLACE);
        unsigned char records[4][3];
        for (int i = 0; i < 4; i++) {
            uint8 flag = (uint8)(i % 2);
            int16 level = (int16)(i * 1000 - 1500);
            records[i][0] = flag;
            memcpy(records[i] + 1, &level, 2);
        }
        VSwrite(vd, (uint8*)records, 4, FULL_INTERLACE);
        VSdetach(vd);
    }
    Vend(file);
    Hclose(file);
    return 0;
}

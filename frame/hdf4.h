#pragma once
#include "npy.h"
#include "gzip.h"
#include <limits.h>
#include <stdint.h>

/* HDF4 reader and writer for Tensor and DataFrame.

   The record layouts below were written from the source of the HDF4
   library, release 4.4.0, which carries this notice:

   Hierarchical Data Format (HDF) Software Library and Utilities
   Copyright 2006 by The HDF Group.

   NCSA Hierarchical Data Format (HDF) Software Library and Utilities
   Copyright 1988-2006 by the Board of Trustees of the University of Illinois.

   All rights reserved.

   Redistribution and use in source and binary forms, with or without
   modification, are permitted for any purpose (including commercial purposes)
   provided that the following conditions are met:

   1. Redistributions of source code must retain the above copyright notice,
      this list of conditions, and the following disclaimer.

   2. Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions, and the following disclaimer in the documentation
      and/or materials provided with the distribution.

   3. Neither the name of The HDF Group, the name of the University, nor the
      name of any Contributor may be used to endorse or promote products derived
      from this software without specific prior written permission from The HDF
      Group, the University, or the Contributor, respectively.

   DISCLAIMER:
   THIS SOFTWARE IS PROVIDED BY THE HDF GROUP AND THE CONTRIBUTORS "AS IS"
   WITH NO WARRANTY OF ANY KIND, EITHER EXPRESSED OR IMPLIED.  IN NO EVENT
   SHALL THE HDF GROUP OR THE CONTRIBUTORS BE LIABLE FOR ANY DAMAGES SUFFERED
   BY THE USERS ARISING OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF
   THE POSSIBILITY OF SUCH DAMAGE.

   An HDF4 file is a list of data elements, each named by a 16-bit tag
   (what kind of object) and a 16-bit reference number (which one), found
   through blocks of data descriptors that give each element's offset and
   length. All integers in these records are big-endian. Two kinds of
   object are read and written here:

   - a scientific data set (SDS): an n-dimensional array of one number
     type, with named attributes. It is a vgroup of class "Var0.0" inside
     the file's vgroup of class "CDF0.0", holding the data element, its
     number type, its dimension record and one vdata per attribute. It
     becomes a Tensor, or a DataFrame when its rank is 1 or 2.
   - a vdata: a table of records with named, typed fields. It becomes a
     DataFrame with one column per field.

   The data of an SDS may be stored contiguously, in linked blocks (an
   array with an unlimited dimension), compressed, or in chunks, each
   chunk compressed or not. Compression read: none, run-length and
   deflate. N-bit, skipping Huffman, szip and JPEG are refused, as are
   data stored in an external file. */

#define HDF4_NT_UCHAR8 3
#define HDF4_NT_CHAR8 4
#define HDF4_NT_FLOAT32 5
#define HDF4_NT_FLOAT64 6
#define HDF4_NT_INT8 20
#define HDF4_NT_UINT8 21
#define HDF4_NT_INT16 22
#define HDF4_NT_UINT16 23
#define HDF4_NT_INT32 24
#define HDF4_NT_UINT32 25

/* Flag bits of a number type code: the low 12 bits name the type. */
#define _HDF4_NT_NATIVE 0x1000
#define _HDF4_NT_LITTLE_ENDIAN 0x4000
#define _HDF4_NT_MASK 0x0FFF

/* Classes in byte 3 of a number type record. */
#define _HDF4_NT_CLASS_NONE 0
#define _HDF4_NT_CLASS_IEEE 1
#define _HDF4_NT_CLASS_PC 4

#define _HDF4_TAG_NULL 1
#define _HDF4_TAG_LINKED 20
#define _HDF4_TAG_COMPRESSED 40
#define _HDF4_TAG_NT 106
#define _HDF4_TAG_SDD 701
#define _HDF4_TAG_SD 702
#define _HDF4_TAG_NDG 720
#define _HDF4_TAG_NDG_MARKER 721
#define _HDF4_TAG_SDG 700
#define _HDF4_TAG_VH 1962
#define _HDF4_TAG_VS 1963
#define _HDF4_TAG_VG 1965

/* A tag with bit 14 set and bit 15 clear names the special form of the
   element: its descriptor points at a header that says where and how the
   data are stored. */
#define _HDF4_SPECIAL_BIT 0x4000
#define _HDF4_SPECIAL_LINKED 1
#define _HDF4_SPECIAL_EXTERNAL 2
#define _HDF4_SPECIAL_COMPRESSED 3
#define _HDF4_SPECIAL_CHUNKED 5

#define _HDF4_CODER_NONE 0
#define _HDF4_CODER_RLE 1
#define _HDF4_CODER_NBIT 2
#define _HDF4_CODER_SKIPPING_HUFFMAN 3
#define _HDF4_CODER_DEFLATE 4
#define _HDF4_CODER_SZIP 5

#define _HDF4_MAGIC 0x0E031301u
#define _HDF4_DD_SIZE 12
#define _HDF4_BLOCK_HEADER_SIZE 6

/* Vgroup and vdata header version written by the library when no
   attribute is attached to the object, and the highest one it reads. */
#define _HDF4_VSET_VERSION 3
#define _HDF4_VSET_NEW_VERSION 4

/* The library copies a vdata name or class into a buffer of this many
   characters plus one, so a longer one would overflow it. */
#define _HDF4_VDATA_NAME_MAX 64
#define _HDF4_FIELD_NAME_MAX 128

#define _HDF4_FULL_INTERLACE 0
#define _HDF4_NO_INTERLACE 1

#define HDF4_ROW_NAMES_FIELD "__row_names__"

/* One named attribute of an SDS or of the file. A numeric attribute has
   count values, held as doubles, which represent every HDF4 integer and
   float type exactly, and text NULL. A text attribute has count bytes in
   text, followed by a terminating NUL, and values NULL. */
typedef struct {
    char *name;
    int number_type;
    int count;
    double *values;
    char *text;
} Hdf4Attribute;

typedef struct {
    char *name;
    int rank;
    int shape[TENSOR_MAX_NDIM];
    int number_type;
    int is_coordinate;
    Hdf4Attribute *attributes;
    int n_attributes;
    int _data_ref;
    int _little_endian;
} Hdf4Sds;

typedef struct {
    char *name;
    char *class_name;
    int n_records;
    int n_fields;
    char **field_names;
    int *field_types;
    int *field_orders;
    int _ref;
    int _interlace;
} Hdf4Vdata;

typedef struct {
    uint16_t tag, ref;
    int64_t offset, length;
} Hdf4DataDescriptor;

/* An open file: the data descriptors, sorted by tag and reference
   number, and the SDSs, vdatas and file attributes found through them.
   The SDSs are in the order the SD interface of the library numbers
   them; the vdatas are those the library does not create for its own
   bookkeeping, in the order of their descriptors. */
typedef struct {
    FILE *file;
    int64_t file_size;
    Hdf4DataDescriptor *dds;
    int n_dds;
    Hdf4Sds *sds;
    int n_sds;
    Hdf4Vdata *vdata;
    int n_vdata;
    Hdf4Attribute *attributes;
    int n_attributes;
} Hdf4File;

static inline unsigned _hdf4_u16(const unsigned char *p) {
    return ((unsigned)p[0] << 8) | (unsigned)p[1];
}

static inline uint32_t _hdf4_u32(const unsigned char *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline int32_t _hdf4_s32(const unsigned char *p) {
    return (int32_t)_hdf4_u32(p);
}

static inline void _hdf4_put_u16(unsigned char *p, unsigned value) {
    p[0] = (unsigned char)((value >> 8) & 0xFF);
    p[1] = (unsigned char)(value & 0xFF);
}

static inline void _hdf4_put_u32(unsigned char *p, uint32_t value) {
    p[0] = (unsigned char)(value >> 24);
    p[1] = (unsigned char)((value >> 16) & 0xFF);
    p[2] = (unsigned char)((value >> 8) & 0xFF);
    p[3] = (unsigned char)(value & 0xFF);
}

/* Sizes read from a file can be anything, so their products are checked
   for overflow and their allocations for failure: either stops on an
   assert rather than writing through a short or null buffer. */
static inline size_t _hdf4_mul(size_t left, size_t right) {
    assert((right == 0 || left <= SIZE_MAX / right) && "hdf4: a size in the file overflows");
    return left * right;
}

static inline void *_hdf4_alloc(size_t n) {
    void *p = malloc(n + 1);
    assert(p && "hdf4: cannot allocate the size the file declares");
    return p;
}

/* Bytes of one value of a number type, or 0 for a type not read here. */
static inline int _hdf4_type_width(int type) {
    switch (type & _HDF4_NT_MASK) {
        case HDF4_NT_UCHAR8: case HDF4_NT_CHAR8: case HDF4_NT_INT8: case HDF4_NT_UINT8: return 1;
        case HDF4_NT_INT16: case HDF4_NT_UINT16: return 2;
        case HDF4_NT_INT32: case HDF4_NT_UINT32: case HDF4_NT_FLOAT32: return 4;
        case HDF4_NT_FLOAT64: return 8;
        default: return 0;
    }
}

static inline int _hdf4_is_text_type(int type) {
    int base = type & _HDF4_NT_MASK;
    return base == HDF4_NT_CHAR8 || base == HDF4_NT_UCHAR8;
}

/* True if every value of the type is exactly an mreal of this build. A
   float build therefore refuses 32-bit integers and float64, as the .npy
   reader refuses '<f8'. */
static inline int _hdf4_type_fits_mreal(int type) {
    switch (type & _HDF4_NT_MASK) {
        case HDF4_NT_UCHAR8: case HDF4_NT_CHAR8: case HDF4_NT_INT8: case HDF4_NT_UINT8:
        case HDF4_NT_INT16: case HDF4_NT_UINT16: case HDF4_NT_FLOAT32:
            return 1;
        case HDF4_NT_INT32: case HDF4_NT_UINT32: case HDF4_NT_FLOAT64:
            return sizeof(mreal) == sizeof(double);
        default:
            return 0;
    }
}

static inline void _hdf4_check_type_fits_mreal(int type) {
    assert(_hdf4_type_width(type) != 0 && "hdf4: number type not supported (64-bit integers and 16-bit characters are not read)");
    assert(_hdf4_type_fits_mreal(type) &&
           "hdf4: a float build reads 8- and 16-bit integers and float32 only; rebuild with -DMAT_DOUBLE for 32-bit integers and float64");
}

static inline uint64_t _hdf4_load_bits(const unsigned char *p, int width, int little_endian) {
    uint64_t bits = 0;
    for (int k = 0; k < width; k++) {
        int byte = little_endian ? width - 1 - k : k;
        bits = (bits << 8) | p[byte];
    }
    return bits;
}

static inline void _hdf4_store_bits(unsigned char *p, uint64_t bits, int width, int little_endian) {
    for (int k = 0; k < width; k++) {
        int byte = little_endian ? k : width - 1 - k;
        p[byte] = (unsigned char)(bits & 0xFF);
        bits >>= 8;
    }
}

static inline double _hdf4_decode_value(int type, int little_endian, const unsigned char *p) {
    int width = _hdf4_type_width(type);
    uint64_t bits = _hdf4_load_bits(p, width, little_endian);
    switch (type & _HDF4_NT_MASK) {
        case HDF4_NT_UCHAR8: case HDF4_NT_CHAR8: case HDF4_NT_UINT8: return (double)(uint8_t)bits;
        case HDF4_NT_INT8: return (double)(int8_t)(uint8_t)bits;
        case HDF4_NT_INT16: return (double)(int16_t)(uint16_t)bits;
        case HDF4_NT_UINT16: return (double)(uint16_t)bits;
        case HDF4_NT_INT32: return (double)(int32_t)(uint32_t)bits;
        case HDF4_NT_UINT32: return (double)(uint32_t)bits;
        case HDF4_NT_FLOAT32: return frame_float32_bits_to_double((uint32_t)bits);
        case HDF4_NT_FLOAT64: {
            double value;
            memcpy(&value, &bits, sizeof value);
            return value;
        }
        default:
            assert(0 && "hdf4: number type not supported");
            return 0;
    }
}

static inline void _hdf4_encode_value(int type, int little_endian, double value, unsigned char *p) {
    int width = _hdf4_type_width(type);
    uint64_t bits;
    switch (type & _HDF4_NT_MASK) {
        case HDF4_NT_UCHAR8: case HDF4_NT_CHAR8: case HDF4_NT_UINT8: bits = (uint8_t)value; break;
        case HDF4_NT_INT8: bits = (uint8_t)(int8_t)value; break;
        case HDF4_NT_INT16: bits = (uint16_t)(int16_t)value; break;
        case HDF4_NT_UINT16: bits = (uint16_t)value; break;
        case HDF4_NT_INT32: bits = (uint32_t)(int32_t)value; break;
        case HDF4_NT_UINT32: bits = (uint32_t)value; break;
        case HDF4_NT_FLOAT32: {
            float narrowed = (float)value;
            uint32_t float_bits;
            memcpy(&float_bits, &narrowed, sizeof float_bits);
            bits = float_bits;
            break;
        }
        case HDF4_NT_FLOAT64: memcpy(&bits, &value, sizeof bits); break;
        default:
            assert(0 && "hdf4: number type not supported");
            bits = 0;
    }
    _hdf4_store_bits(p, bits, width, little_endian);
}

/* Loads of 2, 4 and 8 bytes in either byte order, written with shifts so
   that the compiler turns each into one load and at most one byte swap. */
static inline uint16_t _hdf4_load16(const unsigned char *p, int little_endian) {
    return little_endian ? (uint16_t)(p[0] | (p[1] << 8)) : (uint16_t)((p[0] << 8) | p[1]);
}

static inline uint32_t _hdf4_load32(const unsigned char *p, int little_endian) {
    return little_endian ? (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24)
                         : ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

static inline uint64_t _hdf4_load64(const unsigned char *p, int little_endian) {
    uint64_t high = _hdf4_load32(p + (little_endian ? 4 : 0), little_endian);
    uint64_t low = _hdf4_load32(p + (little_endian ? 0 : 4), little_endian);
    return (high << 32) | low;
}

/* Converts count values of a number type, as stored in the file, to
   mreal, one loop per type: value i is read at src + i * src_stride bytes
   and written to dst[i * dst_stride]. A float32 read by a double build is
   widened by frame_float32_bits_to_double, which converts a subnormal
   exactly; every other value of a type this build reads is represented
   exactly. */
static inline void _hdf4_to_mreal_strided(mreal *dst, size_t dst_stride, const unsigned char *src, size_t src_stride,
                                          size_t count, int type, int little_endian) {
    switch (type & _HDF4_NT_MASK) {
        case HDF4_NT_FLOAT32:
            for (size_t i = 0; i < count; i++) {
                uint32_t bits = _hdf4_load32(src + i * src_stride, little_endian);
                if (sizeof(mreal) == sizeof(float)) memcpy(&dst[i * dst_stride], &bits, sizeof bits);
                else dst[i * dst_stride] = (mreal)frame_float32_bits_to_double(bits);
            }
            break;
        case HDF4_NT_FLOAT64:
            assert(sizeof(mreal) == sizeof(double));
            for (size_t i = 0; i < count; i++) {
                uint64_t bits = _hdf4_load64(src + i * src_stride, little_endian);
                memcpy(&dst[i * dst_stride], &bits, sizeof(mreal));
            }
            break;
        case HDF4_NT_INT8:
            for (size_t i = 0; i < count; i++) dst[i * dst_stride] = (mreal)(int8_t)src[i * src_stride];
            break;
        case HDF4_NT_UINT8: case HDF4_NT_CHAR8: case HDF4_NT_UCHAR8:
            for (size_t i = 0; i < count; i++) dst[i * dst_stride] = (mreal)src[i * src_stride];
            break;
        case HDF4_NT_INT16:
            for (size_t i = 0; i < count; i++) dst[i * dst_stride] = (mreal)(int16_t)_hdf4_load16(src + i * src_stride, little_endian);
            break;
        case HDF4_NT_UINT16:
            for (size_t i = 0; i < count; i++) dst[i * dst_stride] = (mreal)_hdf4_load16(src + i * src_stride, little_endian);
            break;
        case HDF4_NT_INT32:
            for (size_t i = 0; i < count; i++) dst[i * dst_stride] = (mreal)(int32_t)_hdf4_load32(src + i * src_stride, little_endian);
            break;
        case HDF4_NT_UINT32:
            for (size_t i = 0; i < count; i++) dst[i * dst_stride] = (mreal)_hdf4_load32(src + i * src_stride, little_endian);
            break;
        default:
            assert(0 && "hdf4: number type not supported");
    }
}

/* The contiguous case. Its own loops: going through the strided version
   with constant strides read int16 1.13 times and float32 1.03 times as
   slowly. */
static inline void _hdf4_to_mreal(mreal *dst, const unsigned char *src, size_t count, int type, int little_endian) {
    switch (type & _HDF4_NT_MASK) {
        case HDF4_NT_FLOAT32:
            for (size_t i = 0; i < count; i++) {
                uint32_t bits = _hdf4_load32(src + 4 * i, little_endian);
                if (sizeof(mreal) == sizeof(float)) memcpy(&dst[i], &bits, sizeof bits);
                else dst[i] = (mreal)frame_float32_bits_to_double(bits);
            }
            break;
        case HDF4_NT_FLOAT64:
            assert(sizeof(mreal) == sizeof(double));
            for (size_t i = 0; i < count; i++) {
                uint64_t bits = _hdf4_load64(src + 8 * i, little_endian);
                memcpy(&dst[i], &bits, sizeof(mreal));
            }
            break;
        case HDF4_NT_INT8:
            for (size_t i = 0; i < count; i++) dst[i] = (mreal)(int8_t)src[i];
            break;
        case HDF4_NT_UINT8: case HDF4_NT_CHAR8: case HDF4_NT_UCHAR8:
            for (size_t i = 0; i < count; i++) dst[i] = (mreal)src[i];
            break;
        case HDF4_NT_INT16:
            for (size_t i = 0; i < count; i++) dst[i] = (mreal)(int16_t)_hdf4_load16(src + 2 * i, little_endian);
            break;
        case HDF4_NT_UINT16:
            for (size_t i = 0; i < count; i++) dst[i] = (mreal)_hdf4_load16(src + 2 * i, little_endian);
            break;
        case HDF4_NT_INT32:
            for (size_t i = 0; i < count; i++) dst[i] = (mreal)(int32_t)_hdf4_load32(src + 4 * i, little_endian);
            break;
        case HDF4_NT_UINT32:
            for (size_t i = 0; i < count; i++) dst[i] = (mreal)_hdf4_load32(src + 4 * i, little_endian);
            break;
        default:
            assert(0 && "hdf4: number type not supported");
    }
}

/* The value the SD interface of the library gives an element that was
   never written, when the SDS has no _FillValue attribute. */
static inline double _hdf4_default_fill(int type) {
    switch (type & _HDF4_NT_MASK) {
        case HDF4_NT_UCHAR8: case HDF4_NT_CHAR8: return 0;
        case HDF4_NT_INT8: return -127;
        case HDF4_NT_UINT8: return 129;
        case HDF4_NT_INT16: return -32767;
        case HDF4_NT_UINT16: return 32769;
        case HDF4_NT_INT32: return -2147483647.0;
        case HDF4_NT_UINT32: return 2147483649.0;
        case HDF4_NT_FLOAT32: return (double)9.9692099683868690e+36f;
        case HDF4_NT_FLOAT64: return 9.9692099683868690e+36;
        default: return 0;
    }
}

/* Returns the attribute called name in a list, or NULL. */
static inline const Hdf4Attribute *hdf4_find_attribute(const Hdf4Attribute *attributes, int n_attributes, const char *name) {
    for (int i = 0; i < n_attributes; i++)
        if (strcmp(attributes[i].name, name) == 0) return &attributes[i];
    return NULL;
}

/* Reading. */

static inline unsigned _hdf4_base_tag(unsigned tag) {
    return (tag & 0x8000) ? tag : (tag & ~(unsigned)_HDF4_SPECIAL_BIT);
}

static inline int _hdf4_is_special_tag(unsigned tag) {
    return !(tag & 0x8000) && (tag & _HDF4_SPECIAL_BIT);
}

static inline int _hdf4_dd_compare(const void *left_pointer, const void *right_pointer) {
    const Hdf4DataDescriptor *left = (const Hdf4DataDescriptor*)left_pointer, *right = (const Hdf4DataDescriptor*)right_pointer;
    unsigned kx = (_hdf4_base_tag(left->tag) << 16) | left->ref, ky = (_hdf4_base_tag(right->tag) << 16) | right->ref;
    return kx < ky ? -1 : kx > ky;
}

static inline const Hdf4DataDescriptor *_hdf4_find_dd(const Hdf4File *f, unsigned tag, unsigned ref) {
    unsigned key = (_hdf4_base_tag(tag) << 16) | ref;
    int lo = 0, hi = f->n_dds - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        const Hdf4DataDescriptor *descriptor = &f->dds[mid];
        unsigned descriptor_key = (_hdf4_base_tag(descriptor->tag) << 16) | descriptor->ref;
        if (descriptor_key == key) return descriptor;
        if (descriptor_key < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return NULL;
}

static inline unsigned char *_hdf4_read_at(const Hdf4File *f, int64_t offset, int64_t length) {
    assert(offset >= 0 && length >= 0 && offset + length <= f->file_size && "hdf4: element lies outside the file (truncated or corrupt)");
    unsigned char *buf = (unsigned char*)_hdf4_alloc((size_t)length);
    if (length > 0) {
        int seek_ok = fseek(f->file, (long)offset, SEEK_SET) == 0;
        assert(seek_ok && "hdf4: seek failed");
        size_t got = fread(buf, 1, (size_t)length, f->file);
        assert(got == (size_t)length && "hdf4: short read");
        (void)seek_ok; (void)got;
    }
    return buf;
}

/* The bytes of the descriptor itself: the data of a plain element, the
   header of a special one. */
static inline unsigned char *_hdf4_read_dd(const Hdf4File *f, const Hdf4DataDescriptor *descriptor) {
    return _hdf4_read_at(f, descriptor->offset, descriptor->length);
}

/* The special kind of element (tag, ref), or 0 for a plain or absent one. */
static inline int _hdf4_special_kind(const Hdf4File *f, unsigned tag, unsigned ref) {
    const Hdf4DataDescriptor *descriptor = _hdf4_find_dd(f, tag, ref);
    if (!descriptor || !_hdf4_is_special_tag(descriptor->tag)) return 0;
    assert(descriptor->length >= 2 && "hdf4: special element header too short");
    unsigned char *header = _hdf4_read_at(f, descriptor->offset, 2);
    int kind = (int)_hdf4_u16(header);
    free(header);
    return kind;
}

static inline unsigned char *_hdf4_rle_decode(const unsigned char *src, size_t src_len, size_t length) {
    unsigned char *out = (unsigned char*)_hdf4_alloc(length);
    size_t in = 0, pos = 0;
    while (pos < length) {
        assert(in < src_len && "hdf4: run-length stream truncated");
        unsigned control = src[in++];
        if (control & 0x80) {
            size_t run = (control & 0x7F) + 3;
            assert(in < src_len && "hdf4: run-length stream truncated");
            unsigned char byte = src[in++];
            size_t n = run < length - pos ? run : length - pos;
            memset(out + pos, byte, n);
            pos += n;
        } else {
            size_t mix = (control & 0x7F) + 1;
            assert(in + mix <= src_len && "hdf4: run-length stream truncated");
            size_t n = mix < length - pos ? mix : length - pos;
            memcpy(out + pos, src + in, n);
            in += mix;
            pos += n;
        }
    }
    return out;
}

static inline int _hdf4_element(const Hdf4File *f, unsigned tag, unsigned ref, unsigned char **out, size_t *len);

/* Data of a linked-block element: a header giving the total length, the
   length of every block after the first and the number of block
   references per table, then a chain of tables, each the reference of the
   next table followed by the block references. A block reference of 0 is
   a block never written, read as zeros, as the library reads it. */
static inline unsigned char *_hdf4_linked_data(const Hdf4File *f, const unsigned char *header, int64_t header_len, size_t *len) {
    assert(header_len >= 16 && "hdf4: linked-block header too short");
    int64_t total = _hdf4_s32(header + 2);
    int64_t block_length = _hdf4_s32(header + 6);
    int64_t blocks_per_table = _hdf4_s32(header + 10);
    unsigned table_ref = _hdf4_u16(header + 14);
    assert(total >= 0 && block_length > 0 && blocks_per_table > 0 && "hdf4: malformed linked-block header");

    unsigned char *out = (unsigned char*)_hdf4_alloc((size_t)total);
    memset(out, 0, (size_t)total);
    int64_t pos = 0;
    int first = 1;
    int tables_read = 0;
    while (table_ref != 0 && pos < total) {
        assert(tables_read++ <= f->n_dds && "hdf4: linked-block tables form a cycle");
        const Hdf4DataDescriptor *table_descriptor = _hdf4_find_dd(f, _HDF4_TAG_LINKED, table_ref);
        assert(table_descriptor && table_descriptor->length >= 2 + 2 * blocks_per_table && "hdf4: linked-block table missing or short");
        unsigned char *table = _hdf4_read_dd(f, table_descriptor);
        unsigned next = _hdf4_u16(table);
        for (int64_t block_index = 0; block_index < blocks_per_table && pos < total; block_index++) {
            unsigned block_ref = _hdf4_u16(table + 2 + 2 * block_index);
            int64_t this_length = block_length;
            const Hdf4DataDescriptor *block = block_ref ? _hdf4_find_dd(f, _HDF4_TAG_LINKED, block_ref) : NULL;
            if (first && block) this_length = block->length;
            first = 0;
            int64_t n = this_length < total - pos ? this_length : total - pos;
            if (block) {
                assert(block->length >= n && "hdf4: linked block shorter than its table says");
                unsigned char *bytes = _hdf4_read_at(f, block->offset, n);
                memcpy(out + pos, bytes, (size_t)n);
                free(bytes);
            }
            pos += n;
        }
        free(table);
        table_ref = next;
    }
    *len = (size_t)total;
    return out;
}

/* Data of a compressed element: a header giving the uncompressed length,
   the reference of the element of tag 40 that holds the compressed
   stream, and the coder. Returns 0 for an element created but never
   written, whose header records length 0. */
static inline int _hdf4_compressed_data(const Hdf4File *f, const unsigned char *header, int64_t header_len,
                                        unsigned char **out, size_t *len) {
    assert(header_len >= 14 && "hdf4: compressed-element header too short");
    int64_t length = _hdf4_s32(header + 4);
    unsigned comp_ref = _hdf4_u16(header + 8);
    unsigned coder = _hdf4_u16(header + 12);
    assert(length >= 0 && "hdf4: negative uncompressed length");
    if (length == 0) return 0;

    unsigned char *stream;
    size_t stream_len;
    if (!_hdf4_element(f, _HDF4_TAG_COMPRESSED, comp_ref, &stream, &stream_len)) return 0;

    switch (coder) {
        case _HDF4_CODER_NONE:
            assert(stream_len >= (size_t)length && "hdf4: stored data shorter than its header says");
            *out = stream;
            *len = (size_t)length;
            return 1;
        case _HDF4_CODER_RLE:
            *out = _hdf4_rle_decode(stream, stream_len, (size_t)length);
            break;
        case _HDF4_CODER_DEFLATE: {
            size_t got;
            *out = gzip_inflate_zlib(stream, stream_len, (size_t)length, &got);
            break;
        }
        case _HDF4_CODER_NBIT:
            assert(0 && "hdf4: n-bit compression is not supported");
            break;
        case _HDF4_CODER_SKIPPING_HUFFMAN:
            assert(0 && "hdf4: skipping Huffman compression is not supported");
            break;
        case _HDF4_CODER_SZIP:
            assert(0 && "hdf4: szip compression is not supported");
            break;
        default:
            assert(0 && "hdf4: unknown compression coder");
    }
    free(stream);
    *len = (size_t)length;
    return 1;
}

/* The data of element (tag, ref) in a fresh buffer, whatever its storage.
   Returns 0, with nothing allocated, when the file has no such element or
   the element holds no data yet. A chunked element is read through the
   SDS that owns it, which knows its shape, and is refused here. */
static inline int _hdf4_element(const Hdf4File *f, unsigned tag, unsigned ref, unsigned char **out, size_t *len) {
    const Hdf4DataDescriptor *descriptor = _hdf4_find_dd(f, tag, ref);
    if (!descriptor || descriptor->offset < 0 || descriptor->length <= 0) return 0;
    unsigned char *bytes = _hdf4_read_dd(f, descriptor);
    if (!_hdf4_is_special_tag(descriptor->tag)) {
        *out = bytes;
        *len = (size_t)descriptor->length;
        return 1;
    }
    assert(descriptor->length >= 2 && "hdf4: special element header too short");
    int found = 1;
    switch (_hdf4_u16(bytes)) {
        case _HDF4_SPECIAL_LINKED:
            *out = _hdf4_linked_data(f, bytes, descriptor->length, len);
            break;
        case _HDF4_SPECIAL_COMPRESSED:
            found = _hdf4_compressed_data(f, bytes, descriptor->length, out, len);
            break;
        case _HDF4_SPECIAL_EXTERNAL:
            assert(0 && "hdf4: data stored in an external file are not supported");
            break;
        case _HDF4_SPECIAL_CHUNKED:
            assert(0 && "hdf4: chunked element read outside an SDS");
            break;
        default:
            assert(0 && "hdf4: unknown special element");
    }
    free(bytes);
    return found;
}

/* Bounds-checked reading of a header record. */
typedef struct {
    const unsigned char *p, *end;
} _Hdf4Cursor;

static inline const unsigned char *_hdf4_take(_Hdf4Cursor *cursor, size_t n) {
    assert((size_t)(cursor->end - cursor->p) >= n && "hdf4: header record truncated");
    const unsigned char *at = cursor->p;
    cursor->p += n;
    return at;
}

static inline unsigned _hdf4_take_u16(_Hdf4Cursor *cursor) { return _hdf4_u16(_hdf4_take(cursor, 2)); }

static inline char *_hdf4_take_string(_Hdf4Cursor *cursor, size_t n) {
    const unsigned char *at = _hdf4_take(cursor, n);
    char *text = (char*)malloc(n + 1);
    memcpy(text, at, n);
    text[n] = '\0';
    return text;
}

/* A vgroup: an ordered list of (tag, ref) pairs with a name and a class. */
typedef struct {
    char *name, *class_name;
    int n_members;
    uint16_t *tags, *refs;
} _Hdf4Vgroup;

static inline void _hdf4_vgroup_free(_Hdf4Vgroup *group) {
    free(group->name); free(group->class_name); free(group->tags); free(group->refs);
}

/* The record ends with the version and a further field, then one byte
   the library counts in the length but never fills; the version is
   therefore read 5 bytes from the end, as the library reads it. */
static inline _Hdf4Vgroup _hdf4_parse_vgroup(const Hdf4File *f, unsigned ref) {
    const Hdf4DataDescriptor *descriptor = _hdf4_find_dd(f, _HDF4_TAG_VG, ref);
    assert(descriptor && descriptor->length >= 5 && "hdf4: vgroup missing or too short");
    unsigned char *buf = _hdf4_read_dd(f, descriptor);
    unsigned version = _hdf4_u16(buf + descriptor->length - 5);
    assert(version <= _HDF4_VSET_NEW_VERSION && "hdf4: vgroup version not supported");
    (void)version;
    _Hdf4Cursor cursor = { buf, buf + descriptor->length };
    _Hdf4Vgroup group;
    group.n_members = (int)_hdf4_take_u16(&cursor);
    group.tags = (uint16_t*)malloc(((size_t)group.n_members + 1) * sizeof(uint16_t));
    group.refs = (uint16_t*)malloc(((size_t)group.n_members + 1) * sizeof(uint16_t));
    for (int i = 0; i < group.n_members; i++) group.tags[i] = (uint16_t)_hdf4_take_u16(&cursor);
    for (int i = 0; i < group.n_members; i++) group.refs[i] = (uint16_t)_hdf4_take_u16(&cursor);
    size_t name_len = _hdf4_take_u16(&cursor);
    group.name = _hdf4_take_string(&cursor, name_len);
    size_t class_len = _hdf4_take_u16(&cursor);
    group.class_name = _hdf4_take_string(&cursor, class_len);
    free(buf);
    return group;
}

/* A vdata header: field types, sizes in the file and orders (values per
   record), the names, the record count and the interlace. */
static inline Hdf4Vdata _hdf4_parse_vdata(const Hdf4File *f, unsigned ref) {
    const Hdf4DataDescriptor *descriptor = _hdf4_find_dd(f, _HDF4_TAG_VH, ref);
    assert(descriptor && descriptor->length >= 5 && "hdf4: vdata header missing or too short");
    unsigned char *buf = _hdf4_read_dd(f, descriptor);
    unsigned version = _hdf4_u16(buf + descriptor->length - 5);
    assert(version >= _HDF4_VSET_VERSION && version <= _HDF4_VSET_NEW_VERSION &&
           "hdf4: vdata version not supported (written before HDF 3.2)");
    (void)version;
    _Hdf4Cursor cursor = { buf, buf + descriptor->length };
    Hdf4Vdata vdata;
    vdata._ref = (int)ref;
    vdata._interlace = (int)(int16_t)_hdf4_take_u16(&cursor);
    vdata.n_records = _hdf4_s32(_hdf4_take(&cursor, 4));
    _hdf4_take(&cursor, 2);
    vdata.n_fields = (int)(int16_t)_hdf4_take_u16(&cursor);
    assert(vdata.n_records >= 0 && vdata.n_fields >= 0 && "hdf4: negative vdata record or field count");
    assert((vdata._interlace == _HDF4_FULL_INTERLACE || vdata._interlace == _HDF4_NO_INTERLACE) && "hdf4: unknown vdata interlace");
    size_t n = (size_t)vdata.n_fields;
    vdata.field_types = (int*)malloc((n + 1) * sizeof(int));
    vdata.field_orders = (int*)malloc((n + 1) * sizeof(int));
    vdata.field_names = (char**)malloc((n + 1) * sizeof(char*));
    for (size_t i = 0; i < n; i++) vdata.field_types[i] = (int)(int16_t)_hdf4_take_u16(&cursor);
    for (size_t i = 0; i < n; i++) {
        unsigned file_size = _hdf4_take_u16(&cursor);
        (void)file_size;
    }
    for (size_t i = 0; i < n; i++) _hdf4_take(&cursor, 2);
    for (size_t i = 0; i < n; i++) vdata.field_orders[i] = (int)_hdf4_take_u16(&cursor);
    for (size_t i = 0; i < n; i++) {
        size_t len = _hdf4_take_u16(&cursor);
        vdata.field_names[i] = _hdf4_take_string(&cursor, len);
    }
    size_t name_len = _hdf4_take_u16(&cursor);
    vdata.name = _hdf4_take_string(&cursor, name_len);
    size_t class_len = _hdf4_take_u16(&cursor);
    vdata.class_name = _hdf4_take_string(&cursor, class_len);
    free(buf);
    return vdata;
}

static inline void _hdf4_vdata_free(Hdf4Vdata *vdata) {
    for (int i = 0; i < vdata->n_fields; i++) free(vdata->field_names[i]);
    free(vdata->field_names); free(vdata->field_types); free(vdata->field_orders);
    free(vdata->name); free(vdata->class_name);
}

static inline size_t _hdf4_field_size(const Hdf4Vdata *vdata, int field) {
    int width = _hdf4_type_width(vdata->field_types[field]);
    assert(width != 0 && "hdf4: vdata field of a number type not supported");
    assert(!(vdata->field_types[field] & _HDF4_NT_NATIVE) && "hdf4: vdata field in a machine's native format is not supported");
    return (size_t)width * (size_t)vdata->field_orders[field];
}

static inline size_t _hdf4_record_size(const Hdf4Vdata *vdata) {
    size_t size = 0;
    for (int i = 0; i < vdata->n_fields; i++) size += _hdf4_field_size(vdata, i);
    return size;
}

/* The records of a vdata, record after record with the fields of each in
   order, whichever interlace the file uses. */
static inline unsigned char *_hdf4_vdata_records(const Hdf4File *f, const Hdf4Vdata *vdata) {
    size_t record_size = _hdf4_record_size(vdata);
    size_t total = _hdf4_mul(record_size, (size_t)vdata->n_records);
    unsigned char *data;
    size_t len;
    if (total == 0) return (unsigned char*)_hdf4_alloc(0);
    int found = _hdf4_element(f, _HDF4_TAG_VS, (unsigned)vdata->_ref, &data, &len);
    assert(found && len >= total && "hdf4: vdata records missing or truncated");
    (void)found;
    if (vdata->_interlace == _HDF4_FULL_INTERLACE) return data;

    unsigned char *records = (unsigned char*)_hdf4_alloc(total);
    size_t field_start = 0, offset_in_record = 0;
    for (int j = 0; j < vdata->n_fields; j++) {
        size_t size = _hdf4_field_size(vdata, j);
        for (int i = 0; i < vdata->n_records; i++)
            memcpy(records + (size_t)i * record_size + offset_in_record, data + field_start + (size_t)i * size, size);
        field_start += size * (size_t)vdata->n_records;
        offset_in_record += size;
    }
    free(data);
    return records;
}

static inline int _hdf4_class_is(const char *class_name, const char *prefix) {
    return strncmp(class_name, prefix, strlen(prefix)) == 0;
}

/* The vdata classes the library creates for its own bookkeeping. */
static inline int _hdf4_is_internal_vdata_class(const char *class_name) {
    static const char *internal[] = { "DimVal0.0", "DimVal0.1", "Attr0.0", "SDSVar", "CoordVar",
                                      "_HDF_CHK_TBL_", "RIATTR0.0N", "RIATTR0.0C" };
    for (size_t i = 0; i < sizeof internal / sizeof internal[0]; i++)
        if (_hdf4_class_is(class_name, internal[i])) return 1;
    return 0;
}

/* An attribute is a vdata of class "Attr0.0", named after the attribute,
   with one field. Text has one record of order the text length; a
   numeric attribute has one value per record. */
static inline Hdf4Attribute _hdf4_read_attribute(const Hdf4File *f, const Hdf4Vdata *vdata) {
    assert(vdata->n_fields == 1 && "hdf4: attribute vdata must have one field");
    Hdf4Attribute attribute;
    attribute.name = frame_strdup(vdata->name);
    int type = vdata->field_types[0];
    attribute.number_type = type & _HDF4_NT_MASK;
    int little = (type & _HDF4_NT_LITTLE_ENDIAN) != 0;
    unsigned char *records = _hdf4_vdata_records(f, vdata);
    size_t count = _hdf4_mul((size_t)vdata->n_records, (size_t)vdata->field_orders[0]);
    assert(count <= INT_MAX && "hdf4: attribute with more than 2^31 - 1 values");
    attribute.count = (int)count;
    if (_hdf4_is_text_type(type)) {
        attribute.values = NULL;
        attribute.text = (char*)_hdf4_alloc((size_t)attribute.count + 1);
        memcpy(attribute.text, records, (size_t)attribute.count);
        attribute.text[attribute.count] = '\0';
    } else {
        attribute.text = NULL;
        int width = _hdf4_type_width(type);
        attribute.values = (double*)_hdf4_alloc(_hdf4_mul((size_t)attribute.count + 1, sizeof(double)));
        for (int i = 0; i < attribute.count; i++) attribute.values[i] = _hdf4_decode_value(type, little, records + (size_t)i * (size_t)width);
    }
    free(records);
    return attribute;
}

static inline void _hdf4_attributes_free(Hdf4Attribute *attribute, int n) {
    for (int i = 0; i < n; i++) { free(attribute[i].name); free(attribute[i].values); free(attribute[i].text); }
    free(attribute);
}

/* The size a dimension vgroup records: one int32 in a vdata of class
   "DimVal0.1", or, in files written before that class existed, the
   record count of a vdata of class "DimVal0.0". */
static inline int _hdf4_dimension_size(const Hdf4File *f, const _Hdf4Vgroup *dim) {
    int size = -1;
    for (int i = 0; i < dim->n_members && size < 0; i++) {
        if (dim->tags[i] != _HDF4_TAG_VH) continue;
        Hdf4Vdata vdata = _hdf4_parse_vdata(f, dim->refs[i]);
        if (strcmp(vdata.class_name, "DimVal0.1") == 0 && vdata.n_records > 0) {
            unsigned char *records = _hdf4_vdata_records(f, &vdata);
            size = (int)_hdf4_s32(records);
            free(records);
        } else if (strcmp(vdata.class_name, "DimVal0.0") == 0) {
            size = vdata.n_records;
        }
        _hdf4_vdata_free(&vdata);
    }
    assert(size >= 0 && "hdf4: dimension vgroup records no size");
    return size;
}

/* Builds the SDS description from its vgroup of class "Var0.0". The shape
   is read from the dimension record (tag 701), which the library rewrites
   whenever it closes the file, with the current length of an unlimited
   dimension; a file without one has the shape read from the dimension
   vgroups instead. */
static inline int _hdf4_is_dimension_class(const char *class_name) {
    return strcmp(class_name, "Dim0.0") == 0 || strcmp(class_name, "UDim0.0") == 0;
}

static inline Hdf4Sds _hdf4_parse_sds(const Hdf4File *f, const _Hdf4Vgroup *variable, const _Hdf4Vgroup *cdf) {
    Hdf4Sds sds;
    memset(&sds, 0, sizeof sds);
    sds.name = frame_strdup(variable->name);
    int number_type_class = _HDF4_NT_CLASS_IEEE;
    int variable_kind = 0; /* 1 for "SDSVar", 2 for "CoordVar", 0 when absent */
    int dimension_record_ref = -1;
    sds.attributes = (Hdf4Attribute*)malloc(((size_t)variable->n_members + 1) * sizeof(Hdf4Attribute));

    for (int i = 0; i < variable->n_members; i++) {
        unsigned tag = variable->tags[i], ref = variable->refs[i];
        if (tag == _HDF4_TAG_VH) {
            Hdf4Vdata vdata = _hdf4_parse_vdata(f, ref);
            if (strcmp(vdata.class_name, "Attr0.0") == 0) sds.attributes[sds.n_attributes++] = _hdf4_read_attribute(f, &vdata);
            else if (strcmp(vdata.class_name, "SDSVar") == 0) variable_kind = 1;
            else if (strcmp(vdata.class_name, "CoordVar") == 0) variable_kind = 2;
            _hdf4_vdata_free(&vdata);
        } else if (tag == _HDF4_TAG_SD) {
            sds._data_ref = (int)ref;
        } else if (tag == _HDF4_TAG_NT) {
            const Hdf4DataDescriptor *descriptor = _hdf4_find_dd(f, tag, ref);
            assert(descriptor && descriptor->length >= 4 && "hdf4: number type record missing or short");
            unsigned char *number_type_record = _hdf4_read_dd(f, descriptor);
            sds.number_type = number_type_record[1];
            number_type_class = number_type_record[3];
            free(number_type_record);
        } else if (tag == _HDF4_TAG_SDD) {
            dimension_record_ref = (int)ref;
        }
    }

    assert(sds.number_type != 0 && "hdf4: SDS has no number type record");
    assert((number_type_class == _HDF4_NT_CLASS_NONE || number_type_class == _HDF4_NT_CLASS_IEEE ||
            number_type_class == _HDF4_NT_CLASS_PC) &&
           "hdf4: SDS stored in a machine format other than IEEE (big- or little-endian) is not supported");
    sds._little_endian = number_type_class == _HDF4_NT_CLASS_PC;

    if (dimension_record_ref >= 0) {
        const Hdf4DataDescriptor *descriptor = _hdf4_find_dd(f, _HDF4_TAG_SDD, (unsigned)dimension_record_ref);
        assert(descriptor && descriptor->length >= 2 && "hdf4: dimension record missing or short");
        unsigned char *dimension_record = _hdf4_read_dd(f, descriptor);
        sds.rank = (int)_hdf4_u16(dimension_record);
        assert(sds.rank >= 1 && sds.rank <= TENSOR_MAX_NDIM && "hdf4: SDS rank outside 1 to TENSOR_MAX_NDIM");
        assert(descriptor->length >= 2 + 4 * sds.rank && "hdf4: dimension record short");
        for (int k = 0; k < sds.rank; k++) sds.shape[k] = (int)_hdf4_s32(dimension_record + 2 + 4 * k);
        free(dimension_record);
    } else {
        for (int i = 0; i < variable->n_members; i++) {
            if (variable->tags[i] != _HDF4_TAG_VG) continue;
            _Hdf4Vgroup dimension = _hdf4_parse_vgroup(f, variable->refs[i]);
            if (_hdf4_is_dimension_class(dimension.class_name)) {
                assert(sds.rank < TENSOR_MAX_NDIM && "hdf4: SDS rank above TENSOR_MAX_NDIM");
                sds.shape[sds.rank++] = _hdf4_dimension_size(f, &dimension);
            }
            _hdf4_vgroup_free(&dimension);
        }
        assert(sds.rank >= 1 && "hdf4: SDS has neither a dimension record nor dimension vgroups");
    }
    for (int k = 0; k < sds.rank; k++) assert(sds.shape[k] >= 0 && "hdf4: negative SDS dimension");

    /* Without a variable-kind vdata the library counts an SDS as a
       coordinate variable when it is named after a dimension. */
    if (variable_kind == 2) {
        sds.is_coordinate = 1;
    } else if (variable_kind == 0) {
        for (int i = 0; i < cdf->n_members && !sds.is_coordinate; i++) {
            if (cdf->tags[i] != _HDF4_TAG_VG) continue;
            _Hdf4Vgroup group = _hdf4_parse_vgroup(f, cdf->refs[i]);
            if (_hdf4_is_dimension_class(group.class_name) && strcmp(group.name, sds.name) == 0) sds.is_coordinate = 1;
            _hdf4_vgroup_free(&group);
        }
    }
    return sds;
}

static inline void _hdf4_read_descriptors(Hdf4File *f) {
    int cap = 64;
    f->dds = (Hdf4DataDescriptor*)malloc((size_t)cap * sizeof(Hdf4DataDescriptor));
    f->n_dds = 0;
    int64_t block = 4;
    int blocks_read = 0;
    while (block != 0) {
        assert(blocks_read++ < f->file_size / _HDF4_BLOCK_HEADER_SIZE && "hdf4: descriptor blocks form a cycle");
        unsigned char *header = _hdf4_read_at(f, block, _HDF4_BLOCK_HEADER_SIZE);
        int ndds = (int)(int16_t)_hdf4_u16(header);
        int64_t next = _hdf4_s32(header + 2);
        free(header);
        assert(ndds > 0 && "hdf4: descriptor block with no entries (corrupt)");
        unsigned char *entries = _hdf4_read_at(f, block + _HDF4_BLOCK_HEADER_SIZE, (int64_t)ndds * _HDF4_DD_SIZE);
        for (int i = 0; i < ndds; i++) {
            const unsigned char *entry = entries + (size_t)i * _HDF4_DD_SIZE;
            unsigned tag = _hdf4_u16(entry);
            if (tag == _HDF4_TAG_NULL) continue;
            if (f->n_dds == cap) {
                cap *= 2;
                f->dds = (Hdf4DataDescriptor*)realloc(f->dds, (size_t)cap * sizeof(Hdf4DataDescriptor));
            }
            Hdf4DataDescriptor *descriptor = &f->dds[f->n_dds++];
            descriptor->tag = (uint16_t)tag;
            descriptor->ref = (uint16_t)_hdf4_u16(entry + 2);
            descriptor->offset = _hdf4_s32(entry + 4);
            descriptor->length = _hdf4_s32(entry + 8);
        }
        free(entries);
        assert(next >= 0 && "hdf4: negative descriptor block offset");
        block = next;
    }
    qsort(f->dds, (size_t)f->n_dds, sizeof(Hdf4DataDescriptor), _hdf4_dd_compare);
}

/* Opens an HDF4 file and reads the description of every SDS, every vdata
   and the file attributes; the data are read on request. The file stays
   open until hdf4_close. A file whose scientific data sets were written
   only through the pre-netCDF interface of HDF 3 (descriptors of tag 700
   or 720 but no vgroup of class "CDF0.0") is refused. */
static inline Hdf4File hdf4_open(const char *path) {
    Hdf4File f;
    memset(&f, 0, sizeof f);
    f.file = fopen(path, "rb");
    assert(f.file && "hdf4: cannot open file");
    fseek(f.file, 0, SEEK_END);
    f.file_size = (int64_t)ftell(f.file);
    unsigned char *magic = _hdf4_read_at(&f, 0, 4);
    assert(_hdf4_u32(magic) == _HDF4_MAGIC && "hdf4: not an HDF4 file (magic number missing)");
    free(magic);
    _hdf4_read_descriptors(&f);

    int cdf_ref = -1, has_old_sds = 0;
    int vdata_cap = 0;
    for (int i = 0; i < f.n_dds; i++) {
        const Hdf4DataDescriptor *descriptor = &f.dds[i];
        if (descriptor->tag == _HDF4_TAG_NDG || descriptor->tag == _HDF4_TAG_SDG) has_old_sds = 1;
        if (descriptor->tag == _HDF4_TAG_VG && cdf_ref < 0) {
            _Hdf4Vgroup group = _hdf4_parse_vgroup(&f, descriptor->ref);
            if (strcmp(group.class_name, "CDF0.0") == 0) cdf_ref = descriptor->ref;
            _hdf4_vgroup_free(&group);
        }
        if (descriptor->tag == _HDF4_TAG_VH) {
            Hdf4Vdata vdata = _hdf4_parse_vdata(&f, descriptor->ref);
            if (_hdf4_is_internal_vdata_class(vdata.class_name)) {
                _hdf4_vdata_free(&vdata);
                continue;
            }
            if (f.n_vdata == vdata_cap) {
                vdata_cap = vdata_cap ? 2 * vdata_cap : 8;
                f.vdata = (Hdf4Vdata*)realloc(f.vdata, (size_t)vdata_cap * sizeof(Hdf4Vdata));
            }
            f.vdata[f.n_vdata++] = vdata;
        }
    }

    if (cdf_ref < 0) {
        assert(!has_old_sds && "hdf4: scientific data written through the HDF 3 interface only, without a CDF0.0 vgroup, are not supported");
        return f;
    }
    _Hdf4Vgroup cdf = _hdf4_parse_vgroup(&f, (unsigned)cdf_ref);
    f.sds = (Hdf4Sds*)malloc(((size_t)cdf.n_members + 1) * sizeof(Hdf4Sds));
    f.attributes = (Hdf4Attribute*)malloc(((size_t)cdf.n_members + 1) * sizeof(Hdf4Attribute));
    for (int i = 0; i < cdf.n_members; i++) {
        if (cdf.tags[i] == _HDF4_TAG_VG) {
            _Hdf4Vgroup group = _hdf4_parse_vgroup(&f, cdf.refs[i]);
            if (strcmp(group.class_name, "Var0.0") == 0) f.sds[f.n_sds++] = _hdf4_parse_sds(&f, &group, &cdf);
            _hdf4_vgroup_free(&group);
        } else if (cdf.tags[i] == _HDF4_TAG_VH) {
            Hdf4Vdata vdata = _hdf4_parse_vdata(&f, cdf.refs[i]);
            if (strcmp(vdata.class_name, "Attr0.0") == 0) f.attributes[f.n_attributes++] = _hdf4_read_attribute(&f, &vdata);
            _hdf4_vdata_free(&vdata);
        }
    }
    _hdf4_vgroup_free(&cdf);
    return f;
}

static inline void hdf4_close(Hdf4File *f) {
    if (f->file) fclose(f->file);
    for (int i = 0; i < f->n_sds; i++) {
        free(f->sds[i].name);
        _hdf4_attributes_free(f->sds[i].attributes, f->sds[i].n_attributes);
    }
    free(f->sds);
    for (int i = 0; i < f->n_vdata; i++) _hdf4_vdata_free(&f->vdata[i]);
    free(f->vdata);
    _hdf4_attributes_free(f->attributes, f->n_attributes);
    free(f->dds);
    memset(f, 0, sizeof *f);
}

/* Index of the SDS called name, or -1 if there is none. Names need not be
   unique in HDF4, and a name held by several SDSs asserts: read those by
   index. */
static inline int hdf4_find_sds(const Hdf4File *f, const char *name) {
    int found = -1;
    for (int i = 0; i < f->n_sds; i++)
        if (strcmp(f->sds[i].name, name) == 0) {
            assert(found < 0 && "hdf4: several SDSs have this name; read them by index");
            found = i;
        }
    return found;
}

static inline int hdf4_find_vdata(const Hdf4File *f, const char *name) {
    int found = -1;
    for (int i = 0; i < f->n_vdata; i++)
        if (strcmp(f->vdata[i].name, name) == 0) {
            assert(found < 0 && "hdf4: several vdatas have this name; read them by index");
            found = i;
        }
    return found;
}

static inline size_t _hdf4_sds_count(const Hdf4Sds *sds) {
    size_t n = 1;
    for (int k = 0; k < sds->rank; k++) n = _hdf4_mul(n, (size_t)sds->shape[k]);
    assert(n <= INT_MAX && "hdf4: SDS with more than 2^31 - 1 elements, which a Tensor cannot index");
    return n;
}

/* Copies the chunks of a chunked SDS into raw, which holds the whole
   array in the file's byte order. The header gives the chunk lengths, the
   fill value of a chunk never written and the vdata that lists the
   chunks: per chunk its position in chunk units and the tag and reference
   of its data, a full chunk even at the edge of the array. */
static inline void _hdf4_read_chunks(const Hdf4File *f, const Hdf4Sds *sds, unsigned char *raw) {
    int width = _hdf4_type_width(sds->number_type);
    const Hdf4DataDescriptor *descriptor = _hdf4_find_dd(f, _HDF4_TAG_SD, (unsigned)sds->_data_ref);
    unsigned char *header = _hdf4_read_dd(f, descriptor);
    _Hdf4Cursor cursor = { header, header + descriptor->length };
    _hdf4_take(&cursor, 2 + 4);
    unsigned version = *_hdf4_take(&cursor, 1);
    assert(version == 0 && "hdf4: chunked-element header version not supported");
    (void)version;
    _hdf4_take(&cursor, 4 + 4);
    int64_t chunk_elements = _hdf4_s32(_hdf4_take(&cursor, 4));
    int nt_size = _hdf4_s32(_hdf4_take(&cursor, 4));
    _hdf4_take(&cursor, 2);
    unsigned table_ref = _hdf4_take_u16(&cursor);
    _hdf4_take(&cursor, 4);
    int ndims = _hdf4_s32(_hdf4_take(&cursor, 4));
    assert(ndims == sds->rank && nt_size == width && "hdf4: chunked-element header disagrees with the SDS");
    (void)nt_size;
    int chunk_length[TENSOR_MAX_NDIM];
    for (int k = 0; k < ndims; k++) {
        _hdf4_take(&cursor, 8);
        chunk_length[k] = _hdf4_s32(_hdf4_take(&cursor, 4));
        assert(chunk_length[k] > 0 && "hdf4: non-positive chunk length");
    }
    int fill_len = _hdf4_s32(_hdf4_take(&cursor, 4));
    const unsigned char *fill = _hdf4_take(&cursor, (size_t)fill_len);
    size_t total = _hdf4_sds_count(sds);
    if (fill_len == width)
        for (size_t i = 0; i < total; i++) memcpy(raw + i * (size_t)width, fill, (size_t)width);

    Hdf4Vdata table = _hdf4_parse_vdata(f, table_ref);
    assert(_hdf4_class_is(table.class_name, "_HDF_CHK_TBL_") && "hdf4: chunk table has the wrong class");
    int origin_field = -1, tag_field = -1, ref_field = -1;
    size_t offsets[3] = { 0, 0, 0 }, offset = 0;
    for (int j = 0; j < table.n_fields; j++) {
        if (strcmp(table.field_names[j], "origin") == 0) { origin_field = j; offsets[0] = offset; }
        if (strcmp(table.field_names[j], "chk_tag") == 0) { tag_field = j; offsets[1] = offset; }
        if (strcmp(table.field_names[j], "chk_ref") == 0) { ref_field = j; offsets[2] = offset; }
        offset += _hdf4_field_size(&table, j);
    }
    assert(origin_field >= 0 && tag_field >= 0 && ref_field >= 0 && table.field_orders[origin_field] == ndims &&
           "hdf4: chunk table lacks origin, chk_tag or chk_ref");
    size_t record_size = _hdf4_record_size(&table);
    unsigned char *records = _hdf4_vdata_records(f, &table);

    /* The copy below walks a chunk by its chunk lengths, so the declared
       chunk size has to be their product. */
    size_t chunk_product = 1;
    for (int k = 0; k < ndims; k++) chunk_product = _hdf4_mul(chunk_product, (size_t)chunk_length[k]);
    assert(chunk_elements >= 0 && (size_t)chunk_elements == chunk_product && "hdf4: chunk size is not the product of the chunk lengths");
    size_t chunk_bytes = _hdf4_mul(chunk_product, (size_t)width);
    size_t array_stride[TENSOR_MAX_NDIM], chunk_stride[TENSOR_MAX_NDIM];
    array_stride[ndims - 1] = (size_t)width;
    chunk_stride[ndims - 1] = (size_t)width;
    for (int k = ndims - 2; k >= 0; k--) {
        array_stride[k] = array_stride[k + 1] * (size_t)sds->shape[k + 1];
        chunk_stride[k] = chunk_stride[k + 1] * (size_t)chunk_length[k + 1];
    }

    for (int record_index = 0; record_index < table.n_records; record_index++) {
        const unsigned char *record = records + (size_t)record_index * record_size;
        int start[TENSOR_MAX_NDIM], extent[TENSOR_MAX_NDIM];
        int inside = 1;
        for (int k = 0; k < ndims; k++) {
            int64_t origin = _hdf4_s32(record + offsets[0] + 4 * (size_t)k);
            int64_t first = origin * chunk_length[k];
            if (origin < 0 || first >= sds->shape[k]) { inside = 0; break; }
            start[k] = (int)first;
            extent[k] = chunk_length[k] < sds->shape[k] - start[k] ? chunk_length[k] : sds->shape[k] - start[k];
        }
        if (!inside) continue;
        unsigned chunk_tag = _hdf4_u16(record + offsets[1]), chunk_ref = _hdf4_u16(record + offsets[2]);
        unsigned char *chunk;
        size_t chunk_len;
        if (!_hdf4_element(f, chunk_tag, chunk_ref, &chunk, &chunk_len)) continue;
        assert(chunk_len >= chunk_bytes && "hdf4: chunk shorter than the chunk size");

        /* Copy one run along the last dimension per position of the
           others, counting through those positions like an odometer. */
        int position[TENSOR_MAX_NDIM] = { 0 };
        size_t run = (size_t)extent[ndims - 1] * (size_t)width;
        for (;;) {
            size_t from = 0, to = (size_t)start[ndims - 1] * (size_t)width;
            for (int k = 0; k < ndims - 1; k++) {
                from += (size_t)position[k] * chunk_stride[k];
                to += (size_t)(start[k] + position[k]) * array_stride[k];
            }
            memcpy(raw + to, chunk + from, run);
            int k = ndims - 2;
            while (k >= 0 && ++position[k] == extent[k]) position[k--] = 0;
            if (k < 0) break;
        }
        free(chunk);
    }
    free(records);
    _hdf4_vdata_free(&table);
    free(header);
}

/* Writes the fill value over bytes from to end of raw, continuing its
   pattern: byte p gets byte p % width of the value, so a value cut short
   by the end of the stored data is completed with the fill value's
   remaining bytes. */
static inline void _hdf4_fill_from(unsigned char *raw, size_t from, size_t end, const unsigned char *fill_bytes, int width) {
    size_t p = from;
    while (p < end && p % (size_t)width) {
        raw[p] = fill_bytes[p % (size_t)width];
        p++;
    }
    if (p >= end) return;
    size_t filled = end - p < (size_t)width ? end - p : (size_t)width;
    memcpy(raw + p, fill_bytes, filled);
    /* Each copy doubles the run already filled. */
    while (filled < end - p) {
        size_t n = filled < end - p - filled ? filled : end - p - filled;
        memcpy(raw + p + filled, raw + p, n);
        filled += n;
    }
}

/* The array of an SDS in the file's byte order. Values never written are
   the fill value, as the library reads them: the _FillValue attribute if
   the SDS has one, the library's default for the number type otherwise,
   and for a chunked SDS the fill value its chunk header records. */
static inline unsigned char *_hdf4_sds_raw(const Hdf4File *f, const Hdf4Sds *sds) {
    int width = _hdf4_type_width(sds->number_type);
    size_t total = _hdf4_sds_count(sds);
    size_t bytes = _hdf4_mul(total, (size_t)width);

    const Hdf4Attribute *fill_attribute = hdf4_find_attribute(sds->attributes, sds->n_attributes, "_FillValue");
    double fill = fill_attribute && fill_attribute->values && fill_attribute->count > 0
                      ? fill_attribute->values[0] : _hdf4_default_fill(sds->number_type);
    unsigned char fill_bytes[8];
    _hdf4_encode_value(sds->number_type, sds->_little_endian, fill, fill_bytes);

    const Hdf4DataDescriptor *descriptor =
        sds->_data_ref && total ? _hdf4_find_dd(f, _HDF4_TAG_SD, (unsigned)sds->_data_ref) : NULL;
    if (descriptor && descriptor->offset >= 0 && descriptor->length > 0 && !_hdf4_is_special_tag(descriptor->tag)) {
        /* A contiguous element is read straight into the array, and only
           what it does not cover gets the fill value. */
        assert(descriptor->offset + descriptor->length <= f->file_size && "hdf4: element lies outside the file (truncated or corrupt)");
        unsigned char *raw = (unsigned char*)_hdf4_alloc(bytes);
        size_t stored = (size_t)descriptor->length < bytes ? (size_t)descriptor->length : bytes;
        int seek_ok = fseek(f->file, (long)descriptor->offset, SEEK_SET) == 0;
        assert(seek_ok && "hdf4: seek failed");
        size_t got = fread(raw, 1, stored, f->file);
        assert(got == stored && "hdf4: short read");
        (void)seek_ok; (void)got;
        _hdf4_fill_from(raw, stored, bytes, fill_bytes, width);
        return raw;
    }
    if (descriptor && _hdf4_is_special_tag(descriptor->tag) &&
        _hdf4_special_kind(f, _HDF4_TAG_SD, (unsigned)sds->_data_ref) == _HDF4_SPECIAL_CHUNKED) {
        unsigned char *raw = (unsigned char*)_hdf4_alloc(bytes);
        _hdf4_fill_from(raw, 0, bytes, fill_bytes, width);
        _hdf4_read_chunks(f, sds, raw);
        return raw;
    }
    unsigned char *data;
    size_t len;
    if (descriptor && _hdf4_element(f, _HDF4_TAG_SD, (unsigned)sds->_data_ref, &data, &len)) {
        if (len < bytes) {
            data = (unsigned char*)realloc(data, bytes + 1);
            assert(data && "hdf4: cannot allocate the size the file declares");
            _hdf4_fill_from(data, len, bytes, fill_bytes, width);
        }
        return data;
    }
    unsigned char *raw = (unsigned char*)_hdf4_alloc(bytes);
    _hdf4_fill_from(raw, 0, bytes, fill_bytes, width);
    return raw;
}

/* Reads SDS number index as a Tensor of its rank and shape. */
static inline Tensor tensor_read_hdf4_sds(const Hdf4File *f, int index) {
    assert(index >= 0 && index < f->n_sds && "hdf4: SDS index out of range");
    const Hdf4Sds *sds = &f->sds[index];
    _hdf4_check_type_fits_mreal(sds->number_type);
    unsigned char *raw = _hdf4_sds_raw(f, sds);
    /* Every element is written below, so the tensor is not zeroed first,
       and its allocation is checked since the shape came from the file. */
    Tensor t = _tensor_new_uninit(sds->rank, sds->shape);
    assert(t.d && "hdf4: cannot allocate the size the file declares");
    _hdf4_to_mreal(t.d, raw, _hdf4_sds_count(sds), sds->number_type, sds->_little_endian);
    free(raw);
    return t;
}

/* Reads SDS number index, of rank 1 or 2, as a DataFrame: a rank-1 SDS is
   one column named after the SDS, the columns of a rank-2 SDS are named
   col0, col1, ... as the .npy reader names them. A higher rank asserts; read
   it with tensor_read_hdf4_sds. */
static inline DataFrame df_read_hdf4_sds(const Hdf4File *f, int index) {
    assert(index >= 0 && index < f->n_sds && "hdf4: SDS index out of range");
    const Hdf4Sds *sds = &f->sds[index];
    assert(sds->rank <= 2 && "hdf4: a DataFrame holds an SDS of rank 1 or 2; use tensor_read_hdf4_sds");
    Tensor t = tensor_read_hdf4_sds(f, index);
    int rows = sds->shape[0], cols = sds->rank == 2 ? sds->shape[1] : 1;
    Mat m = { rows, cols, cols, t.d };
    DataFrame df;
    if (sds->rank == 1) {
        const char *names[1] = { sds->name };
        df = df_from_matrix(m, names);
    } else {
        df = df_from_matrix(m, NULL);
    }
    tensor_free(t);
    return df;
}

/* Reads vdata number index as a DataFrame, one column per field in field
   order. A numeric field of order 1 is a numeric column named after the
   field; one of order k > 1 is k columns named field_0 to field_{k-1}. A
   character field is a string column, each value its bytes up to the
   first NUL. A character field named HDF4_ROW_NAMES_FIELD becomes the row
   names, as hdf4_write_vdata writes them. */
static inline DataFrame df_read_hdf4_vdata(const Hdf4File *f, int index) {
    assert(index >= 0 && index < f->n_vdata && "hdf4: vdata index out of range");
    const Hdf4Vdata *vdata = &f->vdata[index];
    int rows = vdata->n_records;
    int n_numeric = 0;
    for (int j = 0; j < vdata->n_fields; j++) {
        _hdf4_field_size(vdata, j);
        if (!_hdf4_is_text_type(vdata->field_types[j])) {
            _hdf4_check_type_fits_mreal(vdata->field_types[j]);
            n_numeric += vdata->field_orders[j];
        }
    }
    unsigned char *records = _hdf4_vdata_records(f, vdata);
    size_t record_size = _hdf4_record_size(vdata);

    DataFrame df = df_new(rows);
    /* Every element of the numeric block is written below, so it is not
       zeroed first. */
    if (n_numeric > 0) df.numeric = _mat_alloc(rows, n_numeric);
    df.numeric.c = n_numeric;
    int numeric_col = 0;
    size_t offset = 0;
    for (int j = 0; j < vdata->n_fields; j++) {
        int type = vdata->field_types[j];
        int width = _hdf4_type_width(type);
        int order = vdata->field_orders[j];
        int little = (type & _HDF4_NT_LITTLE_ENDIAN) != 0;
        if (_hdf4_is_text_type(type)) {
            char **values = (char**)malloc(((size_t)rows + 1) * sizeof(char*));
            for (int i = 0; i < rows; i++) {
                const char *at = (const char*)(records + (size_t)i * record_size + offset);
                const char *end = (const char*)memchr(at, '\0', (size_t)order);
                size_t len = end ? (size_t)(end - at) : (size_t)order;
                values[i] = (char*)malloc(len + 1);
                memcpy(values[i], at, len);
                values[i][len] = '\0';
            }
            if (strcmp(vdata->field_names[j], HDF4_ROW_NAMES_FIELD) == 0 && !df.row_names) {
                df.row_names = values;
            } else {
                frame_append_owned_string_col(&df, vdata->field_names[j], values);
            }
        } else {
            for (int element = 0; element < order; element++) {
                if (rows > 0)
                    _hdf4_to_mreal_strided(&AT(df.numeric, 0, numeric_col), (size_t)df.numeric.stride,
                                           records + offset + (size_t)element * (size_t)width, record_size, (size_t)rows,
                                           type, little);
                if (order == 1) {
                    frame_append_numeric_meta(&df, vdata->field_names[j], numeric_col);
                } else {
                    size_t name_len = strlen(vdata->field_names[j]) + 16;
                    char *name = (char*)malloc(name_len);
                    snprintf(name, name_len, "%s_%d", vdata->field_names[j], element);
                    frame_append_numeric_meta(&df, name, numeric_col);
                    free(name);
                }
                numeric_col++;
            }
        }
        offset += (size_t)width * (size_t)order;
    }
    free(records);
    return df;
}

/* Writing.

   The writer lays a file out as the library does: the magic number, a
   first block of descriptors at offset 4, the elements, and at closing
   any further descriptor blocks, chained from the first. Every element
   gets its own reference number, unique across tags. No version element
   (tag 30) is written; the library reads a file without one. */

#define _HDF4_FIRST_BLOCK_DDS 16
#define _HDF4_MAX_BLOCK_DDS 16384

typedef struct {
    FILE *file;
    char *path;
    Hdf4DataDescriptor *dds;
    int n_dds, cap_dds;
    int64_t end;
    unsigned next_ref;
    uint16_t *cdf_tags, *cdf_refs;
    int n_cdf, cap_cdf;
    int n_dimensions;
} Hdf4Writer;

static inline unsigned _hdf4_new_ref(Hdf4Writer *w) {
    assert(w->next_ref <= 0xFFFF && "hdf4: more than 65535 elements in one file");
    return w->next_ref++;
}

static inline void _hdf4_put_element(Hdf4Writer *w, unsigned tag, unsigned ref, const unsigned char *bytes, size_t len) {
    assert(w->end + (int64_t)len <= 0x7FFFFFFF && "hdf4: file would exceed 2 GiB, the limit of 32-bit offsets");
    if (w->n_dds == w->cap_dds) {
        w->cap_dds = w->cap_dds ? 2 * w->cap_dds : 64;
        w->dds = (Hdf4DataDescriptor*)realloc(w->dds, (size_t)w->cap_dds * sizeof(Hdf4DataDescriptor));
    }
    Hdf4DataDescriptor *descriptor = &w->dds[w->n_dds++];
    descriptor->tag = (uint16_t)tag;
    descriptor->ref = (uint16_t)ref;
    descriptor->offset = w->end;
    descriptor->length = (int64_t)len;
    fseek(w->file, (long)w->end, SEEK_SET);
    size_t written = len ? fwrite(bytes, 1, len, w->file) : 0;
    assert(written == len && "hdf4: write failed");
    (void)written;
    w->end += (int64_t)len;
}

static inline void _hdf4_add_to_cdf(Hdf4Writer *w, unsigned tag, unsigned ref) {
    if (w->n_cdf == w->cap_cdf) {
        w->cap_cdf = w->cap_cdf ? 2 * w->cap_cdf : 16;
        w->cdf_tags = (uint16_t*)realloc(w->cdf_tags, (size_t)w->cap_cdf * sizeof(uint16_t));
        w->cdf_refs = (uint16_t*)realloc(w->cdf_refs, (size_t)w->cap_cdf * sizeof(uint16_t));
    }
    w->cdf_tags[w->n_cdf] = (uint16_t)tag;
    w->cdf_refs[w->n_cdf] = (uint16_t)ref;
    w->n_cdf++;
}

/* A vgroup record in the version 3 layout, with the unfilled byte the
   library counts at its end. */
static inline void _hdf4_put_vgroup(Hdf4Writer *w, unsigned ref, const char *name, const char *class_name,
                                    int n, const uint16_t *tags, const uint16_t *refs) {
    size_t name_len = strlen(name), class_len = strlen(class_name);
    assert(name_len <= 0xFFFF && class_len <= 0xFFFF && n <= 0xFFFF && "hdf4: vgroup name or member count too large");
    size_t size = 2 + 4 * (size_t)n + 2 + name_len + 2 + class_len + 4 + 4 + 1;
    unsigned char *buf = (unsigned char*)calloc(size, 1);
    unsigned char *p = buf;
    _hdf4_put_u16(p, (unsigned)n); p += 2;
    for (int i = 0; i < n; i++) { _hdf4_put_u16(p, tags[i]); p += 2; }
    for (int i = 0; i < n; i++) { _hdf4_put_u16(p, refs[i]); p += 2; }
    _hdf4_put_u16(p, (unsigned)name_len); p += 2;
    memcpy(p, name, name_len); p += name_len;
    _hdf4_put_u16(p, (unsigned)class_len); p += 2;
    memcpy(p, class_name, class_len); p += class_len;
    p += 4; /* extension tag and reference, unused */
    _hdf4_put_u16(p, _HDF4_VSET_VERSION); p += 2;
    p += 2;
    _hdf4_put_element(w, _HDF4_TAG_VG, ref, buf, size);
    free(buf);
}

/* A vdata header in the version 3 layout, fully interlaced, and its
   records when there are any. */
static inline void _hdf4_put_vdata(Hdf4Writer *w, unsigned ref, const char *name, const char *class_name, int n_records,
                                   int n_fields, const char *const *field_names, const int *types, const int *orders,
                                   const unsigned char *records) {
    size_t name_len = strlen(name), class_len = strlen(class_name);
    assert(name_len <= _HDF4_VDATA_NAME_MAX && class_len <= _HDF4_VDATA_NAME_MAX &&
           "hdf4: vdata name and class are limited to 64 characters");
    size_t size = 2 + 4 + 2 + 2 + 8 * (size_t)n_fields + 2 + name_len + 2 + class_len + 4 + 4 + 4 + 1;
    size_t record_size = 0;
    for (int j = 0; j < n_fields; j++) {
        size_t field_len = strlen(field_names[j]);
        assert(field_len <= _HDF4_FIELD_NAME_MAX && "hdf4: vdata field names are limited to 128 characters");
        size += 2 + field_len;
        assert(orders[j] >= 1 && orders[j] <= 0xFFFF && "hdf4: field order outside 1 to 65535");
        record_size += (size_t)_hdf4_type_width(types[j]) * (size_t)orders[j];
    }
    assert(record_size <= 0xFFFF && "hdf4: vdata record larger than 65535 bytes");
    unsigned char *buf = (unsigned char*)calloc(size, 1);
    unsigned char *p = buf;
    _hdf4_put_u16(p, _HDF4_FULL_INTERLACE); p += 2;
    _hdf4_put_u32(p, (uint32_t)n_records); p += 4;
    _hdf4_put_u16(p, (unsigned)record_size); p += 2;
    _hdf4_put_u16(p, (unsigned)n_fields); p += 2;
    for (int j = 0; j < n_fields; j++) { _hdf4_put_u16(p, (unsigned)types[j]); p += 2; }
    for (int j = 0; j < n_fields; j++) {
        _hdf4_put_u16(p, (unsigned)(_hdf4_type_width(types[j]) * orders[j])); p += 2;
    }
    size_t offset = 0;
    for (int j = 0; j < n_fields; j++) {
        _hdf4_put_u16(p, (unsigned)offset); p += 2;
        offset += (size_t)_hdf4_type_width(types[j]) * (size_t)orders[j];
    }
    for (int j = 0; j < n_fields; j++) { _hdf4_put_u16(p, (unsigned)orders[j]); p += 2; }
    for (int j = 0; j < n_fields; j++) {
        size_t field_len = strlen(field_names[j]);
        _hdf4_put_u16(p, (unsigned)field_len); p += 2;
        memcpy(p, field_names[j], field_len); p += field_len;
    }
    _hdf4_put_u16(p, (unsigned)name_len); p += 2;
    memcpy(p, name, name_len); p += name_len;
    _hdf4_put_u16(p, (unsigned)class_len); p += 2;
    memcpy(p, class_name, class_len); p += class_len;
    p += 4; /* extension tag and reference, unused */
    /* The version and the further field appear twice, the second pair
       being the one the library reads first. */
    _hdf4_put_u16(p, _HDF4_VSET_VERSION); p += 2;
    p += 2;
    _hdf4_put_u16(p, _HDF4_VSET_VERSION); p += 2;
    p += 2;
    _hdf4_put_element(w, _HDF4_TAG_VH, ref, buf, size);
    free(buf);
    if (n_records > 0) {
        _hdf4_put_element(w, _HDF4_TAG_VS, ref, records, record_size * (size_t)n_records);
    } else {
        /* The library opens the records element of every vdata it reads,
           and writes one with offset and length -1 for a vdata without
           records. */
        _hdf4_put_element(w, _HDF4_TAG_VS, ref, NULL, 0);
        w->dds[w->n_dds - 1].offset = -1;
        w->dds[w->n_dds - 1].length = -1;
    }
}

/* Creates an HDF4 file for writing; nothing is complete until
   hdf4_writer_close. */
static inline Hdf4Writer hdf4_writer_create(const char *path) {
    Hdf4Writer w;
    memset(&w, 0, sizeof w);
    w.file = fopen(path, "wb");
    assert(w.file && "hdf4: cannot create file");
    w.path = frame_strdup(path);
    w.next_ref = 1;
    size_t header_size = 4 + _HDF4_BLOCK_HEADER_SIZE + (size_t)_HDF4_FIRST_BLOCK_DDS * _HDF4_DD_SIZE;
    unsigned char *header = (unsigned char*)calloc(header_size, 1);
    _hdf4_put_u32(header, _HDF4_MAGIC);
    size_t written = fwrite(header, 1, header_size, w.file);
    assert(written == header_size && "hdf4: write failed");
    (void)written;
    free(header);
    w.end = (int64_t)header_size;
    return w;
}

static inline int _hdf4_mreal_type(void) {
    return sizeof(mreal) == sizeof(double) ? HDF4_NT_FLOAT64 : HDF4_NT_FLOAT32;
}

/* Stores an mreal big-endian from its bits. Going through double would
   flush a float subnormal to zero under -ffast-math. */
static inline void _hdf4_encode_mreal(mreal value, unsigned char *p) {
    if (sizeof(mreal) == sizeof(float)) {
        uint32_t bits;
        memcpy(&bits, &value, sizeof bits);
        _hdf4_store_bits(p, bits, 4, 0);
    } else {
        uint64_t bits;
        memcpy(&bits, &value, sizeof bits);
        _hdf4_store_bits(p, bits, 8, 0);
    }
}

/* Writes t as an SDS called name, of number type float32 in a float build
   and float64 in a double build, big-endian, contiguous. With deflate set
   the array is stored deflate-compressed at level 6, as SDsetcompress
   stores it. Each dimension gets its own dimension vgroup, named fakeDim0,
   fakeDim1, ... in the order written, as the library names a dimension
   the caller has not named. Every dimension must be at least 1. */
static inline void hdf4_write_sds(Hdf4Writer *w, const char *name, Tensor t, int deflate) {
    assert(t.ndim >= 1 && "hdf4: an SDS has rank at least 1");
    size_t total = 1;
    for (int k = 0; k < t.ndim; k++) {
        assert(t.shape[k] >= 1 && "hdf4: every SDS dimension must be at least 1");
        total *= (size_t)t.shape[k];
    }
    int type = _hdf4_mreal_type();
    int width = _hdf4_type_width(type);

    uint16_t member_tags[TENSOR_MAX_NDIM + 6], member_refs[TENSOR_MAX_NDIM + 6];
    int n_members = 0;
    for (int k = 0; k < t.ndim; k++) {
        char dim_name[32];
        snprintf(dim_name, sizeof dim_name, "fakeDim%d", w->n_dimensions++);
        unsigned vdata_ref = _hdf4_new_ref(w);
        unsigned char size_bytes[4];
        _hdf4_put_u32(size_bytes, (uint32_t)t.shape[k]);
        const char *field[1] = { "Values" };
        int field_type[1] = { HDF4_NT_INT32 }, field_order[1] = { 1 };
        _hdf4_put_vdata(w, vdata_ref, dim_name, "DimVal0.1", 1, 1, field, field_type, field_order, size_bytes);
        unsigned dim_ref = _hdf4_new_ref(w);
        uint16_t vdata_tag16 = _HDF4_TAG_VH, vdata_ref16 = (uint16_t)vdata_ref;
        _hdf4_put_vgroup(w, dim_ref, dim_name, "Dim0.0", 1, &vdata_tag16, &vdata_ref16);
        _hdf4_add_to_cdf(w, _HDF4_TAG_VG, dim_ref);
        member_tags[n_members] = _HDF4_TAG_VG;
        member_refs[n_members++] = (uint16_t)dim_ref;
    }

    unsigned kind_ref = _hdf4_new_ref(w);
    {
        const char *field[1] = { "SDS variable" };
        int field_type[1] = { HDF4_NT_FLOAT32 }, field_order[1] = { 1 };
        _hdf4_put_vdata(w, kind_ref, "", "SDSVar", 0, 1, field, field_type, field_order, NULL);
    }
    member_tags[n_members] = _HDF4_TAG_VH;
    member_refs[n_members++] = (uint16_t)kind_ref;

    unsigned char *raw = (unsigned char*)malloc(total * (size_t)width + 1);
    int index[TENSOR_MAX_NDIM] = { 0 };
    for (size_t i = 0; i < total; i++) {
        size_t at = 0;
        for (int k = 0; k < t.ndim; k++) at += (size_t)index[k] * (size_t)t.stride[k];
        _hdf4_encode_mreal(t.d[at], raw + i * (size_t)width);
        for (int k = t.ndim - 1; k >= 0 && ++index[k] == t.shape[k]; k--) index[k] = 0;
    }
    unsigned data_ref = _hdf4_new_ref(w);
    size_t raw_len = total * (size_t)width;
    assert(raw_len <= 0x7FFFFFFF && "hdf4: SDS larger than 2 GiB");
    if (deflate) {
        size_t stream_len;
        unsigned char *stream = gzip_deflate_zlib(raw, raw_len, &stream_len);
        unsigned comp_ref = _hdf4_new_ref(w);
        unsigned char header[16] = { 0 };
        _hdf4_put_u16(header, _HDF4_SPECIAL_COMPRESSED);
        _hdf4_put_u32(header + 4, (uint32_t)raw_len);
        _hdf4_put_u16(header + 8, comp_ref);
        _hdf4_put_u16(header + 12, _HDF4_CODER_DEFLATE);
        _hdf4_put_u16(header + 14, GZIP_LEVEL_DEFAULT);
        _hdf4_put_element(w, _HDF4_TAG_SD | _HDF4_SPECIAL_BIT, data_ref, header, sizeof header);
        _hdf4_put_element(w, _HDF4_TAG_COMPRESSED, comp_ref, stream, stream_len);
        free(stream);
    } else {
        _hdf4_put_element(w, _HDF4_TAG_SD, data_ref, raw, raw_len);
    }
    free(raw);
    member_tags[n_members] = _HDF4_TAG_SD;
    member_refs[n_members++] = (uint16_t)data_ref;

    unsigned nt_ref = _hdf4_new_ref(w);
    unsigned char number_type_record[4] = { 1, (unsigned char)type, (unsigned char)(width * 8), _HDF4_NT_CLASS_IEEE };
    _hdf4_put_element(w, _HDF4_TAG_NT, nt_ref, number_type_record, sizeof number_type_record);
    member_tags[n_members] = _HDF4_TAG_NT;
    member_refs[n_members++] = (uint16_t)nt_ref;

    /* The dimension record: rank, the dimensions, then the number type of
       the data and of one scale per dimension, as the library writes it
       whether or not the scales exist. */
    size_t dimension_record_len = 2 + 4 * (size_t)t.ndim + 4 * ((size_t)t.ndim + 1);
    unsigned char *dimension_record = (unsigned char*)malloc(dimension_record_len);
    _hdf4_put_u16(dimension_record, (unsigned)t.ndim);
    for (int k = 0; k < t.ndim; k++) _hdf4_put_u32(dimension_record + 2 + 4 * k, (uint32_t)t.shape[k]);
    for (int k = 0; k <= t.ndim; k++) {
        _hdf4_put_u16(dimension_record + 2 + 4 * t.ndim + 4 * k, _HDF4_TAG_NT);
        _hdf4_put_u16(dimension_record + 2 + 4 * t.ndim + 4 * k + 2, nt_ref);
    }
    _hdf4_put_element(w, _HDF4_TAG_SDD, nt_ref, dimension_record, dimension_record_len);
    free(dimension_record);
    member_tags[n_members] = _HDF4_TAG_SDD;
    member_refs[n_members++] = (uint16_t)nt_ref;

    /* The numeric data group, for readers of the HDF 3 interface: the
       data, number type and dimension record, and a marker tag (721) the
       library adds to tell a group written for an SDS. */
    unsigned ndg_ref = _hdf4_new_ref(w);
    unsigned char data_group[16];
    unsigned ndg_tags[4] = { _HDF4_TAG_SD, _HDF4_TAG_NT, _HDF4_TAG_SDD, _HDF4_TAG_NDG_MARKER };
    unsigned ndg_refs[4] = { data_ref, nt_ref, nt_ref, nt_ref };
    for (int k = 0; k < 4; k++) {
        _hdf4_put_u16(data_group + 4 * k, ndg_tags[k]);
        _hdf4_put_u16(data_group + 4 * k + 2, ndg_refs[k]);
    }
    _hdf4_put_element(w, _HDF4_TAG_NDG, ndg_ref, data_group, sizeof data_group);
    member_tags[n_members] = _HDF4_TAG_NDG;
    member_refs[n_members++] = (uint16_t)ndg_ref;

    unsigned var_ref = _hdf4_new_ref(w);
    _hdf4_put_vgroup(w, var_ref, name, "Var0.0", n_members, member_tags, member_refs);
    _hdf4_add_to_cdf(w, _HDF4_TAG_VG, var_ref);
}

/* Writes df as a vdata called name with an empty class: one field per
   column, numeric columns as float32 in a float build and float64 in a
   double build, string columns as character fields as wide as their
   longest value (at least 1), and the row names, when df has them, as one
   more character field called HDF4_ROW_NAMES_FIELD. */
static inline void hdf4_write_vdata(Hdf4Writer *w, const char *name, const DataFrame *df) {
    int n_fields = df->n_cols + (df->row_names ? 1 : 0);
    assert(n_fields >= 1 && "hdf4: a vdata needs at least one field");
    const char **field_names = (const char**)malloc((size_t)n_fields * sizeof(char*));
    int *types = (int*)malloc((size_t)n_fields * sizeof(int));
    int *orders = (int*)malloc((size_t)n_fields * sizeof(int));
    char ***strings = (char***)malloc((size_t)n_fields * sizeof(char**));
    int *numeric_index = (int*)malloc((size_t)n_fields * sizeof(int));
    for (int j = 0; j < df->n_cols; j++) {
        field_names[j] = df->columns[j].name;
        assert(strcmp(field_names[j], HDF4_ROW_NAMES_FIELD) != 0 && "hdf4: a column name is reserved for row names");
        if (df->columns[j].type == COL_NUMERIC) {
            types[j] = _hdf4_mreal_type();
            orders[j] = 1;
            strings[j] = NULL;
            numeric_index[j] = df->columns[j].index;
        } else {
            types[j] = HDF4_NT_CHAR8;
            strings[j] = df->string_cols[df->columns[j].index];
            numeric_index[j] = -1;
        }
    }
    if (df->row_names) {
        field_names[n_fields - 1] = HDF4_ROW_NAMES_FIELD;
        types[n_fields - 1] = HDF4_NT_CHAR8;
        strings[n_fields - 1] = df->row_names;
        numeric_index[n_fields - 1] = -1;
    }
    size_t record_size = 0;
    for (int j = 0; j < n_fields; j++) {
        if (strings[j]) {
            size_t longest = 1;
            for (int i = 0; i < df->r; i++) {
                size_t len = strlen(strings[j][i]);
                if (len > longest) longest = len;
            }
            assert(longest <= 0xFFFF && "hdf4: string longer than 65535 bytes");
            orders[j] = (int)longest;
        }
        record_size += (size_t)_hdf4_type_width(types[j]) * (size_t)orders[j];
    }

    unsigned char *records = (unsigned char*)calloc(record_size * (size_t)df->r + 1, 1);
    for (int i = 0; i < df->r; i++) {
        unsigned char *p = records + (size_t)i * record_size;
        for (int j = 0; j < n_fields; j++) {
            if (strings[j]) {
                memcpy(p, strings[j][i], strlen(strings[j][i]));
            } else {
                _hdf4_encode_mreal(AT(df->numeric, i, numeric_index[j]), p);
            }
            p += (size_t)_hdf4_type_width(types[j]) * (size_t)orders[j];
        }
    }
    unsigned ref = _hdf4_new_ref(w);
    _hdf4_put_vdata(w, ref, name, "", df->r, n_fields, field_names, types, orders, records);
    free(records);
    free(field_names); free(types); free(orders); free(strings); free(numeric_index);
}

static inline void _hdf4_encode_dd(unsigned char *entry, const Hdf4DataDescriptor *descriptor) {
    _hdf4_put_u16(entry, descriptor->tag);
    _hdf4_put_u16(entry + 2, descriptor->ref);
    _hdf4_put_u32(entry + 4, (uint32_t)(int32_t)descriptor->offset);
    _hdf4_put_u32(entry + 8, (uint32_t)(int32_t)descriptor->length);
}

static inline void _hdf4_encode_null_dd(unsigned char *entry) {
    _hdf4_put_u16(entry, _HDF4_TAG_NULL);
    _hdf4_put_u16(entry + 2, 0);
    _hdf4_put_u32(entry + 4, 0xFFFFFFFFu);
    _hdf4_put_u32(entry + 8, 0xFFFFFFFFu);
}

/* Writes the vgroup of class "CDF0.0", which lists the dimensions and
   SDSs and is named after the file as the library names it, then every
   descriptor, and closes the file. */
static inline void hdf4_writer_close(Hdf4Writer *w) {
    unsigned cdf_ref = _hdf4_new_ref(w);
    _hdf4_put_vgroup(w, cdf_ref, w->path, "CDF0.0", w->n_cdf, w->cdf_tags, w->cdf_refs);

    int in_first = w->n_dds < _HDF4_FIRST_BLOCK_DDS ? w->n_dds : _HDF4_FIRST_BLOCK_DDS;
    int remaining = w->n_dds - in_first;
    int64_t next_block = remaining > 0 ? w->end : 0;

    unsigned char first[_HDF4_BLOCK_HEADER_SIZE + _HDF4_FIRST_BLOCK_DDS * _HDF4_DD_SIZE];
    _hdf4_put_u16(first, _HDF4_FIRST_BLOCK_DDS);
    _hdf4_put_u32(first + 2, (uint32_t)next_block);
    for (int i = 0; i < _HDF4_FIRST_BLOCK_DDS; i++) {
        unsigned char *entry = first + _HDF4_BLOCK_HEADER_SIZE + i * _HDF4_DD_SIZE;
        if (i < in_first) _hdf4_encode_dd(entry, &w->dds[i]);
        else _hdf4_encode_null_dd(entry);
    }
    fseek(w->file, 4, SEEK_SET);
    size_t written = fwrite(first, 1, sizeof first, w->file);
    assert(written == sizeof first && "hdf4: write failed");

    int done = in_first;
    int64_t at = w->end;
    while (done < w->n_dds) {
        int count = w->n_dds - done < _HDF4_MAX_BLOCK_DDS ? w->n_dds - done : _HDF4_MAX_BLOCK_DDS;
        size_t block_size = _HDF4_BLOCK_HEADER_SIZE + (size_t)count * _HDF4_DD_SIZE;
        int64_t following = done + count < w->n_dds ? at + (int64_t)block_size : 0;
        assert(following <= 0x7FFFFFFF && "hdf4: file would exceed 2 GiB, the limit of 32-bit offsets");
        unsigned char *block = (unsigned char*)malloc(block_size);
        _hdf4_put_u16(block, (unsigned)count);
        _hdf4_put_u32(block + 2, (uint32_t)following);
        for (int i = 0; i < count; i++) _hdf4_encode_dd(block + _HDF4_BLOCK_HEADER_SIZE + (size_t)i * _HDF4_DD_SIZE, &w->dds[done + i]);
        fseek(w->file, (long)at, SEEK_SET);
        written = fwrite(block, 1, block_size, w->file);
        assert(written == block_size && "hdf4: write failed");
        free(block);
        done += count;
        at += (int64_t)block_size;
    }
    (void)written;
    fclose(w->file);
    free(w->path);
    free(w->dds);
    free(w->cdf_tags);
    free(w->cdf_refs);
    memset(w, 0, sizeof *w);
}

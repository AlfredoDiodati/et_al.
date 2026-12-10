# frame/hdf4.h - HDF4 reader and writer

## Overview

**Installation tier:** core (see `docs/CONTRIBUTING.md`): a data-loading primitive, not a model.

`frame/hdf4.h` reads the scientific data sets (SDS) and vdatas of an HDF4 file into a `Tensor` or a `DataFrame`, and writes them back. HDF4 is the format of The HDF Group's HDF library up to version 4.x (files usually named `.hdf`, `.h4` or `.hdf4`). It is unrelated to HDF5: an HDF5 reader cannot open an HDF4 file, whose first four bytes are `0E 03 13 01` instead of HDF5's 8-byte signature.

```
SDS of any rank       ->  tensor_read_hdf4_sds(&f, i)
SDS of rank 1 or 2    ->  df_read_hdf4_sds(&f, i)
vdata (table)         ->  df_read_hdf4_vdata(&f, i)
Tensor                ->  hdf4_write_sds(&w, name, t, deflate)
DataFrame             ->  hdf4_write_vdata(&w, name, &df)
```

It sits above `frame/npy.h`, whose `frame_float32_bits_to_double` and `frame_npy_copy_elements` convert float32 values, and above `frame/gzip.h`, whose zlib-container functions decode and encode deflate-compressed data. A translation unit calling every public function resolves to libc alone (`nm --undefined-only`):

```
aligned_alloc __assert_fail calloc fclose fopen fread free fseek ftell fwrite
malloc memcpy memset qsort realloc snprintf __stack_chk_fail strcmp strlen strncmp
```

The record layouts were written from the source of the HDF4 library, release 4.4.0 (The HDF Group, https://github.com/HDFGroup/hdf4, tag `hdf4.4.0`), which is distributed under a BSD-style license. Its copyright notice, conditions and disclaimer are reproduced at the top of `frame/hdf4.h`, as the license's first condition requires for redistributed source. No code of the library is compiled into et_al.; the library is built only for the comparison suite (see Testing).

## The file and its objects

An HDF4 file is a list of data elements, each named by a 16-bit tag (the kind of object) and a 16-bit reference number. Blocks of data descriptors, chained from offset 4, give each element's offset and length. `hdf4_open` reads every descriptor, sorts them by tag and reference, and builds the list of SDSs, vdatas and file attributes. Data are read only when asked for.

- **SDS**: an n-dimensional array of one number type with named attributes. It is the vgroup of class `Var0.0` listed in the file's vgroup of class `CDF0.0`. `f.sds` is in the order in which the library's `SDselect` numbers them, coordinate variables included, with `is_coordinate` set as `SDiscoordvar` sets it.
- **vdata**: a table of records with named, typed fields, each field holding `order` values per record. `f.vdata` lists every vdata whose class is not one the library creates for its own bookkeeping (`DimVal0.0`, `DimVal0.1`, `Attr0.0`, `SDSVar`, `CoordVar`, `_HDF_CHK_TBL_*`, `RIATTR0.0N`, `RIATTR0.0C`, the same list as the library's `VSisinternal`).
- **attribute**: `Hdf4Attribute`, on an SDS (`s->attributes`) or on the file (`f.attributes`). Numeric values are held as `double`, which represents every HDF4 integer and float type exactly. Character attributes are held as `text`, NUL-terminated, with `count` bytes.

Names need not be unique in HDF4 (an HDF-EOS file with two grids repeats SDS names). `hdf4_find_sds` and `hdf4_find_vdata` return the index of a name, or -1, and assert when the name appears more than once; such objects are read by index.

## API reference

```c
Hdf4File hdf4_open(const char *path);
void hdf4_close(Hdf4File *f);
int hdf4_find_sds(const Hdf4File *f, const char *name);
int hdf4_find_vdata(const Hdf4File *f, const char *name);
const Hdf4Attribute *hdf4_find_attribute(const Hdf4Attribute *attributes, int n_attributes, const char *name);

Tensor tensor_read_hdf4_sds(const Hdf4File *f, int index);
DataFrame df_read_hdf4_sds(const Hdf4File *f, int index);
DataFrame df_read_hdf4_vdata(const Hdf4File *f, int index);

Hdf4Writer hdf4_writer_create(const char *path);
void hdf4_write_sds(Hdf4Writer *w, const char *name, Tensor t, int deflate);
void hdf4_write_vdata(Hdf4Writer *w, const char *name, const DataFrame *df);
void hdf4_writer_close(Hdf4Writer *w);
```

```c
#include <frame/hdf4.h>

Hdf4File f = hdf4_open("MOD08_M3.hdf");
int i = hdf4_find_sds(&f, "Cloud_Fraction_Mean_Mean");
Tensor raw = tensor_read_hdf4_sds(&f, i);
const Hdf4Attribute *scale = hdf4_find_attribute(f.sds[i].attributes, f.sds[i].n_attributes, "scale_factor");
/* raw holds the stored values; scale->values[0] is the calibration factor */
tensor_free(raw);
hdf4_close(&f);
```

The values returned are the stored values. No attribute is applied: `scale_factor`, `add_offset`, `_FillValue` and `valid_range` are returned as attributes for the caller to use.

**From SDS to DataFrame.** A rank-1 SDS becomes one column named after the SDS; a rank-2 SDS becomes its columns, named `col0`, `col1`, ... as `frame/npy.h` names them. A higher rank asserts.

**From vdata to DataFrame.** One column per field, in field order. A numeric field of order 1 is a column named after the field; a numeric field of order k > 1 is k columns named `field_0` to `field_{k-1}`. A character field (`char8` or `uchar8`) of order n is a string column whose values are the n bytes up to the first NUL. A character field named `__row_names__` (`HDF4_ROW_NAMES_FIELD`) becomes the row names, which is how `hdf4_write_vdata` stores them.

**Writing.** `hdf4_write_sds` writes float32 in a float build and float64 in a double build, big-endian, from any strides (a permuted or sliced view is written in row-major order). With `deflate` set, the array is stored deflate-compressed at level 6, as the library's `SDsetcompress` stores it. Each dimension gets its own dimension vgroup named `fakeDim0`, `fakeDim1`, ... in the order written, the names the library gives dimensions the caller did not name. `hdf4_write_vdata` writes a vdata with an empty class, numeric columns as float32 or float64, string columns as character fields as wide as their longest value. Nothing is complete until `hdf4_writer_close`, which writes the `CDF0.0` vgroup (named after the path, as the library names it) and the descriptor blocks.

## Number types and the two builds

| HDF4 type | float build | double build |
|---|---|---|
| `int8`, `uint8`, `int16`, `uint16`, `char8`, `uchar8` | read | read |
| `float32` | read | read, widened exactly |
| `int32`, `uint32`, `float64` | refused (assert) | read |
| `int64`, `uint64`, 16-bit characters | refused | refused |

A float build refuses a type whose values are not all exactly representable as `float`, as `frame/npy.h` refuses `<f8`; rebuild with `-DMAT_DOUBLE`. A `float32` subnormal is widened through `frame_float32_bits_to_double`, which computes it from its fraction because `-ffast-math` flushes it to zero in the conversion instruction (`docs/NPY_DOCUMENTATION.md`). `char8` and `uchar8` SDS values are read as numbers, as their unsigned byte value. Both byte orders are read: big-endian (the HDF default) and little-endian (number types with the `DFNT_LITEND` flag, number-type class 4). The writer writes big-endian and copies `mreal` bits directly, so that a float subnormal is not flushed on the way out.

## Storage read

| storage | SDS | vdata records |
|---|---|---|
| contiguous | yes | yes |
| linked blocks (unlimited dimension grown by appends; vdata written in several calls) | yes | yes |
| compressed: none, run-length, deflate | yes | not produced by the library |
| chunked, each chunk plain or compressed as above | yes | no such layout |
| compressed: n-bit, skipping Huffman, szip, JPEG | refused (assert) | |
| external file (`SPECIAL_EXT`) | refused (assert) | refused |

Elements never written read as the library reads them: the SDS's `_FillValue` attribute if it has one, otherwise the library's default for the number type (`-127`, `129`, `-32767`, `32769`, `-2147483647`, `2147483649`, `9.9692099683868690e+36` for int8 to float64, 0 for characters). A chunk never written reads as the fill value recorded in the chunked element's header. The shape of an SDS comes from its dimension record (tag 701), which the library rewrites at every `SDend` with the current length of an unlimited dimension; a file without one gives the shape through the dimension vgroups.

Every size read from a file is checked before use: products for overflow, allocations for failure, chunk sizes against the chunk lengths, offsets and lengths against the file size. A malformed file stops on an assert, as the other readers in `frame/` do.

## Differences from the library

- **A `uchar8` attribute with several values.** The library writes it with one value per record but reads it back as character data, whose count is the values per record: `SDattrinfo` reports a count of 1 and `SDreadattr` returns the first value. `frame/hdf4.h` returns every stored value as text of `count` bytes. This was found by `make test-hdf4-reference`, which compares the library's value with the first of ours for this case.
- **No version element.** The library writes a version element (tag 30) naming its own release. The writer here writes none, since it is not that library; the library opens such a file and ignores the missing element (`HIread_version`'s result is not checked in `Hopen`).
- **Reference numbers** in written files come from one counter for all tags, where the library keeps separate counters for some tags. Only the pair of tag and reference has to be unique, and both schemes keep it unique.

## Memory ownership

`hdf4_open` returns a handle that owns the open `FILE`, the descriptors and the descriptions; `hdf4_close` frees them. Every `Tensor` and `DataFrame` returned is independent of the handle and freed with `tensor_free` or `df_free`. The writer owns its file until `hdf4_writer_close`.

## Testing

**`tests/correctness/hdf4_correctness.c`** (`make test`, both precisions, no HDF4 library needed):

- `examples/datasets/hdf4_reference_fixtures.hdf` (12 KB) was written by the HDF4 library 4.4.0 through `scripts/hdf4_reference_fixtures.c` (`make hdf4-fixtures`). It holds ten SDSs: contiguous, deflate, run-length, chunked with deflate and unwritten chunks, unlimited dimension written in two appends, never written, little-endian, int32, float64, n-bit. It also holds a coordinate variable, SDS and file attributes, and two vdatas, one fully interlaced and written in two calls, one not interlaced. Every value is a formula of its flat index whose result is exact in binary, so the value the test recomputes is compared bit for bit whatever order or fusion of operations the compiler chooses. int32 and float64 are compared in the double build and must assert in the float build.
- Round trips through the writer, bit for bit: ranks 1 to 8 with random shapes (seed 20261211, 3 files, 40 under `STRESS=1`), plain and deflated, values including NaN, both infinities, -0, the smallest subnormal and the largest finite value. Also covered: a permuted rank-3 view, every other row of a matrix (row stride twice the row length), a one-element SDS, a vdata with string columns, empty strings and row names, a vdata with no rows, and one with row names only. A file of 1700 SDSs has about 17000 descriptors, which fill the first block of 16, a block of 16384 and a third one.
- Refusals in a forked child that must end with SIGABRT: wrong magic number, a file cut after its first descriptor block and one cut in half, a descriptor pointing past the end, a descriptor block with no entries, n-bit data, int32 and float64 in a float build, a rank-3 SDS read as a frame, an index out of range, a name held by two SDSs, a vdata name over 64 characters, an SDS with a zero dimension.
- `STRESS=1`: 500 copies of the fixture with 1 to 8 random bytes replaced (seed 20261211, stream 2), each read entirely in a child limited to 1 GiB of address space. Every child has to finish or stop on an assert. The first version of the reader failed this in 5 of the 500 copies: a corrupted dimension declared an array of 10 GB, the allocation failed, and the copy wrote through the null pointer. With sizes and allocations checked, 0 of the 500 end otherwise.
- Under AddressSanitizer and UndefinedBehaviorSanitizer (`halt_on_error=1`), including the 500 corrupted copies, in both precisions: no report.

**`tests/correctness/hdf4_reference_agreement.c`** (`make test-hdf4-reference`, double build, not part of `make test`). It needs the library, which `bash scripts/install-hdf4-reference.sh [source-directory]` builds into `_temp/hdf4`, with zlib and libjpeg installed. Without an argument the script clones release `hdf4.4.0` from GitHub; it installs cmake with pip into `_temp/venv` when cmake is missing. Random values are drawn over the whole bit range of each type, with the extremes, zero and subnormals often (seed 20261210). Results of `./tests/correctness/hdf4_reference_agreement` on 2026-12-10:

- files written by the library, read by both, compared bit for bit as doubles (the library's float32 converted by integer arithmetic in the test): 120 SDSs covering 10 number types and ranks 1 to 4 (3 rounds of 40), with attributes of every type; 58 SDSs covering every layout of the table above for int16, float64, uint8 and float32 (deflate at levels 1, 5 and 9; chunks of 4 x 3 x 2 and 5 x 7 x 1 on a 13 x 7 x 5 array; partial writes; unlimited dimensions plain and chunked), little-endian int16, uint32, float32 and float64, and a coordinate variable; 3 vdatas with fields of 10 numeric types of orders 1 and 3 and a character field of order 10. 0 differences apart from the `uchar8` attribute count above.
- files written by `frame/hdf4.h`, read by the library: 3 files of 9 SDSs (ranks 1 to 4, plain and deflated, one transposed view) and a vdata with numeric, string and row-name fields. Every value equal, every shape and number type as written.
- with `STRESS=1`: 20 rounds of each random case, 0 differences. Under AddressSanitizer and UndefinedBehaviorSanitizer with leak detection: no report.

## Performance

`tests/performance/bench_hdf4.c` (`make bench-hdf4`, needs the library as above; not part of `bench.sh`) times the same operation through this file and through the HDF4 library 4.4.0, built with CMake's Release flags. The external package is a C library, so the comparison is one C file instead of the `bench_<name>.c` and `bench_<name>.py` pair the Python comparisons use.

- **What is timed:** one complete operation, from opening the file to closing it. Reading one SDS: `hdf4_open`, `tensor_read_hdf4_sds`, `hdf4_close` against `SDstart`, `SDselect`, `SDreaddata`, `SDendaccess`, `SDend`. Reading a vdata: `df_read_hdf4_vdata` against `VSread` into one packed buffer. Writing: `hdf4_write_sds` or `hdf4_write_vdata` against `SDwritedata` or `VSwrite`, each with file creation and closing.
- **Data:** the files read are written once by the library into `out/` and stay in the page cache, so the disk is not measured. Uncompressed arrays hold uniform values on (-1000, 1000) (int16: 30 times that, truncated), seed 20261212. Deflated arrays hold `round(100 sin(i / 50) cos(j / 70)) / 100` at row i and column j, at level 6. The vdata has 4 numeric fields of the build's `mreal` type and an 8-character field.
- **Repetitions:** a timed unit repeats the operation until it lasts at least 20 ms and reads the clock once before and once after. On this machine the clock source is hpet, at about 1.2 us per read, under 0.01% of a unit. 11 pairs run with this file first and 11 with the library first, and the first pair of each batch is discarded. Reported per batch: the median time of each and the median of the per-pair ratios, ours / library. A case whose ratio lies on different sides of 1 in the two batches is marked noise; none was.
- **Before timing**, each case checks that both readers return the same values.

Results on 2026-12-10, AMD Ryzen 7 4800H, gcc 15.2.1, `-O3 -march=native -ffast-math`, ratio ours / library in the two batches, float32 build then float64 build:

| operation | float32 build | float64 build |
|---|---|---|
| read float32 1000 x 1000 contiguous | 2.58, 2.52 | 5.18, 5.07 |
| read float32 4000 x 4000 contiguous | 2.99, 2.98 | 3.65, 3.62 |
| read int16 4000 x 4000 contiguous | 4.09, 4.11 | 4.18, 4.21 |
| read float64 4000 x 4000 contiguous | refused | 2.33, 2.36 |
| read float32 2000 x 2000 deflate | 1.61, 1.60 | 1.81, 1.78 |
| read float32 2000 x 2000, deflated chunks of 250 x 250 | 1.60, 1.61 | 1.78, 1.78 |
| read every SDS of 1000 SDSs of 100 float32 | 0.31, 0.31 | 0.31, 0.31 |
| read vdata, 1000000 rows | 5.71, 5.71 | 4.52, 4.53 |
| write 4000 x 4000 contiguous (`mreal` type) | 1.44, 1.50 | 1.15, 1.18 |
| write 2000 x 2000 deflate (`mreal` type) | 1.33, 1.33 | 1.36, 1.36 |
| write vdata, 1000000 rows | 1.37, 1.29 | 1.12, 1.08 |

Median times per operation, in ms (ours, library), for the first batch of the float32 build:
- 4000 x 4000 float32 read: 81.2 against 27.2.
- deflated 2000 x 2000 read: 25.8 against 16.0.
- the 1000 small SDSs: 4.2 against 13.6.
- vdata read: 60.1 against 10.4.

Every other time is in `out/bench_hdf4_f32_report.txt` and `out/bench_hdf4_f64_report.txt`.

The library is faster on every bulk read, by 1.6 to 5.7 times, and on every write, by 1.1 to 1.5 times. An earlier run the same day, with the same code apart from the column widths of the report, gave ratios within 0.08 of these except int16 read in the float32 build (3.84, 3.75), vdata read in the float64 build (4.96, 5.04), float32 contiguous read in the float64 build at 1000 x 1000 (5.11, 5.30) and vdata write in the float32 build (1.34, 1.38). The largest change of a ratio between the two runs was 11 per cent (vdata read, float64 build, second batch: 5.04 against 4.53), so two versions whose ratios differ by less than that cannot be told apart by one run of this benchmark. This file is faster only on the file of many small SDSs. Part of the read gap is a different amount of output: this file returns `mreal` where the library returns the stored type (for int16, 4 or 8 bytes per value against 2), and a vdata becomes a `DataFrame` with one allocated string per row, where the library fills one packed buffer. Where the rest of the time goes has not been measured; the item is in `docs/PERFORMANCE_BACKLOG.md` (25).

## Known limitations and future work

- **HDF5** is not supported; it is a different format and needs its own reader. A local copy of the HDF5 source was provided as reference for that work.
- Not read: the raster images of the GR and DF24/DFR8 interfaces, annotations, files written only through the HDF 3 SDS interface (no `CDF0.0` vgroup, which asserts), vgroup hierarchy, attributes of vdatas and vgroups, and dimension names and their own attributes.
- Not written: attributes, chunked storage, compression other than deflate, named dimensions and dimension scales.
- An SDS of more than 2^31 - 1 elements asserts, since a `Tensor` indexes with `int` strides. A file cannot exceed 2 GiB, the limit of HDF4's 32-bit offsets.
- Reading is 1.6 to 5.7 times slower than the HDF4 library on bulk data (see Performance); not yet optimized.

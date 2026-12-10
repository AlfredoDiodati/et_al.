#pragma once
#include <stddef.h>

/* The contract between tests/performance/hdf4_candidates.c and the two
   copies of tests/performance/hdf4_arm.c it links against, one compiled
   against a baseline source tree and one against a candidate tree. Each
   copy includes its own tree's headers, which are static inline behind
   #pragma once, so the two cannot share a translation unit; across this
   boundary only paths, scalars and byte buffers pass. */

/* What a call does. The reads read every SDS of the file as a Tensor, or
   every vdata as a DataFrame. The writes write a rows x cols array as one
   SDS, plain or deflated, or a rows-row frame of cols numeric columns and
   one string column as one vdata, from values the arm computes from the
   indices, the same in both copies. */
enum { HDF4_ARM_READ_SDS, HDF4_ARM_READ_VDATA, HDF4_ARM_WRITE_SDS, HDF4_ARM_WRITE_SDS_DEFLATE, HDF4_ARM_WRITE_VDATA };

/* A read returns what was read as a malloc'd byte image of *bytes bytes:
   per SDS its rank, shape and values; per vdata its numeric block row by
   row, then each column name, each string and each row name, every one
   NUL-terminated. A write writes path and returns the file's bytes. */
unsigned char *hdf4_arm_baseline_run(int operation, const char *path, int rows, int cols, size_t *bytes);
unsigned char *hdf4_arm_candidate_run(int operation, const char *path, int rows, int cols, size_t *bytes);

/* Seconds per operation over reps operations, including the release of
   what was read. */
double hdf4_arm_baseline_time(int operation, const char *path, int rows, int cols, int reps);
double hdf4_arm_candidate_time(int operation, const char *path, int rows, int cols, int reps);

/* sizeof(mreal) in the tree's build. */
int hdf4_arm_baseline_mreal_bytes(void);
int hdf4_arm_candidate_mreal_bytes(void);

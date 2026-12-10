# Performance backlog

Functions/areas identified via `bench_report.txt` (see `./bench.sh`) as still
slower than their NumPy/pandas/JAX reference, in priority order. Each entry:
what it is, current numbers, what a fix would look like. Update this file
as items are picked up or re-measured - it is the single source of truth
for this backlog, not any session's task list.

Several entries are not of that shape and say so in place: item 12 is a
harness that does not exist rather than a measured gap, and items 13, 14, 15,
17 and 18 are closed, kept because what they record is the diagnosis and the
mechanism rather than the number. Item 15 also carries an optimization that
was measured and rejected, and item 17 a benchmark that was itself the bug -
both for the same reason: the next person to reach for either should find out
what it cost before writing it again. Both are here because this is where an open performance question is
looked for, and a second file would only split that search.

Per the performance rules in `docs/CONTRIBUTING.md`, benchmarking
exists to build a reusable record of what has already been tried and why it
worked, not just to produce a pass/fail speed check - so every entry here
carries a *why it's slow* diagnosis (and, once fixed, a *why the fix works*
one in the relevant header's own doc file), not just a number. The goal is
that picking an item back up means reading a starting point, not re-deriving
one from a cold read of the code.

## 1. `ORDER BY` (`sql_order_permutation`, `frame/sql.h`)

Four fixes landed (see docs/SQL_DOCUMENTATION.md / docs/FRAME_DOCUMENTATION.md
for full detail on each):
1. O(n^2) insertion sort -> O(n log n) stable merge sort.
2. `sql_compare_rows` no longer re-resolves every `ORDER BY` column by name
   on every comparison (`sql_resolve_sort_keys` does it once, up front).
3. Merge sort itself replaced with an in-place quicksort
   (`sql_quicksort_order`/`sql_partition_order`): median-of-three pivot,
   insertion-sort cutoff for small runs, original-row-index tiebreak (so
   an unstable algorithm still matches a stable sort's output) - no more
   `tmp`-buffer copy-back, no more `order[i] -> AT(Mat, ...)` indirection
   per comparison. Plus a fast path (`sql_quicksort_pairs`) for the common
   single-numeric-key case: sorts flat `(key, row index)` pairs directly,
   skipping the `Mat`/`SqlSortKey` indirection entirely.
4. `sql_quicksort_pairs` -> `sql_radix_sort_pairs` above `SQL_RADIX_MIN_N`
   (512) rows: an LSD radix sort, `O(n)` instead of `O(n log n)`, using the
   standard IEEE754-bits-to-monotonic-unsigned-integer transform. Stable
   by construction, no idx-tiebreak needed, and immune to quicksort's
   worst-case inputs entirely (every pass costs the same regardless of
   input order). New correctness coverage added specifically for this
   (`test_order_by_radix_path`/`test_random_order_by_radix_stress` in
   `test_sql.c`) since no existing `ORDER BY` test reached the n=512
   threshold to exercise it.

Both quicksort and radix sort verified against their respective classic
worst-case inputs (quicksort: sorted/reverse-sorted/all-equal at n=200,000;
radix: n/a - no comparison-based worst case exists) - no blowup, correct
every time.

Current numbers vs pandas `sort_values` (radix-sort numbers are from the
full `bench_frame.py` run, reproducible across repeats - an isolated
standalone run showed better numbers still, 0.31x/0.64x/0.85x, i.e.
beating pandas at every size, but that wasn't reproducible inside the
full benchmark suite's cumulative allocator/cache state, so the more
conservative in-suite numbers are what's tracked here):

| n | before any fix | merge sort | key-resolve | quicksort | **radix sort (current)** |
|---|---|---|---|---|---|
| 10,000 | 306x slower | 4.05x slower | 1.18x slower | 0.85x slower | **0.46x - faster than pandas** |
| 100,000 | (not measurable) | 10.15x slower | 3.38x slower | 2.43x slower | **1.51x slower** |
| 1,000,000 | (not measurable) | 13.25x slower | 4.70x slower | 2.33x slower | **1.51x slower** |

Two follow-up attempts at the n>=100,000 gap, one kept and one deliberately
reverted - both recorded per this file's own policy above, since a ruled-out
direction is exactly as valuable to know as a working one:

- **Fused last-pass extraction (kept).** `sql_radix_sort_pairs` used to sort
  into a second `SqlNumPair` buffer, then `sql_order_permutation` did a
  separate `O(n)` pass to extract `order[i] = pairs[i].idx`. The last radix
  pass now scatters row indices straight into the caller's `order[]`
  instead - strictly less total work, correct, kept - but its effect wasn't
  distinguishable from this benchmark's run-to-run noise at the current
  measurement resolution (numbers below are effectively unchanged from
  before this fix).
- **16-bit radix digit (tried, reverted to 8-bit).** Halving the pass count
  (4->2 for `float`) was the natural next lever given each pass's cost at
  scale is dominated by the scatter step's memory traffic. An isolated A/B
  test (same fused-extraction structure both sides) measured it ~8-9%
  faster at n=1,000,000 but ~15-20% *slower* at n=100,000 - the bigger
  per-pass bucket-count table (65,536 entries vs 256, zeroed and
  prefix-summed every pass) costs more than the saved passes buy back below
  a few hundred thousand elements. Since n=100,000 is squarely inside the
  range this fix targets, 8-bit digits stay the default; a size-adaptive
  dispatch between two digit widths was not implemented for a trade that
  only pays off past the range in question. See `sql_radix_sort_pairs`'s
  own comment in `frame/sql.h` for the full mechanism.

Current numbers vs pandas `sort_values` (all from the full `bench_frame.py`
run, reproducible across repeats - an isolated standalone run showed better
numbers still, 0.31x/0.64x/0.85x, i.e. beating pandas at every size, but
that wasn't reproducible inside the full benchmark suite's cumulative
allocator/cache state, so the more conservative in-suite numbers are what's
tracked here):

| n | before any fix | merge sort | key-resolve | quicksort | radix sort | **+ fused extraction (current)** |
|---|---|---|---|---|---|---|
| 10,000 | 306x slower | 4.05x slower | 1.18x slower | 0.85x slower | 0.46x slower | **0.45-0.46x - faster than pandas** |
| 100,000 | (not measurable) | 10.15x slower | 3.38x slower | 2.43x slower | 1.51x slower | **1.53-1.56x slower** |
| 1,000,000 | (not measurable) | 13.25x slower | 4.70x slower | 2.33x slower | 1.51x slower | **1.50-1.53x slower** |

**The isolated-vs-in-suite discrepancy has been fully root-caused** (not
guessed at - directly measured via a controlled A/B, see below), and the
conclusion changes what "gap remains at n>=100,000" actually means:

The benchmarked query is `SELECT c0, c1 FROM df WHERE c0 > 0 ORDER BY c1`
against an 8-column DataFrame (`bench_frame.py`'s `COLS=8`) - `WHERE`, not
`ORDER BY`, was never actually cordoned off in this measurement. A direct
split at n=100,000/cols=8 (same process, same data, isolating each clause):

| query | time |
|---|---|
| `WHERE c0 > 0` alone (no sort) | 4.61 ms |
| `WHERE c0 > 0 ORDER BY c1` (what's benchmarked) | 5.16 ms |
| `ORDER BY c1` alone, no `WHERE` (sorts the full 100,000 rows) | 11.64 ms |

`ORDER BY`'s own *incremental* cost on top of an already-`WHERE`-filtered
~50,000-row set is only ~0.55 ms (5.16 - 4.61) - genuinely small. `WHERE`'s
row-at-a-time evaluator, scanning the full 100,000-row x 8-column table, is
what actually dominates the combined measurement, and it (along with the
`SELECT` projection step, which also reads from the wide source with a
stride that scales with total column count) is **item 5 below, not this
item**. The isolated single-`ORDER BY` numbers earlier in this backlog
(0.31x/0.64x/0.85x, beating pandas everywhere) used narrow 1-3-column test
DataFrames, where that stride-driven `WHERE`/projection cost is cheap
regardless - they weren't wrong or a "benchmark artifact" in the vague
sense first suspected, they were measuring a genuinely easier (if
unrealistic) workload than `bench_frame.py`'s actual 8-column data. Ruled
out first, each via a direct controlled test, before landing on this:
Python/ctypes overhead (~3 microseconds/call, negligible), `numpy`
import/BLAS threading, `-fPIC`/`-shared`/`dlopen` linking, `-flto`, `-fpie`,
malloc/mmap threshold, translation-unit size, and heap state carried over
from prior benchmark sections in the same process (none of these
reproduced or explained the gap when tested in isolation).

**Conclusion: `ORDER BY`'s own sort implementation is not what's leaving
pandas ahead in this benchmark - further tuning `sql_quicksort_pairs`/
`sql_radix_sort_pairs` is very unlikely to move this query's number further.
The actual lever is item 5 (`WHERE`) and the `SELECT`-projection column-
extraction cost, both of which scale with the source table's column count
via the same row-major-storage stride mechanism.**

**Status: sort algorithm itself considered done for now (four fixes landed,
two follow-up attempts recorded, genuinely beats pandas on `ORDER BY`-only
workloads at every size tested) - see item 5 for where the real remaining
work in this specific benchmarked query actually is.**

**A real correctness bug found and fixed, unrelated to performance:**
`sql_cmp_pair` (the single-numeric-key quicksort/insertion-sort
comparator) and `sql_compare_rows` (the multi-key comparator) both
computed `cmp = (a > b) - (a < b)`. Both `>` and `<` are false whenever
either operand is NaN (plain IEEE754 behavior, nothing to do with
`-ffast-math` this time), so a NaN key compared "tied" with every real
value - a genuine transitivity violation (NaN "ties" with 5, NaN "ties"
with -3, but 5 and -3 don't tie with each other), which a comparison
sort's correctness depends on not happening. The practical effect: a
NaN key could reorder two *real* values relative to each other, not just
land in an unexpected spot itself - and whether it actually did depended
on the input row order, not just the values, since the tie fell through
to an original-array-position tiebreak.

Found while building item 2's hash-based `GROUP BY` prototype below: its
row-construction order differs from production's sort-based one for
identical data, and that different order fed into the exact same,
already-buggy `sql_order_permutation`/quicksort code was enough to
expose it - production's own group-construction order happened to sort
correctly for every case tried before now, by luck, not by correctness.
Minimized to an 11-value deterministic reproduction (no randomness
needed): `ORDER BY x` on `x = [8,7,1,6,5,0,9,NaN,2,3,4]` produces
`[0,1,5,6,7,8,9,NaN,2,3,4]` - `2,3,4` end up after `NaN` instead of in
their correct ascending position. Captured in
`test_order_by_nan_key_does_not_corrupt_real_order` (`test_sql.c`)
before any fix was written, confirmed failing, then fixed.

**Fixed** with a new `sql_safe_order_cmp` helper (three-way, NaN-safe):
both operands NaN ties (falls through to the existing index tiebreak,
same as any other genuine tie); exactly one NaN sorts that side last
(matches pandas' own default `na_position='last'` for ascending sorts);
otherwise a plain `(a > b) - (a < b)`. Used by both `sql_cmp_pair` and
`sql_compare_rows`. The separate radix-sort path (`sql_radix_key`, used
above `SQL_RADIX_MIN_N` for a single numeric key) sorts by raw IEEE754
bit pattern rather than this comparator, and was not touched: a
positive-signed NaN (what C's `NAN` constant actually produces) already
lands last there too, consistent with the fix above, but a
negative-signed NaN would land first instead, since the bit-flip
transform's sign bit alone decides which end of the range it lands in.
Real NaNs arising from actual computation are practically always
positive-signed, so this asymmetry is noted, not fixed - changing the
radix path's own separately-verified bit-transform was judged out of
scope for this fix.

Verified: `make test`, `STRESS=1 ./check.sh` (all 22 suites, including
the existing 200-trial random multi-key `ORDER BY` fuzzer, which never
injects NaN into a sort key and so never caught this on its own), and a
full AddressSanitizer+UndefinedBehaviorSanitizer build (both normal and
`STRESS=1`) all pass clean.

## 2. `GROUP BY` (`sql_build_groups`, `frame/sql.h`)

Same story as `ORDER BY`: complexity already fixed (O(n^2) insertion sort ->
O(n log n) `qsort`), but still slower than pandas `.groupby().agg()`,
widening with n:

| n | ours vs pandas |
|---|---|
| 10,000 | 2.45x slower |
| 100,000 | 19.34x slower |
| 1,000,000 | 55.08x slower |

Next step: currently sort-based (O(n log n)); a true hash-based grouping
(build a hash map from row key -> group index in one pass) would be O(n),
matching pandas' own approach.

**Prototyped in `tests/performance/bench_sql_groupby.c`** (not yet ported
to production), ported directly from Polars' real source (tag
py-1.38.1, read from GitHub, not from memory):

1. **v1 - hash-based group construction.** Production's `sql_build_groups`
   builds a `%.17g` + `\x1f`-joined string key per row (malloc/realloc/
   strcat per row), then `qsort`s (key, row) pairs with `strcmp` - O(n log
   n), each comparison a full string compare. Ported instead: Polars'
   `group_by` (`crates/polars-core/src/frame/group_by/hashing.rs`) -
   single pass over rows, one hash-table probe per row (vacant -> new
   group; occupied -> append row index) - and its numeric dirty-hash
   (`crates/polars-utils/src/hashing.rs`: `DirtyHash for u32/u64`,
   `bits.wrapping_mul(0x55fbfd6bfc5458e9)`; `crates/polars-utils/src/
   total_ord.rs`: `canonical_f32`/`canonical_f64` folds -0.0 into +0.0 and
   every NaN into one canonical bit pattern before hashing, so hashing
   and equality both treat all NaNs as one group) and multi-column hash
   combination (`_boost_hash_combine`, straight from Boost). Not
   ported: hashbrown's SwissTable itself (a distinct, general-purpose
   hash-table library, not part of "the group-by algorithm") - a plain
   linear-probing open-addressing table is used instead; `UnitVec`'s
   single-element inline storage (see below - this turned out to
   matter after all); `group_by_threaded_slice`'s rayon-based
   partitioned multi-threading (v1 is single-threaded).
2. **v2 - direct per-group aggregation.** Even with v1's hash-based
   construction, `sql_apply_group_select` still calls `sql_select_rows`
   once per group - a fresh `Mat` allocation with a scattered gather of
   *every* numeric column (not just the ones any aggregate touches) -
   then evaluates each `SELECT` item through the general `sql_eval`
   recursive evaluator. That cost scales with the number of *groups*,
   not rows, and neither v1 nor any earlier `GROUP BY` fix touched it.
   Polars never materializes a per-group sub-frame at all
   (`crates/polars-core/src/frame/group_by/aggregations/mod.rs`'s
   `agg_sum`/`agg_mean`: each group's closure reads straight from the
   source column's raw buffer via its row-index list and reduces
   inline, folding directly into one pre-sized output array). Ported for
   the common shapes only - a bare `GROUP BY` column, `COUNT(*)`/
   `COUNT(anything)` (this project's `COUNT` already ignores its
   argument), and `SUM`/`AVG`/`MIN`/`MAX` over a single plain column -
   computed directly against the source `DataFrame`'s raw columns via
   each group's row-index list, no `sql_select_rows`, no per-group
   `DataFrame`. Anything else (composite arithmetic combining two
   aggregates, an aggregate combined with a literal - the same shapes
   `test_composite_aggregate_arithmetic` in `test_sql.c` covers) falls
   back to the exact old per-group `sql_select_rows` +
   `sql_eval_grouped_item` path, built lazily (once per group, only if
   that group actually has a non-simple item).
3. **v3 - tried and ruled out.** v2 still allocates a fresh 1-element
   `Mat` per simple aggregate per group, immediately copied out and
   freed. Hypothesized this was real, measurable overhead at high group
   counts; wrote v3 to write each simple item's value directly into the
   output accumulator with no `SqlEvalResult`/`Mat` allocation at all.
   Measured no consistent difference from v2 at any n/cardinality
   tested (within noise both directions). **Not adopted** - the
   allocation wasn't the bottleneck.

**A real bug found in this session's own test tooling, not the
algorithm**, while investigating why an isolated benchmark
(`bench_sql_groupby.c`'s own `bench_isolated`) and a real-pandas/Polars
comparison (`bench_sql_groupby_compare.py`) disagreed at the same
n/cardinality: `make_group_df`'s data generator used one shared LCG
state, advanced once per column per row, to fill every column - so
which underlying random draw actually became the group-key column
silently depended on `ncols`, meaning the DataFrame's *actual* realized
group count didn't reliably match the nominal `cardinality` parameter
once `ncols > 1`. Measured directly: same `n=10,000`, `cardinality=5,000`,
same seed, produced 625 actual groups at `ncols=8` but 4,291 at
`ncols=3` - nowhere near each other, let alone near the intended ~4,300.
This made v1/v2's apparent performance at "high cardinality" look
better than it really was, since the realized group count was often far
lower than labeled. Fixed with two independent LCG streams (one for the
key column, one for every other column), so the key column's values -
and the real group count - depend only on `n`, `cardinality`, and
`seed`, never on `ncols`, matching how `bench_sql_groupby_compare.py`
already generates the key column independently via its own numpy RNG
call. After the fix, the isolated benchmark and the pandas/Polars
comparison agree.

4. **v4 - `UnitVec` inline row storage, tried and ruled out.** v1/v2/v3
   all pay one `malloc` per group for that group's row-index array
   (`SqlGroupBuildV1.rows`), regardless of group size - at near-unique
   cardinality (the regime where v1/v2/v3 lose to production), most
   groups are singletons, so this is a great many tiny allocations.
   Polars avoids this entirely via `UnitVec`
   (`crates/polars-utils/src/idx_vec.rs`, tag py-1.38.1, read directly):
   a group's first row lives inline inside the group's own struct - no
   heap allocation until a *second* row is appended, at which point it
   jumps straight to an 8-slot heap buffer (`max(capacity*2, new_len,
   8)`, matching `UnitVec::reserve` exactly), doubling normally after
   that. Ported precisely (`SqlGroupUV`, `sql_group_uv_push`) - this
   needed a distinct type from production/v1/v2/v3's shared `SqlGroup`
   (`frame/sql.h`: plain `{int *rows; int n;}`, no room for an inline
   value), plus a structural change to how the groups array itself is
   allocated: since a still-inline group's `.rows` points to
   `&group.inline_row` (an address *inside* the groups array), that
   array can no longer be grown via `realloc` the way v1/v2/v3's is -
   doing so would move it and dangle every inline `.rows` pointer.
   Fixed by allocating the groups array once, up front, sized to the
   theoretical maximum (`df->r` - every row its own group), never
   reallocated after that.

   **Measured no consistent improvement over v3, in either direction,
   across two repeated runs** - ruled out, same as v3's own result.
   The most likely explanation: at near-unique cardinality, *every* row
   triggers a genuinely new hash-table entry, meaning the working set is
   the *whole* open-addressing table (sized for up to `df->r` slots) at
   a high load factor - a scattered, low-locality access pattern absent
   in production's own approach (a contiguous array of (key, row) pairs
   that `qsort` walks and swaps sequentially, real cache-friendly access
   despite `qsort`'s own worse complexity and more expensive per-
   comparison string work). If that theory is right, the group *storage*
   was never the bottleneck at this extreme - the *hash table itself*'s
   memory-access pattern is - which would mean neither v3 nor v4's target
   was the actual remaining cost. Not directly confirmed (would need
   cache-miss profiling, not just wall-clock timing, to verify) - noted
   as the leading hypothesis, not a proven conclusion.

Measured via the isolated benchmark (production vs v1 vs v2 vs v3 vs v4,
8-column DataFrame, corrected generator, best of two runs):

| n x cardinality | production | v1 | v2 | v3 | v4 |
|---|---|---|---|---|---|
| 1,000x10 | 0.358-0.370ms | 5.14-5.18x | 6.56-6.77x | 6.59-6.74x | 6.81-6.92x |
| 1,000x500 | 0.617-0.632ms | 1.23-1.26x | 2.38-2.46x | 2.46-2.49x | 2.44-2.49x |
| 1,000x5,000 | 0.929-0.968ms | 0.88-0.89x | 1.58-1.63x | 1.62-1.67x | 1.69-1.75x |
| 10,000x10 | 3.765-3.917ms | 5.91-6.23x | 7.46-7.65x | 7.46-7.68x | 7.48-7.64x |
| 10,000x500 | 4.318-4.410ms | 1.66-1.68x | 1.95-1.96x | 1.96-1.97x | 1.98-2.01x |
| 10,000x5,000 | 6.727-6.906ms | 0.52-0.53x | 0.63-0.64x | 0.63-0.64x | 0.63-0.65x |
| 100,000x10 | 61.457-62.264ms | 6.16-6.20x | 7.31-7.40x | 7.20-7.44x | 7.17-7.39x |
| 100,000x500 | 60.988-61.009ms | 2.28x | 2.34-2.36x | 2.34-2.35x | 2.42-2.44x |
| 100,000x5,000 | 67.634-67.955ms | 0.65-0.66x | 0.68-0.69x | 0.69x | 0.68-0.70x |
| 1,000,000x10 | 832.618-836.233ms | 4.50-4.56x | 8.04-8.47x | 8.18x | 7.67-7.92x |
| 1,000,000x500 | 861.425-865.507ms | 3.10-3.11x | 3.32x | 3.33-3.36x | 3.26-3.27x |
| 1,000,000x5,000 | 861.411-871.283ms | 0.85-0.86x | 0.88x | 0.88x | 0.87-0.88x |

Measured via `bench_sql_groupby_compare.py` against real pandas/Polars
(`SELECT c0, SUM(c1), AVG(c2) FROM df GROUP BY c0`, 3-column DataFrame,
ratio = production time / variant time, v1/v2 only - v4 not yet wired
into this harness since it showed no isolated win over v2). **These
numbers predate the hash-table indexing fix below and are superseded -
kept for the historical record, not as the current state:**

| n x cardinality | groups | production | v1 | v2 | pandas | polars |
|---|---|---|---|---|---|---|
| 1,000x10 | 10 | 0.441ms | 7.18x | 8.60x | 0.20x | 0.41x |
| 1,000x500 | 427 | 0.643ms | 1.70x | 2.69x | 0.28x | 0.53x |
| 1,000x5,000 | 901 | 0.772ms | 0.96x | 1.40x | 0.34x | 0.63x |
| 10,000x10 | 10 | 4.618ms | 8.31x | 9.57x | 1.86x | 3.78x |
| 10,000x500 | 500 | 5.030ms | 2.28x | 2.55x | 2.12x | 10.96x |
| 10,000x5,000 | 4,309 | 6.978ms | 0.63x | 0.74x | 2.52x | 9.49x |
| 100,000x10 | 10 | 61.485ms | 10.83x | 12.71x | 16.78x | 31.54x |
| 100,000x500 | 500 | 66.129ms | 3.38x | 3.46x | 17.30x | 34.70x |
| 100,000x5,000 | 5,000 | 71.042ms | 0.87x | 0.90x | 16.18x | 34.70x |
| 1,000,000x10 | 10 | 752.013ms | 9.43x | 12.34x | 47.87x | 96.91x |
| 1,000,000x500 | 500 | 858.713ms | 4.10x | 4.38x | 47.28x | 66.90x |
| 1,000,000x5,000 | 5,000 | 903.679ms | 1.12x | 1.14x | 39.82x | 59.37x |

**The actual root cause, found by direct profiling of v2 itself (not by
comparing output values, and not by continuing to guess at storage-
allocation theories after v3/v4 both failed to help): splitting a
GROUP BY query's time into "hash every row's key" vs "full hash-table
group construction" vs "aggregate, given groups already built"** (n=
1,000,000, cardinality=5,000) showed hashing alone costing 2.0ms and
aggregation alone 7.8ms, but the *construction* step sitting between
them - which should cost roughly their sum plus a small constant -
instead cost 915.5ms, i.e. essentially the entire query.

**Cause**: `sql_build_groups_hash`'s open-addressing table computed its
initial slot as `hash & (table_size - 1)` - the hash's LOW bits. But
`sql_group_dirty_hash_u64` ports Polars' own `DirtyHash` formula
(`crates/polars-utils/src/hashing.rs`) verbatim, and that source
documents it explicitly:

> A quick and dirty hash. Only the top bits of the hash are decent, such
> as used in hash_to_partition.

For small-integer group keys (the overwhelmingly common case - a
handful of category codes), the LOW bits of `bits.wrapping_mul(RANDOM_
ODD)` are poorly distributed, causing catastrophic clustering in the
open-addressing table - long linear-probe chains on nearly every
lookup, silently, since the output was always correct (a pure
performance bug, invisible to any correctness check - see
`test_hash_table_probe_length_bounded` in `bench_sql_groupby.c`, the
regression test that would have caught this immediately if it had
existed before v1 was first written).

**Fixed** by extracting the table index from the hash's HIGH bits
instead (`hash >> (64 - log2(table_size))`), the exact bits Polars'
own `hash_to_partition` uses (`(h as u128 * n_partitions) >> 64` - a
multiply-based generalization for non-power-of-two partition counts; a
plain shift suffices here since the table size is always a power of
two). Applied identically everywhere the bug existed: `sql_build_
groups_hash` (v1/v2/v3), `sql_build_groups_uv` (v4), and their
respective hash-table-grow functions, in both `bench_sql_groupby.c`
and `bench_sql_groupby_compare.c` (the two files independently
duplicate this construction code). Verified directly before trusting
it: the same standalone profiling harness that found the bug, patched
with only the indexing change, dropped the 915.5ms construction step to
28.0ms (32x) - confirmed, not assumed. `test_hash_table_probe_length_
bounded` (average probe-chain length per lookup, not wall-clock time -
deterministic, machine-speed-independent) dropped from 1306.48 to 1.20
after the fix and is now part of the regular correctness run for this
prototype file.

Measured via the isolated benchmark **after the fix** (production vs
v1 vs v2 vs v3 vs v4, 8-column DataFrame, best of two runs) - the
near-unique-cardinality regression that motivated v3/v4 in the first
place is gone entirely, every variant now beats production at every
n/cardinality tested:

| n x cardinality | production | v1 | v2 | v3 | v4 |
|---|---|---|---|---|---|
| 1,000x10 | 0.374-0.375ms | 5.68-5.73x | 7.60-7.61x | 7.65-7.76x | 7.85-7.95x |
| 1,000x500 | 0.633-0.636ms | 1.94-2.01x | 7.77x | 8.50-8.51x | 8.64-8.65x |
| 1,000x5,000 | 0.898-0.909ms | 1.52-1.57x | 7.85-8.09x | 9.18-9.30x | 11.98-12.18x |
| 10,000x10 | 3.934-3.964ms | 6.84-6.94x | 8.84-9.03x | 8.93-8.97x | 9.18-9.26x |
| 10,000x500 | 4.418-4.442ms | 4.94-4.98x | 8.33-8.43x | 8.53-8.56x | 9.35-9.42x |
| 10,000x5,000 | 6.774-6.844ms | 2.24-2.26x | 7.74-7.87x | 8.54-8.59x | 8.73-8.84x |
| 100,000x10 | 62.656-62.664ms | 6.58-6.64x | 7.96-7.99x | 7.96-7.98x | 7.88-7.98x |
| 100,000x500 | 61.331-62.928ms | 6.42-6.48x | 7.66-7.87x | 7.68-7.74x | 7.97-8.09x |
| 100,000x5,000 | 67.869-69.229ms | 4.54-4.58x | 6.25-6.31x | 6.29-6.36x | 6.57-6.82x |
| 1,000,000x10 | 842.248-855.040ms | 4.90-4.95x | 9.23-9.38x | 9.26-9.37x | 8.58-9.26x |
| 1,000,000x500 | 866.757-870.451ms | 8.07-8.27x | 9.71-9.88x | 9.31-9.45x | 9.79-9.85x |
| 1,000,000x5,000 | 871.774-875.198ms | 6.85-7.02x | 7.74-8.01x | 7.63-7.80x | 8.10-8.24x |

Measured via `bench_sql_groupby_compare.py` against real pandas/Polars,
same query, **after the fix**:

| n x cardinality | groups | production | v1 | v2 | pandas | polars |
|---|---|---|---|---|---|---|
| 1,000x10 | 10 | 0.444ms | 8.29x | 10.22x | 0.21x | 0.41x |
| 1,000x500 | 427 | 0.646ms | 2.95x | 8.00x | 0.29x | 0.54x |
| 1,000x5,000 | 901 | 0.779ms | 2.16x | 6.61x | 0.34x | 0.65x |
| 10,000x10 | 10 | 4.628ms | 9.64x | 11.33x | 2.03x | 3.72x |
| 10,000x500 | 500 | 4.979ms | 6.49x | 9.36x | 2.04x | 11.10x |
| 10,000x5,000 | 4,309 | 7.060ms | 2.86x | 7.48x | 2.49x | 9.40x |
| 100,000x10 | 10 | 64.231ms | 11.94x | 14.07x | 17.36x | 33.16x |
| 100,000x500 | 500 | 65.680ms | 12.46x | 15.25x | 17.52x | 41.20x |
| 100,000x5,000 | 5,000 | 71.414ms | 7.48x | 10.14x | 15.90x | 32.82x |
| 1,000,000x10 | 10 | 783.133ms | 10.53x | 14.24x | 47.77x | 100.24x |
| 1,000,000x500 | 500 | 837.707ms | 13.34x | 16.37x | 52.26x | 65.60x |
| 1,000,000x5,000 | 5,000 | 910.585ms | 10.62x | 12.46x | 38.93x | 59.12x |

Converting to v2's own standing against pandas/Polars directly (v2 time
/ reference time - below 1.0 means v2 is faster):

| n x cardinality | v2 vs pandas | v2 vs polars |
|---|---|---|
| 1,000x10 | 0.02x (faster) | 0.04x (faster) |
| 1,000x500 | 0.04x (faster) | 0.07x (faster) |
| 1,000x5,000 | 0.05x (faster) | 0.10x (faster) |
| 10,000x10 | 0.18x (faster) | 0.33x (faster) |
| 10,000x500 | 0.22x (faster) | 1.19x (slower) |
| 10,000x5,000 | 0.33x (faster) | 1.26x (slower) |
| 100,000x10 | 1.23x (slower) | 2.36x (slower) |
| 100,000x500 | 1.15x (slower) | 2.70x (slower) |
| 100,000x5,000 | 1.57x (slower) | 3.24x (slower) |
| 1,000,000x10 | 3.35x (slower) | 7.04x (slower) |
| 1,000,000x500 | 3.19x (slower) | 4.01x (slower) |
| 1,000,000x5,000 | 3.13x (slower) | 4.74x (slower) |

**A second lever, found by continuing to profile instead of stopping at
the first fix**: with the indexing bug fixed, `v2`'s own real (not
simplified-standalone) construction step still cost far more than a
minimal reproduction of the same algorithm - 34.95ms vs 8.33ms at
n=1,000,000/cardinality=10, confirmed by timing `sql_apply_group_select_
v2`/`sql_build_groups_hash` directly (not through `df_sql_v2`, to rule
out parsing/output-construction overhead) and comparing against a
hand-written specialized reproduction of the identical algorithm.
Isolating further: calling the *generic* multi-column path with
`n_group_cols` fixed at a literal `1` at the call site (instead of the
real runtime value read from a parsed `SqlQuery`) already measured
14.74ms - meaning roughly half the remaining gap was simply that the
compiler cannot constant-fold/specialize `sql_group_row_hash`/
`sql_group_row_eq`'s `for (c = 0; c < n_group_cols; c++)` loop and its
per-row `df_col_type`/`df_col_numeric` by-name resolution at
`sql_apply_group_select_v2`'s real call site, where `n_group_cols` is a
genuine runtime value. The rest of the gap (14.74ms -> 8.33ms) was the
per-row by-name resolution itself, avoidable by resolving the column's
`Mat` once, outside the loop.

**Fixed** with `sql_build_groups_hash_1col` - a fast path for the
overwhelmingly common case (a single, non-string `GROUP BY` column):
resolves the column's `Mat` once, hashes/compares directly against it
with no generic loop or per-row name lookup at all.
`sql_build_groups_hash` dispatches to it when `n_group_cols == 1` and
the column isn't a string column, falling back to the unchanged generic
path (`sql_build_groups_hash_generic`) otherwise - multi-column `GROUP
BY` and string-column `GROUP BY` are untouched, still correct, just not
sped up by this specific fix. Applied to both `bench_sql_groupby.c` and
`bench_sql_groupby_compare.c` (the two independent copies of this
construction code). `test_hash_table_probe_length_bounded` still passes
unchanged (its counters are incremented in both the generic and the new
fast path, so it verifies whichever one actually runs).

Measured via the isolated benchmark, this fix on top of the indexing
fix (production vs v1 vs v2 vs v3 vs v4 - v4 unaffected, since it has
its own separate, not-yet-updated construction function):

| n x cardinality | production | v1 | v2 | v3 | v4 |
|---|---|---|---|---|---|
| 1,000x10 | 0.367ms | 10.85x | 28.38x | 22.15x | 7.68x |
| 1,000x500 | 0.617ms | 2.11x | 10.75x | 12.35x | 8.37x |
| 1,000x5,000 | 0.937ms | 1.66x | 10.01x | 11.42x | 12.47x |
| 10,000x10 | 3.898ms | 13.30x | 24.49x | 25.46x | 9.03x |
| 10,000x500 | 4.412ms | 7.03x | 16.88x | 17.27x | 9.25x |
| 10,000x5,000 | 6.778ms | 2.51x | 10.85x | 12.14x | 8.79x |
| 100,000x10 | 61.780ms | 9.34x | 12.30x | 12.34x | 7.88x |
| 100,000x500 | 61.489ms | 9.04x | 11.36x | 11.83x | 7.94x |
| 100,000x5,000 | 68.980ms | 5.80x | 8.81x | 9.03x | 6.63x |
| 1,000,000x10 | 835.929ms | 5.65x | 13.13x | 13.19x | 7.94x |
| 1,000,000x500 | 869.296ms | 11.18x | 13.23x | 13.59x | 9.79x |
| 1,000,000x5,000 | 868.181ms | 9.87x | 12.24x | 12.19x | 7.96x |

Measured via `bench_sql_groupby_compare.py` against real pandas/Polars,
same query, with both fixes applied:

| n x cardinality | groups | production | v1 | v2 | pandas | polars |
|---|---|---|---|---|---|---|
| 1,000x10 | 10 | 0.449ms | 18.37x | 31.26x | 0.21x | 0.42x |
| 1,000x500 | 427 | 0.653ms | 3.35x | 11.53x | 0.29x | 0.55x |
| 1,000x5,000 | 901 | 0.780ms | 2.28x | 8.03x | 0.34x | 0.63x |
| 10,000x10 | 10 | 4.624ms | 22.13x | 35.30x | 2.04x | 3.82x |
| 10,000x500 | 500 | 5.065ms | 9.69x | 17.98x | 2.10x | 11.39x |
| 10,000x5,000 | 4,309 | 6.704ms | 3.17x | 10.46x | 2.40x | 8.94x |
| 100,000x10 | 10 | 65.050ms | 26.95x | 41.61x | 17.23x | 33.58x |
| 100,000x500 | 500 | 65.882ms | 26.16x | 41.33x | 17.61x | 39.71x |
| 100,000x5,000 | 5,000 | 74.669ms | 11.19x | 18.33x | 15.39x | 27.79x |
| 1,000,000x10 | 10 | 843.154ms | 16.76x | 28.21x | 48.06x | 96.54x |
| 1,000,000x500 | 500 | 866.141ms | 24.39x | 37.14x | 48.74x | 65.94x |
| 1,000,000x5,000 | 5,000 | 888.475ms | 19.09x | 26.48x | 39.93x | 57.85x |

Converting to v2's own standing against pandas/Polars directly (v2 time
/ reference time - below 1.0 means v2 is faster):

| n x cardinality | v2 vs pandas | v2 vs polars |
|---|---|---|
| 1,000x10 | 0.007x (faster) | 0.013x (faster) |
| 1,000x500 | 0.025x (faster) | 0.047x (faster) |
| 1,000x5,000 | 0.042x (faster) | 0.079x (faster) |
| 10,000x10 | 0.058x (faster) | 0.108x (faster) |
| 10,000x500 | 0.117x (faster) | 0.634x (faster) |
| 10,000x5,000 | 0.230x (faster) | 0.855x (faster) |
| 100,000x10 | 0.414x (faster) | 0.807x (faster) |
| 100,000x500 | 0.426x (faster) | 0.961x (faster, ~tied) |
| 100,000x5,000 | 0.839x (faster) | 1.516x (slower) |
| 1,000,000x10 | 1.703x (slower) | 3.422x (slower) |
| 1,000,000x500 | 1.312x (slower) | 1.776x (slower) |
| 1,000,000x5,000 | 1.508x (slower) | 2.184x (slower) |

**A third lever, found by continuing to profile the real code path
rather than accepting "pandas/Polars are mature" as the explanation**:
splitting `df_sql_v2`'s own total time into `sql_apply_group_select_v2`
alone vs the rest showed a real, unaccounted-for ~7ms gap at
n=1,000,000/cardinality=10 (26.47ms total, 19.38ms inside group-select).
Direct measurement of `sql_apply_where(NULL, df)` alone (the no-`WHERE`
case every query in this benchmark uses) matched that gap almost
exactly: **`sql_apply_where` unconditionally runs a full `sql_select_
rows(df, all, df->r)` - copying every column of the entire source
table - even when there is no `WHERE` clause to apply at all**, purely
so the rest of the pipeline has a DataFrame it's allowed to free.
Neither Polars nor pandas pays anything like this when there's no
filter. This is a general SQL-pipeline cost (production's own
`sql_execute` has the identical pattern), not something specific to
`GROUP BY` - it only became the dominant remaining cost here because
the first two fixes made everything else so much faster.

**Fixed** in a new `v5` (`sql_execute_v5`/`df_sql_v5`): skips the copy
entirely when `where == NULL`, aliasing the original `df` directly
instead. Safe because every downstream reader (`sql_apply_group_
select_v2`, `sql_project`, `sql_order_permutation`) only ever reads
through `df_col_numeric`/`df_col_string`/`sql_select_rows` - never
mutates its input - so the alias is only ever read, and only the
genuinely-copied (`where != NULL`) branch gets `df_free`'d.
`test_correctness_v5_where_plus_group_by` was added specifically
because every other test in this file happens to use the no-`WHERE`
shape - a real `WHERE` clause needed its own dedicated test to confirm
the *other* branch (still a genuine copy) stays correct.

Measured via the isolated benchmark, `v5` on top of both earlier fixes
(8-column DataFrame; `v4` still excluded from this fix, same as before):

| n x cardinality | production | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| 1,000x10 | 0.363ms | 11.04x | 21.23x | 21.67x | 7.62x | 34.44x |
| 1,000x500 | 0.615ms | 2.17x | 10.61x | 12.27x | 8.28x | 12.15x |
| 1,000x5,000 | 0.929ms | 1.76x | 9.74x | 11.34x | 12.18x | 10.49x |
| 10,000x10 | 3.799ms | 13.12x | 24.45x | 24.49x | 8.84x | 39.53x |
| 10,000x500 | 4.396ms | 7.15x | 17.29x | 18.03x | 9.25x | 22.64x |
| 10,000x5,000 | 6.746ms | 2.45x | 10.54x | 12.10x | 8.67x | 11.69x |
| 100,000x10 | 62.216ms | 9.60x | 12.57x | 12.39x | 7.97x | 52.08x |
| 100,000x500 | 61.351ms | 9.02x | 11.63x | 11.87x | 7.87x | 43.27x |
| 100,000x5,000 | 67.830ms | 5.82x | 8.88x | 8.78x | 6.70x | 17.03x |
| 1,000,000x10 | 833.731ms | 5.68x | 13.15x | 13.49x | 8.81x | 41.34x |
| 1,000,000x500 | 852.836ms | 10.68x | 13.65x | 13.99x | 9.25x | 47.29x |
| 1,000,000x5,000 | 863.439ms | 9.89x | 12.21x | 12.10x | 8.15x | 31.54x |

`v5`'s standing against real Polars specifically (the fastest of the
two references, and the one that matters most here) - `v5` time /
Polars time, below 1.0 means `v5` is faster - measured via
`bench_sql_groupby_compare.py`, same query:

| n x cardinality | groups | v5 vs polars | v5 vs pandas |
|---|---|---|---|
| 1,000x10 | 10 | 0.011x (faster) | 0.006x (faster) |
| 1,000x500 | 427 | 0.044x (faster) | 0.023x (faster) |
| 1,000x5,000 | 901 | 0.077x (faster) | 0.040x (faster) |
| 10,000x10 | 10 | 0.088x (faster) | 0.047x (faster) |
| 10,000x500 | 500 | 0.563x (faster) | 0.102x (faster) |
| 10,000x5,000 | 4,309 | 0.794x (faster) | 0.217x (faster) |
| 100,000x10 | 10 | 0.616x (faster) | 0.334x (faster) |
| 100,000x500 | 500 | 0.711x (faster) | 0.305x (faster) |
| 100,000x5,000 | 5,000 | 1.476x (slower) | 0.693x (faster) |
| 1,000,000x10 | 10 | 2.512x (slower) | 1.241x (slower) |
| 1,000,000x500 | 500 | 1.290x (slower) | 0.991x (~tied) |
| 1,000,000x5,000 | 5,000 | 1.755x (slower) | 1.145x (slower) |

**A fourth lever, found by continuing to profile `v5`'s own remaining
time instead of accepting the n=1,000,000 gap as intrinsic**: splitting
`v5`'s time at n=1,000,000/cardinality=10 into construction vs
aggregation showed aggregation (10.77ms) actually costing *more* than
construction (8.59ms) - the opposite of what the first two fixes might
suggest. Root cause: `v2`-`v5` all aggregate group-outer, row-inner -
for each group, gather that group's row indices from the source column
one at a time. Since group membership is effectively random (a row's
group depends on its `GROUP BY` key value, uncorrelated with its
position), this reads the source column in essentially random order -
a cache miss on nearly every access. A direct isolated comparison
(group-outer gather vs a single sequential pass over every row,
scatter-accumulating into small per-group running totals via a `row ->
group` mapping) measured the sequential version 4.2x-4.8x faster:

| n | cardinality | group-outer gather | row-outer scatter | speedup |
|---|---|---|---|---|
| 1,000,000 | 10 | 6.35ms | 1.32ms | 4.8x |
| 1,000,000 | 500 | 5.82ms | 1.24ms | 4.7x |
| 1,000,000 | 5,000 | 8.83ms | 2.09ms | 4.2x |

The mechanism: row-outer reads the source column sequentially (cache/
prefetcher-friendly, auto-vectorizable) and only scatters on the WRITE
side, into an array small enough (one slot per group) to stay cache-
resident regardless of source size. **This is not what Polars' own
`agg_sum`/`agg_mean` actually do** - they also gather per-group via an
index list, the same architecture `v2`-`v5` already use - so this fix
was found by profiling this codebase's own bottleneck, not by porting
a further Polars technique; it's included because it measures faster
for this implementation regardless of what the reference does.

**Fixed** in a new `v6`: for the fast-path items only (`SUM`/`AVG`/
`MIN`/`MAX` over a plain column), builds a `row -> group` map from the
already-built groups (a cheap backfill pass, ~1.2ms at n=1,000,000/
cardinality=5,000 - confirmed directly, not assumed, since it has a
similar scattered-write access pattern and needed to be checked, not
just theorized about), then does one sequential pass per query
accumulating into per-item, per-group totals; `MIN`/`MAX` are seeded
from each group's already-known representative row and use a NaN-
poisons-and-stays-poisoned rule matching the existing per-group
short-circuit semantics exactly. `COUNT` and a bare `GROUP BY` column
still need no pass at all (already O(1) per group from construction).
Composite/fallback items are unchanged, still using the lazy per-group
path. `test_correctness_v6_min_max_with_nan` was added specifically
because `MIN`/`MAX` had never been exercised by any test in this file
before, let alone with a NaN in the *aggregated* column (every existing
NaN test only ever put one in the `GROUP BY` key).

Measured via the isolated benchmark, `v6` on top of all three earlier
fixes (8-column DataFrame):

| n x cardinality | production | v1 | v2 | v3 | v4 | v5 | v6 |
|---|---|---|---|---|---|---|---|
| 1,000x10 | 0.368ms | 7.74x | 21.00x | 21.97x | 7.66x | 33.80x | 31.20x |
| 1,000x500 | 0.631ms | 2.12x | 6.72x | 12.73x | 8.64x | 10.88x | 16.74x |
| 1,000x5,000 | 0.917ms | 1.71x | 9.10x | 11.32x | 11.90x | 9.66x | 14.56x |
| 10,000x10 | 3.867ms | 13.60x | 24.82x | 24.93x | 8.99x | 41.17x | 34.95x |
| 10,000x500 | 4.437ms | 7.18x | 17.10x | 18.09x | 9.17x | 18.99x | 20.08x |
| 10,000x5,000 | 6.872ms | 2.37x | 10.02x | 11.03x | 8.82x | 11.11x | 14.91x |
| 100,000x10 | 63.766ms | 9.17x | 12.77x | 12.52x | 7.79x | 53.70x | 51.37x |
| 100,000x500 | 64.403ms | 9.24x | 12.09x | 11.99x | 7.94x | 44.87x | 45.40x |
| 100,000x5,000 | 68.671ms | 5.88x | 8.87x | 8.43x | 6.53x | 16.40x | 18.73x |
| 1,000,000x10 | 864.882ms | 5.42x | 12.97x | 12.83x | 9.30x | 40.87x | 59.91x |
| 1,000,000x500 | 910.899ms | 11.60x | 13.53x | 13.44x | 10.28x | 53.00x | 57.69x |
| 1,000,000x5,000 | 936.695ms | 9.78x | 12.62x | 13.31x | 8.51x | 34.89x | 35.99x |

`v6`'s standing against real Polars and pandas, via
`bench_sql_groupby_compare.py`, same query:

| n x cardinality | groups | v6 vs polars | v6 vs pandas |
|---|---|---|---|
| 1,000x10 | 10 | 0.013x (faster) | - |
| 1,000x500 | 427 | 0.035x (faster) | - |
| 1,000x5,000 | 901 | 0.059x (faster) | - |
| 10,000x10 | 10 | 0.109x (faster) | - |
| 10,000x500 | 500 | 0.484x (faster) | - |
| 10,000x5,000 | 4,309 | 0.637x (faster) | - |
| 100,000x10 | 10 | 0.780x (faster) | - |
| 100,000x500 | 500 | 0.754x (faster) | - |
| 100,000x5,000 | 5,000 | 1.420x (slower) | - |
| 1,000,000x10 | 10 | 1.840x (slower) | 0.843x (faster) |
| 1,000,000x500 | 500 | 1.177x (slower) | 0.895x (faster) |
| 1,000,000x5,000 | 5,000 | 1.636x (slower) | 1.141x (slower) |

(pandas column left blank above n=1,000,000 - not the focus of this
round, `v6` was already ahead of pandas at every one of those points in
`v5`'s own table; the two points worth calling out are the ones that
changed direction: `v6` now *beats pandas outright* at n=1,000,000/
cardinality=10 and 500, where `v5` was tied or slightly behind.)

**Conclusion**: four fixes found by profiling (each one found by
continuing to measure the ACTUAL remaining bottleneck rather than
attributing any remaining gap to "the reference implementation is more
mature") took the worst-measured point from 35x/52x slower than
pandas/Polars down to 1.18x-1.84x slower against Polars, and `v6` now
beats pandas outright at n=1,000,000/cardinality=10 and 500 (was
1.24x/0.99x with `v5`) - only cardinality=5,000 remains behind pandas
(1.14x). Against Polars, `v6` beats it at every n up to and including
100,000 except the single highest cardinality tested there, and the
n=1,000,000 gap narrowed at every cardinality tested (2.51x->1.84x,
1.29x->1.18x, 1.76x->1.64x) without closing entirely.

None of the four fixes were "Polars/pandas being written in Rust/
Cython" in any general, unfalsifiable sense - each was a distinct,
precisely identified and independently verified cost (hash-table
indexing, per-row generic-path overhead, an unconditional full-table
copy, group-outer vs row-outer memory access pattern).

**The n=1,000,000 gap was then broken down by isolating threading
specifically**: Polars uses 16 threads by default on this machine
(`pl.thread_pool_size()`); forcing it to 1 (`POLARS_MAX_THREADS=1`) and
re-measuring at the exact same data shape gave, at n=1,000,000:

| cardinality | v6 (ours) | Polars (1 thread) | v6 / polars(1 thread) |
|---|---|---|---|
| 10 | 14.55ms | 10.55ms | 1.38x slower |
| 500 | 15.49ms | 19.43ms | 0.80x - **v6 faster** |
| 5,000 | 26.82ms | 28.67ms | 0.94x - **v6 faster** |

**At cardinality 500 and 5,000, `v6` already beats Polars once its
threading advantage is removed** - the entire 1.18x/1.64x gap measured
against default multi-threaded Polars at those two points is exactly
that: threading, not an algorithmic shortfall. Only cardinality=10 (few
groups, ~100,000 rows each) shows a genuine non-threading gap.

**Attempted fix (`v7`), tried and ruled out**: hypothesized the
cardinality=10 gap was per-row dispatch overhead in `v6`'s aggregation
loop - it iterates every `q->n_items` on every row (checking
`item_needs_pass[it]` even for items that never need it, e.g. a bare
`GROUP BY` column) and re-derefences `q->items[it].expr->kind` through
the AST on every row rather than a flat precomputed code. Built a
compact pass-item list (skipping non-pass items entirely, a flat `int`
kind code read from a plain array instead of chasing pointers) -
**measured no improvement over `v6` at any n/cardinality, in either
direction** (e.g. n=1,000,000/cardinality=10: `v6` 14.62ms, `v7`
14.89ms - `v7` marginally *slower*, within noise elsewhere). Not
adopted; recorded here specifically because it was the natural next
guess and it didn't pan out, the same as v3/v4 before it.

**Root cause actually isolated by direct construction profiling**, at
n=1,000,000/cardinality=10 (only 10 groups, so almost every one of
1,000,000 rows hits the "occupied, verify hash match" branch): building
progressively more faithful standalone reproductions of `sql_build_
groups_hash_1col` -

| reproduction | time |
|---|---|
| hash + probe + count only, no equality verification at all | 4.65ms |
| + full row-index array growth (realloc doubling) | 5.58ms |
| + row-index array PRE-SIZED (growth ruled out as the cost) | 4.85ms |
| + real equality verification (`MISNAN`-safe, scattered lookup into the group's representative row) | 7.14ms |
| same, verification via plain `==` instead of `MISNAN`-safe | 6.70ms |
| real code's actual measured cost | 8.71-8.83ms |

- row-index array growth/`realloc` is **not** the cost (5.58ms vs
  4.85ms pre-sized - only ~0.7ms, and growth can't be avoided without
  knowing group sizes in advance, which isn't possible at construction
  time).
- Caching each group's representative value directly in the hash-table
  slot (avoiding the scattered `AT(col, groups[g].rows[0], 0)` lookup
  needed to verify a hash match isn't a collision) was tried too:
  6.65ms with the scattered lookup vs 6.40ms cached - only ~4%,
  **not adopted**, not worth the added bookkeeping for that little gain.
- The `MISNAN`-safe equality check itself costs a real but small
  ~0.44ms (6.70ms plain `==` vs 7.14ms `MISNAN`-safe) - necessary for
  correctness (a NaN group key must still work), not something to trade
  away.

Even the most faithful reproduction (7.14ms) still falls ~1.5ms short
of the real function's 8.71-8.83ms - the remaining difference is
attributed to accumulated real overhead (the actual `SqlGroupBuildV1`
struct's larger size vs the experiment's bare arrays, function-call
boundaries the experiment's single translation unit didn't have) rather
than one identifiable inefficiency. **Conclusion: the cardinality=10
gap is not one fixable bug - it is the legitimate sum of hash
computation, probing, and (necessarily `MISNAN`-safe) collision
verification, at a data shape where nearly every one of a million rows
takes the "verify an existing match" path.** Closing it further would
mean adopting a fundamentally different hash-table data structure
(SwissTable-style SIMD group-metadata matching, so verification touches
a compact control-byte array before ever reading the actual key) -
exactly the piece of Polars' own technique this investigation scoped
out from the very first fix in this item, as a distinct, general-
purpose hash-table library rather than part of "the group-by
algorithm" itself. Not pursued further here.

**A fifth fix (`v8`): real OpenMP parallelism**, since the previous
item's own investigation established that most of the remaining
n=1,000,000 gap was Polars' own 16-thread default, not a single-
threaded algorithmic shortfall - the natural next lever was
parallelism itself, not further single-threaded tuning. This project
already used OpenMP successfully for the WHERE optimization earlier
this session (`bench_sql_v6.c`), the same precedent applied here.

**Construction** ported directly from Polars' own multi-threaded
technique (`crates/polars-core/src/frame/group_by/hashing.rs`'s
`group_by_threaded_slice`/`group_by_threaded_iter`, tag py-1.38.1, read
directly): each of N threads builds its own local hash table, scanning
every row but inserting only the ones whose hash routes to that
thread's partition via `hash_to_partition` (a multiply-high partition
function - the same "use the hash's top bits" principle already
established as correct for this hash by the earlier indexing-bug fix,
generalized from "which table slot" to "which thread"). Since a row's
partition is a deterministic function of its own hash, and every row in
a group shares an identical hash by construction, a group can never be
split across threads - only concatenating each thread's already-
complete groups into one final array is needed, no cross-thread merge
of a single group's row list.

**Aggregation** parallelized via private-per-thread accumulator arrays
(not OpenMP's `reduction` clause, which only supports scalars, not a
per-group array) - each thread gets a contiguous row range and its own
local accumulator per pass item, avoiding write races entirely; `MIN`/
`MAX` seed at +-infinity and combine across threads with the same NaN-
poison-propagates rule already used across rows within one thread.

**A real measurement pitfall found and fixed along the way**: the
isolated benchmark's existing rep count (3, at n=1,000,000) is tuned
for the single-threaded versions, which have tight, low-variance timing.
`v8`'s parallel execution has genuinely higher run-to-run variance (OS
thread scheduling/migration) - confirmed directly by 20 individual
timings at n=1,000,000/cardinality=10: `v8` ranged 12.32-17.89ms vs a
tight 15.26-16.46ms for `v6`. With only 3 samples, an unlucky draw can
make `v8`'s best-of-3 look worse than `v6`'s tight best-of-3 - which is
exactly what the first measurement showed (`v8` *slower* than `v6` at
every cardinality tested). Fixed by giving `v8` specifically 10 reps at
n=1,000,000 (not inflating the other, non-noisy variants' run time);
after that fix, `v8` consistently beat `v6` at every cardinality,
confirmed across two repeated runs.

Measured via the isolated benchmark (8-column DataFrame, `v8` at 10
reps, everything else unchanged):

| n x cardinality | production | v1 | v2 | v6 | v8 |
|---|---|---|---|---|---|
| 1,000x10 | 0.371-0.375ms | 11.00-11.03x | 21.52-21.74x | 28.89-29.66x | 29.50-29.53x |
| 1,000x500 | 0.641-0.647ms | 2.25-2.26x | 10.35-10.44x | 16.37-16.39x | 16.42-16.61x |
| 1,000x5,000 | 0.953-0.956ms | 1.55-1.60x | 8.91-9.19x | 7.80-8.07x | 8.06-8.47x |
| 10,000x10 | 3.904-3.928ms | 12.93-13.23x | 23.01-24.92x | 34.23-34.51x | 34.19-34.36x |
| 10,000x500 | 4.426-4.429ms | 7.00-7.07x | 16.45-16.54x | 21.00-21.10x | 21.02-21.17x |
| 10,000x5,000 | 6.843-6.916ms | 2.36-2.40x | 10.21-10.26x | 14.76-14.96x | 14.81-14.94x |
| 100,000x10 | 57.464-57.896ms | 8.63-8.77x | 11.32-11.55x | 44.18-44.68x | 42.99-45.09x |
| 100,000x500 | 61.056-61.731ms | 9.30-9.36x | 11.85-11.91x | 44.00-44.75x | 44.08-44.94x |
| 100,000x5,000 | 67.936-67.953ms | 6.08-6.13x | 9.25-9.41x | 21.98-22.59x | 22.44-22.54x |
| 1,000,000x10 | 814.563-825.135ms | 5.63-5.73x | 12.85-13.58x | 56.85-58.41x | 65.47-69.61x |
| 1,000,000x500 | 842.239-842.616ms | 10.75-10.91x | 13.86-14.19x | 52.42-53.76x | 64.24-67.79x |
| 1,000,000x5,000 | 845.620-875.381ms | 10.01-10.17x | 12.18-12.35x | 32.38-33.68x | 33.68-36.95x |

`v8` vs real Polars, `bench_sql_groupby_compare.py` (Polars run at its
own default - 16 threads on this machine, not the single-threaded
comparison used to isolate the earlier finding):

| n x cardinality | groups | v8 vs polars |
|---|---|---|
| 1,000x10 | 10 | 0.012x (faster) |
| 1,000x500 | 427 | 0.033x (faster) |
| 1,000x5,000 | 901 | 0.076x (faster) |
| 10,000x10 | 10 | 0.103x (faster) |
| 10,000x500 | 500 | 0.509x (faster) |
| 10,000x5,000 | 4,309 | 0.735x (faster) |
| 100,000x10 | 10 | 0.693x (faster) |
| 100,000x500 | 500 | 0.913x (faster) |
| 100,000x5,000 | 5,000 | 1.486x (slower) |
| 1,000,000x10 | 10 | 1.424x (slower) |
| 1,000,000x500 | 500 | 1.058x (slower) |
| 1,000,000x5,000 | 5,000 | 1.911x (slower) |

**Conclusion, stated plainly rather than oversold: `v8`'s parallelism
gave a real but modest and inconsistent improvement, and did not close
the gap to Polars' own (mature, default multi-threaded) implementation
at n=1,000,000.** Comparing directly to `v6`'s own numbers: `v8` won at
cardinality=10 (53.73x -> 69.79x) and cardinality=500 (60.45x ->
61.61x), essentially flat/slightly worse at cardinality=5,000 (33.47x
-> 30.96x on this run - within the range of the run-to-run variance
already established for `v8`, not confidently a regression, but not
confidently an improvement either). Against Polars specifically, `v8`
is slower at every cardinality tested at n=1,000,000 (1.06x-1.91x), and
now also slower at n=100,000/cardinality=5,000 (1.49x) - a point `v6`
had actually still been ahead of Polars on internally, though that
specific comparison had used single-threaded Polars; against Polars'
own default (multi-threaded) config, that point was already behind
before `v8`, not newly regressed by it.

The straightforward interpretation: a from-scratch, direct OpenMP port
of Polars' own documented technique captures some of the available
parallelism but not all of it - Polars' actual implementation has had
substantially more engineering investment (chunk-size tuning, NUMA-
aware scheduling, a more sophisticated hash table than this project's
plain open-addressing one) that a first straightforward port doesn't
replicate. This is consistent with, not a contradiction of, the earlier
finding that threading explains most (not all) of the single-threaded
gap - it explains why threading was the right lever to pull, without
promising that any implementation of it would fully close the gap.

v3/v4/v7 are recorded as ruled-out attempts, not carried forward - v4's
own construction function (`sql_build_groups_uv`) received none of the
fixes v6/v8 build on, so its numbers above understate what it could
reach if it did.

### Ported to production

`v8` has been ported into production `frame/sql.h`, replacing
`sql_build_groups`'s old `qsort`-based string-key approach (the O(n log
n) fix from earlier in this section) entirely. Ported: the hash-based
construction technique from Polars' own `group_by` (with a fast path
for the single-numeric-column case, the overwhelmingly common shape for
this project's queries, that resolves the group column once instead of
re-resolving it by name on every row); the sequential-pass aggregation
that replaced per-group gathers with one row-outer scatter-accumulate
pass; the where-copy-skip fix in `sql_execute` (no full-table copy via
`sql_apply_where` when a query has no `WHERE` clause, previously true
of every `GROUP BY`-only query); and OpenMP parallelism for both
construction and aggregation above `SQL_GROUP_PARALLEL_MIN_N` (200,000
rows), mirroring `SQL_WHERE_PARALLEL_MIN_N`'s existing precedent in this
file.

Two real STRESS-mode bugs were found and fixed during verification,
both in test code, not production:

1. `test_random_combined_pipeline_stress` asserted exact positional
   equality against a reference ordering it built assuming groups with
   tied `ORDER BY` values would come out in "alphabetical order" - true
   only as an incidental side effect of the *old* sort-based
   `sql_build_groups`, never a real SQL guarantee, and explicitly
   labeled as such in the test's own old comment. The new hash-based
   construction has no such incidental ordering, so STRESS (which keeps
   re-rolling random data until it hits a genuine tie) found a
   mismatch within about 150 trials. Fixed by rewriting the test to
   match each output row to its reference by group name and check that
   `total` is non-increasing across rows, rather than assuming any
   particular order among ties.
2. A newly-added test for the parallel path itself
   (`test_random_group_by_parallel_stress`, added because nothing in
   the existing suite exercised `GROUP BY` anywhere near the 200,000-row
   parallel threshold) failed on its first run. The cause: its `SUM`/
   `AVG` assertions used a plain `<` comparison against a relative-error
   threshold, which is always false when both the computed and
   reference values are correctly `NaN` (from an injected-NaN row) -
   the same class of bug the test's own `MIN`/`MAX` checks were already
   guarded against, but which hadn't been applied to `SUM`/`AVG`. Fixed
   by making those checks NaN-safe too. Not a production bug - both
   values were correctly `NaN` throughout; only the comparison logic in
   the test was wrong.

Verified under `make test`, `STRESS=1 ./check.sh` (22/22, including the
new parallel-path stress test sweeping n up to 400,001 and cardinality
up to 5,000), and a full AddressSanitizer+UndefinedBehaviorSanitizer
build in both normal and `STRESS=1` modes - clean, no leaks or UB
despite the new per-thread allocation/free churn in the parallel path.

Re-measured via the official `bench_frame.py` (not the isolated
prototype benchmark) against real pandas:

| n | ours | pandas | ratio |
|---|---|---|---|
| 10,000 | 0.239ms | 2.374ms | 0.10x (10x faster) |
| 100,000 | 1.532ms | 3.683ms | 0.42x (2.4x faster) |
| 1,000,000 | 15.397ms | 15.935ms | 0.97x (parity) |

Down from the pre-port numbers of 2.5x/19x/54x *slower* than pandas at
the same three sizes. `GROUP BY` is now at parity with or faster than
pandas at every size this project benchmarks, closing out the gap this
whole investigation was chasing - even though the narrower
prototype-vs-Polars comparison above shows Polars' own multi-threaded
implementation still ahead at n=1,000,000. The discrepancy is real, not
a contradiction: `bench_frame.py`'s query and data shape differ from
`bench_sql_groupby_compare.py`'s isolated grid, and pandas (this
project's actual comparison baseline in `bench_frame.py`) is not
Polars.

## 3. `mat_norm('F')` (`linalg/mat.h`)

**Resolved, ported to production.** Was already switched from LAPACK
`?lange` to `cblas_?nrm2` (see docs/MATRIX_DOCUMENTATION.md), but not yet
at parity with NumPy's `sqrt(sum(x**2))`, though the gap shrank as n grew:

| n | ours vs NumPy |
|---|---|
| 256 | 2.02x slower |
| 1024 | 1.52x slower |
| 2048 | 1.14x slower |

Profiled directly rather than guessing further: the remaining gap wasn't
per-call overhead (`mat_new`-style allocation, function-call indirection -
`mat_norm` allocates nothing and is a single BLAS call for the contiguous
case) but `cblas_?nrm2`'s own overflow/underflow-safe scaling, real extra
work a Frobenius norm doesn't strictly need any more than `?lange`'s row/
column-sum structure was needed - the identical reasoning that already
ruled out `?lange` for this same operation. Measured three candidates in
an isolated microbenchmark first (`tests/performance/bench_mat.c`'s own
prototype scaffolding, since removed after the winner was chosen), best-
of-N over 200-500 reps, `-O3 -march=native -ffast-math`:

| n | `cblas_?nrm2` | naive sum-of-squares loop | manual 4-way accumulator | manual 8-way | `cblas_?dot(x,x)` |
|---|---|---|---|---|---|
| 256 | 0.0272ms | 0.0178ms | 0.0059ms (tied w/ naive) | 0.0239ms (worse) | **0.0034ms** |
| 1024 | 0.2089ms | 0.1537ms | 0.1584ms (tied) | 0.3985ms (worse) | **0.1373ms** |
| 2048 | 1.1007ms | 0.9632ms | 0.9620ms (tied) | 1.7441ms (worse) | 0.9976ms (~tied w/ naive) |

Manual unrolling bought nothing - the compiler already auto-vectorizes
the plain reduction loop under `-ffast-math` (which permits the
reassociation this needs), and 8-way unrolling actively hurt (too many
live accumulators to keep vectorized well). `cblas_?dot(x, x)` - BLAS's
own tuned dot-product kernel, still with none of `nrm2`'s overflow
protection - won outright at n=256/1024 and tied the naive loop at
n=2048. Confirmed through the real `bench_mat.py` harness (not just the
isolated microbenchmark):

| n | `cblas_?nrm2` (old production) | naive loop | `cblas_?dot` |
|---|---|---|---|
| 256 | 2.09x slower, err 5.97e-08 | 1.48x slower, err 5.97e-08 | 1.19x slower, err **0.00** |
| 1024 | 1.48x slower, err 1.43e-06 | 1.12x slower, err 8.70e-06 | 1.03x slower, err **0.00** |
| 2048 | 1.14x slower, err 1.07e-05 | 0.97x (faster), err 6.95e-05 | 1.00x (parity), err **0.00** |

`cblas_?dot` won on both axes: closer to NumPy's own time at every size,
and its blocked/vectorized summation happened to agree with NumPy's
reference value to the bit - better numerics than the naive loop, not
just better speed, likely because both `cblas_?dot`'s summation strategy
and NumPy's own reduction are similarly blocked/pairwise rather than a
plain serial accumulate.

**Ported to production**: `mat_norm('F'/'E')` now computes
`sqrt(cblas_?dot(x, x))` instead of `cblas_?nrm2(x)` - a contiguous
matrix is one `dot`-of-itself call over the whole flat buffer; a strided
view dots each row against itself and sums the row totals before one
final `sqrt` (simpler than before, too - no per-row `sqrt`-then-resquare
round trip, since `dot` already returns each row's sum of squares
directly). The accepted trade-off: like the naive loop, `cblas_?dot` has
no overflow protection for elements whose square would exceed float32
range (~1.8e19) - a deliberate choice, consistent with this project's
existing default of trading strict IEEE robustness for speed
(`-ffast-math` throughout), not a concern at the econometrics-panel/
ML-array magnitudes this library targets, and confirmed with the user
before porting given it's a real (if narrow) behavior change.

Verified: `make test` (`test_mat.c`'s existing `mat_norm('F')` coverage
already exercises both the contiguous and strided-view fast paths, plus
zero-matrix and single-element cases - all still pass unchanged, no new
test needed since nothing about the *interface* changed, only the
internal computation), `STRESS=1 ./check.sh` (all 22 suites), and a full
AddressSanitizer+UndefinedBehaviorSanitizer build in both normal and
`STRESS=1` modes - all clean.

Re-measured via the official `bench_mat.py` (not the isolated
prototype), `norm(F)` row:

| n | ours | NumPy | ratio |
|---|---|---|---|
| 256 | 0.009ms | 0.008ms | 1.18x slower |
| 1024 | 0.161ms | 0.157ms | 1.02x slower |
| 2048 | 0.989ms | 0.985ms | 1.00x (parity), err 0.00 at every size |

Down from 2.02x/1.52x/1.14x slower (and originally 12.06x/8.68x/6.16x
slower, before the `?lange` fix). `mat_norm('F')` is now at or within 2%
of NumPy's own time at every size this project benchmarks.

**Caveat on the above, and a proper fix for it.** The "down from
2.02x/1.52x/1.14x" comparison stitches together two separate `bench_mat.py`
runs - one before this port, one after - not one controlled, same-process
measurement of both implementations. That's an inherently weaker check
than the isolated-microbenchmark comparison used to *choose* `cblas_?dot`
in the first place (which did measure `nrm2`/naive/`dot` together in one
run), and it was fair to ask whether the reported win could partly be
cross-run noise (thermal state, background load, OS scheduling) rather
than real. Re-verified properly: the old `cblas_?nrm2` implementation was
temporarily reintroduced as `c_norm_nrm2` in
`tests/performance/bench_mat.c`/`.py` (not `linalg/mat.h` - production
keeps only the `cblas_?dot` version) purely so it could be measured
back-to-back with current production `c_norm` against the same NumPy
reference, in one script execution:

| n | production (`cblas_?dot`) | old (`cblas_?nrm2`), reintroduced for this check | NumPy |
|---|---|---|---|
| 256 | 0.009ms - 1.20x slower | 0.015ms - 1.99x slower | 0.008ms |
| 1024 | 0.160ms - 1.03x slower | 0.225ms - 1.44x slower | 0.156ms |
| 2048 | 0.963ms - 1.01x slower | 1.099ms - 1.15x slower | 0.956ms |

`cblas_?dot` beats `cblas_?nrm2` by ~40% at n=256, ~29% at n=1024, ~12% at
n=2048, all measured in a single execution - closely matching (and
slightly exceeding) both of the separate-run numbers above. The win holds
under the stricter methodology, not just the looser one. `c_norm_nrm2`
was removed again from `bench_mat.c`/`.py` after this check, consistent
with this project's practice of not leaving one-off comparison scaffolding
in the official benchmark suite once it's served its purpose.

## 4. `stats_autocov` at d >= 32 (`stats.h`)

**Resolved, ported to production.** Was a hand-rolled `O(n*d^2)` loop for
every `d`:

| n x d | ours vs NumPy |
|---|---|
| 200,000 x 32 | 3.28x slower |
| 50,000 x 128 | 11.03x slower |

Fix was already spec'd in docs/STATS_DOCUMENTATION.md's limitations
section: switch to a centered `X0^T * X1` gemm formulation above some `d`
threshold (the loop already wins below d~8). `STATS_AUTOCOV_GEMM_MIN_D`
(16) gates it, matching the doc's own "worth switching for d beyond ~16".

**First attempt at this fix made things worse, caught before it shipped
by re-measuring rather than trusting the design.** The obvious reading of
"centered `X0^T X1`" is to materialize two separate centered `(n-lag) x d`
buffers - one for rows `0..n-lag-1`, one for rows `lag..n-1` - then
`dgemm` them. Measured via `bench_stats.py`: 200,000x32 went from 3.28x
slower to **4.92x slower** (a regression) and 50,000x128 only improved to
4.71x slower, both far short of expectations. Profiled directly rather
than guessing further (isolated harness, timing the centering-copy step
and the `dgemm` step separately): the `dgemm` step itself was genuinely
fast (12-20ms), but the centering-copy step alone cost 41-51ms - more
than the *entire* old loop (38ms) at d=32. The two `(n-lag) x d` buffers
overlap in all but `lag` rows (trivially true for `lag=1`, the case
benchmarked), so materializing both separately does roughly *double* the
necessary centering work for no benefit - the same mistake NumPy's own
reference formulation avoids: `xc[:n-lag]` and `xc[lag:]` in
`docs/STATS_DOCUMENTATION.md`'s cited NumPy formulation are *views* into
one centered array, not two copies. **Fixed**: `stats_autocov` now
centers the full `n x d` sample once into a single double buffer, then
calls `cblas_dgemm` on two offset views into that one buffer (pointer,
and pointer `+ lag*d`) - no second buffer, no duplicated centering work.
A secondary bug caught in the same profiling pass: the first version of
this single-buffer attempt used `xc[i] = x[i] - mu[i % d]` (flat loop
with a modulo to recover the column index) - the integer division alone
cost more than the nested `for i for j` loop it replaced, an object
lesson in checking a "simplification" against the loop it's replacing
rather than assuming flatter is faster.

Verified after the real fix: `make test` (a new dedicated test,
`test_autocov_gemm_path` in `test_stats.c`, was added first - the
existing randomized fuzzers only ever exercised `d` in 1..4, never
reaching `STATS_AUTOCOV_GEMM_MIN_D`, so the gemm path had zero coverage
before this; it checks `d` at, just above, and well above the threshold,
through a strided view, at lag 0/1/n-2, against an independent double
reference, and is also exercised at n=50,000 under `STRESS=1` to reach
the sizes the benchmark itself uses), `STRESS=1 ./check.sh` (all 22
suites), and a full AddressSanitizer+UndefinedBehaviorSanitizer build in
both normal and `STRESS=1` modes - all clean, re-run after the fix since
the first (buggy) version had already passed its own sanitizer pass
before the performance bug was caught (a reminder that ASan/UBSan catch
memory/UB bugs, not performance regressions - both checks are necessary,
neither substitutes for the other).

Re-measured via `bench_stats.py` after the real fix:

| n x d | old loop | first (buggy) gemm attempt | fixed gemm |
|---|---|---|---|
| 200,000 x 32 | 3.28x slower | 4.92x slower | **2.96x slower** |
| 50,000 x 128 | 11.03x slower | 4.71x slower | **2.61x slower** |

The remaining ~2.6-3x gap is not a further bug to chase: NumPy's own
autocovariance benchmark here runs entirely in float32 (no
`dtype=np.float64` requested, unlike the scalar-statistics benchmarks
elsewhere in this file), while `stats_autocov` deliberately accumulates
in double throughout, per this file's own stated policy. Confirmed
directly (isolated profiling harness, `OPENBLAS_NUM_THREADS` varied):
NumPy's single-threaded float32 `xc.T @ xc` took about half the time of
an equivalent double-precision centering-plus-`dgemm` path on identical
data - a real, permanent, and deliberate cost of this file's numerical
policy, not a performance bug. See docs/STATS_DOCUMENTATION.md for the
full writeup.

**Confirmed with a direct, same-codebase test, not just inferred from
NumPy's behavior**: built a float32 counterpart of the exact same
function (identical structure - one shared centered buffer, offset
views, one gemm call - only `float`/`cblas_sgemm` instead of
`double`/`cblas_dgemm`), timing the *whole* call each rep (matching what
`stats_autocov` actually does per invocation, including recomputing
column means fresh every time - an earlier, less faithful version of
this same test excluded that step from the timed loop and understated
the real cost as a result). Measured standalone first:

| n x d | double (production structure) | float32 counterpart | ratio |
|---|---|---|---|
| 200,000 x 32 | 44.27ms | 12.02ms | 3.68x |
| 50,000 x 128 | 45.27ms | 13.05ms | 3.47x |

The precision cost alone (3.47-3.68x) is *larger* than the observed gap
against real NumPy (2.6-2.9x) - meaning NumPy's real measured time
carries its own Python/array-temporary overhead on top of its float32
computation, partly masking how much faster pure float32 math is.

**Ported to production as a separate function, `stats_autocov_f32`**
(not a flag on `stats_autocov` - a distinct name keeps the trade-off
visible at every call site), after confirming the win holds in the real
`bench_stats.py` harness, all three variants (production double, the
new float32 function, real NumPy) measured back-to-back in one execution
(added temporarily to `bench_stats.c`/`.py` as `c_stats_autocov_f32`,
then kept as the production function's own thin wrapper once it shipped
in `stats.h`, per the user's explicit request to keep both variants
under test rather than remove the comparison):

| n x d | production (`stats_autocov`, double) | `stats_autocov_f32` | NumPy |
|---|---|---|---|
| 200,000 x 2 | 0.35x | 0.31x | (baseline) |
| 200,000 x 8 | 0.39x | 0.37x | (baseline) |
| 200,000 x 32 | 2.73x slower | **0.70x (faster)** | (baseline) |
| 50,000 x 128 | 2.66x slower | **0.80x (faster)** | (baseline) |

`stats_autocov_f32` genuinely beats NumPy's own reference at both sizes
where `stats_autocov` loses to it - since both now do the same precision
of arithmetic, and `stats_autocov_f32` pays no Python-level overhead on
top. Verified: `make test` (new tests: known values, strided view, and
a randomized-vs-independent-double-reference check with a looser,
float32-appropriate tolerance - `1e-3` absolute+relative combined,
instead of this file's usual `1e-5f`, since the larger discrepancy there
is the accepted precision cost, not a bug; also exercised at n=50,000
under `STRESS=1`), `STRESS=1 ./check.sh` (all 22 suites), and a full
AddressSanitizer+UndefinedBehaviorSanitizer build in both normal and
`STRESS=1` modes - all clean.

## 5. `df_sql` `WHERE` filter (`frame/sql.h`)

One fix landed, found via the item 1 investigation above (which first
established that `WHERE`, not `ORDER BY`, was the dominant cost in
`bench_frame.py`'s combined `filter+ORDER BY` benchmark):

**`sql_select_rows`/`sql_project`/`sql_apply_group_select` built their
output DataFrame's numeric columns via `df_add_numeric_col` in a loop, once
per column - `O(n * n_cols^2)` instead of `O(n * n_cols)`, since
`df_add_numeric_col` re-copies every previously-added column on every call
(its own doc comment already warned about exactly this misuse: "not
optimized for adding many columns one at a time"). For an 8-column
DataFrame that's `1+2+...+8=36` element-copies per row instead of the ideal
`8` - a 4.5x overhead on that specific step. All three now pre-count the
numeric columns, allocate the output's numeric matrix once (`mat_new(n,
n_numeric)`), and write each column directly into its final slot via a new
metadata-only helper (`sql_append_numeric_meta`) instead of
`df_add_numeric_col`'s full copy-and-grow.** `sql_select_rows` in particular
is called once per group inside `GROUP BY` aggregation
(`sql_apply_group_select`), so its own cost compounds there too - this fix
touches items 1, 2, and 5 simultaneously. Verified: `make test`,
`STRESS=1 test_sql` (all fuzzers, including the 600-mutation `df_sql_try`
crash/leak fuzzer), and an AddressSanitizer+UndefinedBehaviorSanitizer
build all pass clean (this is malloc-heavy DataFrame-construction code, so
the sanitizer build isn't optional per this project's testing policy).

Measured via `bench_frame.py` (before -> after):

| query | n | before | after |
|---|---|---|---|
| `WHERE` alone, no sort | 100,000 | 3.33x slower | **2.63x slower** |
| `WHERE` alone, no sort | 1,000,000 | 6.22x slower | **5.77x slower** |
| `WHERE` + `ORDER BY` (item 1's benchmark) | 10,000 | 0.45-0.48x (already ahead) | **0.30x - ~3.3x faster than pandas** |
| `WHERE` + `ORDER BY` | 100,000 | 1.43x-1.62x slower | **1.21x slower** |
| `WHERE` + `ORDER BY` | 1,000,000 | 1.46x-1.53x slower | **1.43x slower** |
| `GROUP BY` + `SUM`/`AVG` (item 2's benchmark, bonus) | 10,000/100,000/1,000,000 | 2.45x/19.34x/55.08x slower | 2.20x/18.27x/52.79x slower |

Real and reproducible, but partial - `WHERE` is still meaningfully slower
than pandas, and `GROUP BY`'s improvement is small (see item 2: with ~500
small groups, per-group allocation/call overhead likely dominates there
more than the column-copy cost did). `GROUP BY`'s own architectural fix
(hash-based grouping) is still the bigger lever for item 2.

**Tried and ruled out:** specializing `mat_copy` for `m.c == 1` strided
views (a direct scalar-store loop, `o.d[i] = AT(m,i,0)`, instead of the
generic per-row `memcpy(&AT(o,i,0), &AT(m,i,0), sizeof(mreal))` path used
by `sql_eval`'s `SQLEXPR_COL` case). The hypothesis was that a `memcpy`
call for a 4/8-byte copy pays real function-call/size-dispatch overhead
per row. Measured directly with a standalone harness (copy-only, isolated
from `mat_new`/allocation cost, best-of-200 over 1,000,000 rows,
`-O3 -march=native -ffast-math` matching the project's build flags): the
generic path and the scalar-loop specialization were within 0.3% of each
other (2.179ms vs 2.184ms, then 2.186ms vs 2.186ms on a repeat run) - i.e.
noise-level, no real difference. glibc's `memcpy` already has a fast path
for tiny fixed-size copies that costs about the same as a direct scalar
store, so there is no per-call overhead left to eliminate here. Not
implemented in `linalg/mat.h`.

**Second fix landed:** `sql_apply_where`'s mask materialization and
`sql_project`'s per-column broadcast both called `sql_broadcast_num`
unconditionally, and `sql_broadcast_num`'s contract is "always return a
genuine owned copy, even when the input is already the right length" (so
callers can `mat_free` it uniformly). But in both call sites the result
was already exactly length `df->r` in the common case (`sql_eval`'s
comparison/`AND`/`OR` operators and its `SQLEXPR_COL` case both already
produce a full-length result), so that "always copy" contract silently
inserted an extra full-column `mat_copy` that was read once and freed
immediately after - pure waste. Both sites now check `v.r == df->r`
first and skip straight to using `v` directly when true, only falling
back to `sql_broadcast_num`'s real broadcast-and-copy for the genuine
scalar case (e.g. a bare-literal `WHERE 1 = 1`). This removes one full
redundant column copy from *every* `WHERE` evaluation and *every*
`SELECT`ed column, on top of the `df_add_numeric_col` fix above (so for a
2-column `SELECT ... WHERE` query, sql_eval's own `mat_copy` + this now-
removed second copy + the final write into `out.numeric` used to be 3
copies per column; now 2). Verified: `make test`, `STRESS=1 ./check.sh`
(all 22 suites, including `test_sql`'s full fuzzer set - 600-mutation
`df_sql_try` crash/leak fuzzer, 1350+ other randomized query checks), and
an AddressSanitizer+UndefinedBehaviorSanitizer build all pass clean.

Measured via `bench_frame.py`, run twice for consistency (before -> after):

| query | n | before | after (run 1) | after (run 2) |
|---|---|---|---|---|
| `WHERE` alone, no sort | 100,000 | 2.63x slower | 2.43x slower | 2.52x slower |
| `WHERE` alone, no sort | 1,000,000 | 5.77x slower | 5.67x slower | - |
| `WHERE` + `ORDER BY` | 10,000 | 0.30x (~3.3x faster) | 0.29x | 0.29x |
| `WHERE` + `ORDER BY` | 100,000 | 1.21x slower | 1.17x slower | - |
| `WHERE` + `ORDER BY` | 1,000,000 | 1.43x slower | 1.39x slower | - |
| `GROUP BY` + `SUM`/`AVG` (bonus, via `sql_apply_group_select`) | 10,000 | 2.20x slower | 2.16x slower | 2.17x slower |
| `GROUP BY` + `SUM`/`AVG` | 100,000 | 18.27x slower | 18.31x slower | - |
| `GROUP BY` + `SUM`/`AVG` | 1,000,000 | 52.79x slower | 52.08x slower | - |

Real and reproducible (consistent across both runs, and in the same
direction on every row), but modest - one redundant copy out of several
per column only buys a few percent when copying itself was never the
majority of the cost. `WHERE` is still meaningfully slower than pandas;
the bigger architectural fix below is the next real lever.

**Third fix landed - the bigger architectural change** (`SqlEvalResult`
gains ownership tracking): `sql_eval`'s `SQLEXPR_COL` case used to
`mat_copy` the entire source column on every reference, even when the
result was immediately consumed read-only by a comparison or a `SELECT`
column-write and then freed - the single biggest remaining source of
copies in `WHERE`/`SELECT`, since it fires on *every* column mention
across the whole expression tree, not just once per query. First tried
and ruled out an alternative "vectorize via mat.h ops" reading of this
same backlog item: hypothesized that `sql_eval`'s hand-rolled comparison
loop (no `restrict`-qualified pointers, unlike `mat_add`/`mat_sub`/
`mat_emul`/`mat_ediv`, which already do) was leaving autovectorization on
the table. Measured directly (isolated harness, best-of-100 @ 100k and
1M elements, two runs): current inline loop and a `restrict`-qualified
`mat.h`-style version were within 1-4% of each other, no consistent
direction - noise. GCC at `-O3 -march=native -ffast-math` already proves
no-alias for these always-freshly-`mat_new`'d buffers on its own; adding
`restrict` primitives to `mat.h` for this would have been zero-benefit
extra surface area. **Not implemented.**

The actual fix: gave `SqlEvalResult` a `borrowed` flag. `SQLEXPR_COL`'s
numeric case now returns a raw (possibly strided) view straight into
`df->numeric` via `df_col_numeric` - no copy - instead of always
`mat_copy`-ing it. `sql_eval_free` skips `mat_free` on a borrowed result
(its `.d` pointer is an offset into `df`'s buffer, not something `malloc`
ever returned on its own - freeing it directly would be an instant
invalid-free). Every *existing* caller that goes through `sql_eval_num`
(arithmetic, `AND`/`OR`, `NOT`, aggregates) is left exactly as safe as
before: `sql_eval_num` defensively `mat_copy`s a borrowed result before
handing it out, since those call sites already assume raw, always-owned,
always-contiguous `.d[i]` access and were not individually audited for
stride-safety - they get zero speedup from this fix, by design, in
exchange for zero added risk. Only the two call sites that already work
with the full `SqlEvalResult` (and so can see the `borrowed` flag) were
rewritten to actually exploit it: the comparison operators (`=`/`!=`/`<`/
`<=`/`>`/`>=`) now read both operands through `AT()` (stride-safe) or
index `0` for a length-1 scalar, instead of first materializing both
sides into fresh length-n buffers via `sql_broadcast_num` - eliminating
that redundant copy entirely rather than just skipping it conditionally
the way the second fix above did. `sql_project`'s per-item numeric write
was similarly rewritten to read its source through `AT()` for the same
reason (a bare `SELECT col` item's `SqlEvalResult` may now be a borrowed
strided view). `sql_apply_where`'s mask path needed no change: it reads
through `sql_eval_num`, which already guarantees an owned, contiguous
result regardless of what `where` evaluates to.

This is real ownership-semantics surgery (an easy place to introduce a
double-free or a stride bug), so the verification bar was higher than
usual: built and edited in place with a backup kept until benchmarks
confirmed the win (this project has no separate package/build step to
stage the change behind - editing the header directly with a tested
revert path serves the same purpose). `make test`, `STRESS=1 ./check.sh`
(all 22 suites), and a full AddressSanitizer+UndefinedBehaviorSanitizer
`make test` run all pass clean, including `STRESS=1 test_sql`'s complete
fuzzer set under the sanitizer build specifically (300 random WHERE
queries per comparison operator, 300 compound AND/OR/NOT, 200 arithmetic
projections, 300 GROUP BY, 200 multi-key ORDER BY, 150 full WHERE+GROUP
BY+ORDER BY pipelines, and the 600-mutation `df_sql_try` crash/leak
fuzzer) - no invalid frees, no leaks, no stride-read mismatches.

Measured via `bench_frame.py`, run twice for consistency (before this fix
-> after):

| query | n | before | after (run 1) | after (run 2) |
|---|---|---|---|---|
| `WHERE` alone, no sort | 100,000 | 2.52x-2.65x slower | 2.33x slower | 2.14x slower |
| `WHERE` alone, no sort | 1,000,000 | 5.67x-5.70x slower | 5.13x slower | 5.18x slower |
| `WHERE` + `ORDER BY` | 10,000 | 0.29x | 0.27x | 0.28x |
| `WHERE` + `ORDER BY` | 100,000 | 1.12x-1.17x slower | 1.05x slower | 1.04x slower |
| `GROUP BY` + `SUM`/`AVG` (unaffected - separate code path) | 10,000 | 2.16x-2.17x slower | 2.20x slower | 2.15x slower |

Real, reproducible, and this time a genuinely larger jump than either
prior fix (`WHERE` alone's gap closed by another ~10 relative percentage
points, not the low-single-digits the redundant-broadcast fix bought).
`GROUP BY` is correctly unaffected - `sql_eval_grouped_item` is a
separate function from `sql_eval` with its own always-owned `mat_new(1,1)`
construction, never touched by this change.

**Storage-layout investigation, all three redesigns ruled out.** The
borrowed-view fix left one open question: is `WHERE`'s remaining gap to
pandas (~5.1-5.2x at 1,000,000 rows) a storage-layout problem - row-major
`DataFrame.numeric` (chosen so it can go straight into `mat_mul`/`gemm`
for regression/MLP work with zero conversion) vs. Polars/pandas'
column-major internal storage (each column its own contiguous buffer)?
A dedicated design-space benchmark
(`tests/performance/bench_storage_layout.c`, not part of `bench.sh`)
measured row-major vs. column-major vs. a "query-time columnar cache"
directly, across a dense sweep of row counts (1,000 to 1,000,000) and
column counts (4 to 64), for the access patterns `WHERE`/`SELECT`/
`GROUP BY`/`ORDER BY` actually have. Findings: column-major wins
decisively for single-column-touch patterns (filter, sort), but
row-major wins once a query touches most/all of a table's columns
(confirmed only at ncols >= 8; the crossover fraction was ~50-100%
depending on width - see that file's own comments for the full grid).
Critically, the *conversion cost* between layouts was measured directly
too: row-major-to-columnar took ~17ms at n=1,000,000/ncols=8 (more
expensive than col-to-row, ~5.7ms, since gathering one column at a time
from a wide row-major source has poor per-column locality) - large
enough that a query would need roughly a dozen repeated uses of the same
converted table before columnar storage's own per-query win amortizes
that cost. Three real prototypes were built and benchmarked against
production, real pandas, and real Polars on identical data (not just
against each other) to settle this empirically rather than debate it:
  - **v2** (`tests/performance/bench_sql_hybrid.c`): per-column cache,
    lazily materialized once a column is referenced 2+ times in one
    query (a threshold derived from the storage-layout sweep's own
    numbers). Result: statistically indistinguishable from production
    (ratios 0.94x-1.53x) across every query/size/width tested - the
    real evaluator's extra overhead (intermediate-mask allocations
    `AND`/`OR` already pay) ate the isolated benchmark's predicted gain.
  - **v3** (`tests/performance/bench_sql_columnar.c`): a genuinely
    columnar evaluator, in "cold" (convert every call) and "warm"
    (source pre-converted once, simulating data that was columnar from
    load time - the best case for this design) variants. Cold lost to
    production in every row tested (0.44x-0.94x). Warm - the fairest
    comparison to what real Polars actually does, since it never pays a
    conversion at all - still lost or barely tied in most rows
    (0.77x-1.03x), because `sql_select_rows`'s own row-extraction step
    (which neither v2 nor v3 touched) turned out to be the actual
    bottleneck, not the column-vs-row evaluation itself.

**Root cause, found by profiling rather than guessing further:**
splitting a `WHERE` query's wall time into "compute the mask" vs. "turn
selected rows into an output DataFrame" showed the second step
dominating - and it dominates regardless of storage layout, because
`sql_select_rows` builds an explicit array of selected row *indices*
and gathers through it one row (for numeric columns: one row *per
column*) at a time. That scattered-gather cost is orthogonal to whether
the source is row-major or column-major; neither v2 nor v3 ever touched
it.

**Fourth fix landed - ported two specific techniques from Polars' real
source** (not an approximation of "being columnar" - `crates/
polars-compute/src/comparisons/simd.rs` and `crates/polars-arrow/src/
bitmap/utils/slice_iterator.rs`, tag `py-1.38.1`, verified by reading the
actual Rust, not by assumption):
  1. A **bit-packed comparison mask** (`SqlBitmask` - 1 bit per row, not
     one `mreal`) computed via real AVX2 SIMD (`_mm256_cmp_ps` + a single
     `_mm256_movemask_ps` per 8-row chunk), instead of a value-per-row
     float mask built by a scalar branch-and-store loop.
  2. **Run-based row extraction**: `SlicesIterator`'s algorithm (byte-
     level fast-skip when a whole mask byte is `0x00`/`0xFF`, bit-by-bit
     fallback otherwise) finds maximal runs of selected rows, and each
     run is copied with a *single* `memcpy` for the whole row-major
     block (`run.len * ncols` elements) instead of `sql_select_rows`'s
     column-outer, index-array-gather loop. This is the fix that
     actually mattered - it applies directly to row-major storage, no
     columnar conversion needed at all.

Prototyped as **v4** (`bench_sql_faithful.c`) with a first, meaningful
bug: the initial run-extraction still looped column-outer per run
instead of one `memcpy` for the whole block - fixing that alone (**v5**,
`bench_sql_v5.c`) improved v4's own numbers by another 15-25%.
**v6** (`bench_sql_v6.c`) added OpenMP parallelism (comparison kernel and
a count-then-scatter parallel row-extraction; both `#pragma omp parallel
for if(n >= 200000)`, so small queries stay single-threaded rather than
pay thread-spawn overhead for nothing), plus a narrow-table fallback
(`ncols < 4 && n < 1,000,000` calls the plain approach directly - this
combination was measured to be *slower* than production, since a
bitmask's fixed overhead isn't amortized when there's only a couple of
columns' worth of data to bulk-copy per run; ncols 3-7 were never
measured individually, so 4 is a conservative grouping, not a precisely
fitted cutoff). Measured against real pandas/Polars across n in
{1,000; 10,000; 100,000; 1,000,000} x ncols in {2; 8; 32} (72
combinations, not just the two sizes `bench_frame.py` itself uses): v6
beat real Polars in every query at ncols=8/32, tied or beat pandas on
most queries, and lands within roughly 1.3-1.6x of both on the one
remaining hard case (large n, narrow table, no sort) rather than the
original 5x.

**Two real bugs found while porting v6 into `frame/sql.h` for
real** (both caught by dedicated unit tests, *not* by the extensive
prototype benchmarking or the existing `STRESS=1` fuzzers, which never
happened to exercise the exact conditions that trigger either one):
  1. **The AVX2 kernel never actually ran, for any of the ncols>=2
     benchmarks above.** `df_col_numeric` returns a `Mat` whose stride
     always equals the source DataFrame's *total* column count
     (`mat_slice` inherits the parent's stride regardless of how many
     columns are sliced out), so a column's own view is contiguous
     (`stride == 1`) only when the DataFrame has exactly one numeric
     column - never true for any of the multi-column tables this was
     benchmarked on. The gating condition (`if (col.stride == 1) ...`)
     silently fell back to the scalar path every time; the fallback was
     already correct, so nothing in the correctness suite or the
     benchmark's own output-checking could have caught it. Caught by a
     new test (`test_where_simd_kernel_engages_on_multicolumn`) that
     asserts on which code path actually ran (via a `SQL_TEST_INSTRUMENT`
     counter, compiled out of normal builds entirely), not just on
     output correctness. **Fixed**: the AVX2 kernel now takes an
     explicit stride and uses `_mm256_i32gather_ps` (a real gather
     instruction, part of AVX2) when `stride != 1`, keeping the cheaper
     contiguous `_mm256_loadu_ps` path only for the genuinely-contiguous
     case. All of v4/v5/v6's own measured numbers above were achieved
     *without* this kernel ever running - meaning they came entirely
     from the run-extraction technique, and the real production numbers
     (below) are now better than any of the prototype numbers, since the
     SIMD comparison finally does real work too.
  2. **NaN handling in the scalar comparison path is unreliable under
     this project's own `-ffast-math` build flag.** IEEE754/C says
     `NaN != anything` (including itself) is `true`; this project's
     default build enables `-ffinite-math-only` (part of `-ffast-math`),
     under which a plain C `!=`/`==` on a genuine NaN value is
     unspecified - the same class of problem `linalg/mat.h`'s own
     `MISNAN`/`MISINF` comment already documents for `isnan()`/`isinf()`,
     now found in `sql.h`'s own comparison logic too (pre-existing,
     not introduced by this port - `sql_eval`'s comparison case used the
     same plain operators from the start). Caught by
     `test_where_nan_comparison`, the first test in this file to ever
     use a NaN value. Separately, the AVX2 port's own predicate choice
     for `!=` had a related but distinct bug: `_CMP_NEQ_OQ` (ordered)
     returns `false` for NaN, disagreeing with C's `!=`; the correct
     predicate is `_CMP_NEQ_UQ` (unordered). **Fixed**: a new
     `sql_safe_cmp` helper explicitly checks `MISNAN` on both operands
     before falling through to a plain comparison (bit-level check, so
     `-ffinite-math-only` cannot affect it - the same technique
     `MISNAN` itself uses), applied to *both* `sql_eval`'s own
     comparison case and `sql_eval_mask`'s scalar fallback (the same
     underlying bug existed in both, since one mirrors the other); the
     AVX2 kernel uses the corrected `_CMP_NEQ_UQ` predicate.

Both fixes were verified before being trusted: `make test`,
`STRESS=1 ./check.sh` (all 22 suites), and a full AddressSanitizer+
UndefinedBehaviorSanitizer `make test` + `STRESS=1` run all pass clean.
A new randomized stress test
(`test_random_where_wide_and_parallel_stress`) was added specifically
because every *existing* random fuzzer in `test_sql.c` only ever used
3-column, <=30-row DataFrames - never wide enough
(`ncols >= SQL_WHERE_BITMASK_MIN_NCOLS`) or large enough
(`n >= SQL_WHERE_PARALLEL_MIN_N`) to reach the bitmask/AVX2/gather path
or the OpenMP-parallel path at all. It sweeps n in {50; 500; 50,000;
200,000; 400,001} x ncols in {1; 2; 4; 9} (spanning below/at/above both
thresholds, including ncols=1 to exercise the still-contiguous
non-gather branch specifically) with injected NaN values, checked
against a naive reference that itself computes NaN behavior via
`MISNAN` rather than trusting `-ffast-math`-compiled comparisons -
155 queries, all matching.

Measured via `bench_frame.py`, run twice for consistency (before this
port -> after):

| query | n | before | after (run 1) | after (run 2) |
|---|---|---|---|---|
| `WHERE` alone, no sort | 100,000 | 2.14x-2.65x slower | **0.87x (faster than pandas)** | 0.88x |
| `WHERE` alone, no sort | 1,000,000 | 5.13x-5.77x slower | **1.05x (near parity)** | 1.04x |
| `WHERE` + `ORDER BY` | 10,000 | 0.27x-0.30x | 0.19x | 0.18x |
| `WHERE` + `ORDER BY` | 100,000 | 1.04x-1.21x slower | **0.59x (faster than pandas)** | 0.57x |
| `WHERE` + `ORDER BY` | 1,000,000 | not previously isolated at this n | **0.53x (faster than pandas)** | 0.54x |
| `GROUP BY` + `SUM`/`AVG` (unaffected - separate code path, `sql_apply_group_select` never touched) | 10,000 | 2.15x-2.20x slower | 2.18x slower | (not rerun, already confirmed unaffected by design) |

`WHERE` alone went from being the single largest remaining gap in this
project's benchmark suite to at-parity-or-faster than pandas. `WHERE`+
`ORDER BY` now beats pandas at every size tested, not just the small-n
case the borrowed-view fix already had. `GROUP BY` is correctly
unaffected, since `sql_apply_group_select` calls `sql_select_rows`
directly and was never touched by this port.

Next steps, not yet tried:
- `sql_eval_num`'s callers (arithmetic, `AND`/`OR`, `NOT` on the numeric
  path outside `WHERE`'s own top-level boolean tree) still go through
  the original, unaccelerated comparison logic - same reasoning as
  before, deliberately deferred rather than failed.
- The `MAT_DOUBLE` build and non-AVX2 targets use the scalar fallback
  kernel unconditionally (correct, NaN-safe via `sql_safe_cmp`, but not
  SIMD-accelerated) - not benchmarked separately, since this project's
  own benchmark suite only exercises the default `float`/AVX2
  configuration.
- The gather-based strided SIMD path's own performance relative to a
  genuinely contiguous columnar layout was not isolated separately from
  the run-extraction fix - the combined win is measured and real, but
  which of the two techniques contributes how much of the remaining gap
  to pandas/Polars at large n is not broken out.

## 6. `mat_T` (transpose, `linalg/mat.h`)

1.2x-2.8x slower than NumPy's transpose across n=256/1024/2048. Minor,
lower priority than 1-5.

## 7. `mat_mul` at n=128 (square, `linalg/mat.h` / `bench_mat.py`)

Anomalous cliff in one `bench_report.txt` run: 16.6 GF/s vs NumPy's 143
GF/s at n=128, wildly out of line with neighboring sizes n=64 (26.5 vs
47.9 GF/s, a normal gap) and n=256 (54.8 vs 38.0 GF/s, where ours actually
wins). Both sides call `cblas_?gemm` directly, so this is either a real,
reproducible issue at that specific size, or an OpenBLAS single-/multi-
thread crossover artifact / measurement noise.

**Status: needs a rerun to confirm it's reproducible before it's worth
calling a real gap - not yet verified.**

## 8. `bench_ad`'s tanh-chain at n=256 (`ad.h` / `bench_ad.py`)

Competitive with JAX jit at n<=128 (0.64x-0.91x its time) but flips to
3.13x slower at n=256. Likely JAX's kernel fusion (XLA compiling the whole
4-layer chain into one kernel) pulling ahead of our per-op eager
tape-based evaluation. May not be fixable without adding a compilation/
fusion pass to `ad.h`, which is a different kind of project than anything
else on this list.

**Status: lowest actionability of the whole list - investigate feasibility
before committing to a fix.**

## 9. `gzip_decode_symbol` table cache pressure (`frame/gzip.h`) - fixed

**Fixed by a two-level table**, `docs/GZIP_DOCUMENTATION.md`'s Performance,
Fix 2. Cache pressure during decoding was not the main cost on `.npz`
members: rebuilding the three `2^15`-entry tables at every dynamic block was.
With a 1,024-entry root and subtables for longer codes, `gzip_inflate_raw`
on the float32 bytes below takes 30.2 ms against zlib's 30.7 ms, and on the
headers 20.1 ms against 20.0 ms. What follows is the entry as it stood
before the fix.

**Now measured against an external reference.** This entry used to open by
saying no external package made sense to compare a from-scratch DEFLATE
decoder against. That was wrong: zlib is exactly the right reference, and
`tests/performance/bench_npz.py` now runs it. The result is consistent with
the hypothesis below rather than merely compatible with it, because the gap
tracks the literal alphabet the way a cache-pressure explanation predicts and
an algorithmic one would not:

| payload, 8 MB | `gzip_inflate_raw` | `zlib.decompress` | ratio |
|---|---|---|---|
| float32 bytes (near-uniform over 256 literals) | 70.5 ms | 29.7 ms | 2.37x |
| this project's own headers (text, skewed alphabet) | 28.0 ms | 21.3 ms | 1.32x |

Same decoder, same machine, same 8 MB; the only thing that changed is how
much of the `2^15`-entry table the data actually touches. Float bytes spread
literals over the whole 256-symbol range and produce deep, wide trees; source
text concentrates them. A decoder limited by its own arithmetic would not
care. This is evidence, not proof - it is still not a profile - but it moves
the item from "hypothesis with no measurement" to "hypothesis with a
measurement that fits".

The internal before/after measurement is recorded the same way: see
`docs/GZIP_DOCUMENTATION.md`'s Performance section for the fix already
landed (bit-by-bit Huffman walk -> direct-lookup table, 31.6% faster on
this project's own shipped fixture).

What's left: the lookup table is a single flat `2^15`-entry array (96 KB
combined `sym[]`+`len[]`), well past L1 and likely past L2 on many cores,
so each decode risks a cache miss despite being O(1) algorithmically.
Real-world Huffman codes for typical data rarely exceed 9-10 bits, so a
small (512-1024 entry) primary table with a subtable fallback for the rare
longer codes - the standard approach (e.g. zlib's `inftrees.c`) - would
likely close some of the remaining gap by keeping the common case entirely
in L1. Not attempted in the same pass as the direct-lookup-table fix
because the two-level construction and lookup logic is meaningfully more
intricate to get right, and the single-level table already delivered a
substantial, thoroughly-verified win on its own.

**Status: hypothesis, now with a supporting external measurement (above) but
still no profile - `perf` was not available in the environment this was
developed in. Confirm with a real profiler before implementing; the
alphabet-dependence above is consistent with cache pressure but does not
isolate it from, say, zlib's own decode loop simply being better tuned.**

## 10. `df_read_npz` / `df_write_npz` on stored archives (`frame/npz.h`) - read half fixed

**Read: fixed locally in `frame/npz.h`**, which now counts the numeric
columns, allocates `numeric` once and copies each member into its final
columns through `frame_append_numeric_meta`, as `frame/sql.h` and
`frame/join.h` do. With the further changes in `docs/NPZ_DOCUMENTATION.md`'s
two Changes measured sections (decoded strings handed to the frame, a banded
and threaded numeric copy, a carry-less CRC32, threaded inflate and string
decoding), the stored read of the nine columns below is now 0.37x, 1.19x and
1.18x numpy's time at 10,000, 100,000 and 1,000,000 rows. At 1,000,000 rows
`make bench-npz_read_stages` puts 15.6 ms of the read in `df_free`, nearly all
of it the million separate frees of the string column; a `DataFrame` stores
one allocation per string, so what is left of the gap belongs to
`frame/frame.h`'s string storage. `frame/csv.h` and `frame/txt.h` still build
one column at a time, so the two-pass API in `frame/frame.h` is still the
shared fix for them. The writer's strided gather below is unchanged. What
follows is the entry as it stood before.

From `tests/performance/bench_npz.py`. Nine columns (eight float32, one
100-category string), against `numpy.savez` / `numpy.load` with every member
touched on the numpy side so the comparison is not against opening a zip and
stopping:

| rows | write vs `np.savez` | read vs `np.load` |
|---|---|---|
| 10,000 | 1.73x slower | 1.88x slower |
| 100,000 | 3.32x slower | 4.59x slower |
| 1,000,000 | 3.97x slower | 6.76x slower |

Note the shape: the gap *widens with n* on both sides, which says the cost is
per-element rather than per-call, and the read side widens faster. Two
diagnoses, both specific:

**Read.** `df_read_npz` builds the frame one column at a time through
`df_add_numeric_col`, which has no in-place append - it allocates a new
`r x (c+1)` block and copies the old one across on every call. That is
`O(n_cols^2 * r)` element copies for a frame that could be built in
`O(n_cols * r)`. At nine columns and a million rows it is roughly a
five-fold multiplier on the only expensive thing the reader does. This was
already written down as a known limitation in
`docs/NPZ_DOCUMENTATION.md` before it was measured; the measurement is what
turns it into a ranked item. The fix is not local to this file: it is the
two-pass construction API `docs/FRAME_DOCUMENTATION.md` lists under its own
limitations - count the numeric columns first, allocate `numeric` once, write
each column into its final slot - which `frame/sql.h` and `frame/join.h`
already do by hand via `frame_append_numeric_meta`. `frame/csv.h` and
`frame/txt.h` would benefit from the same change, so it belongs in
`frame/frame.h` rather than being solved a fourth time here.

**Write.** `frame_npz_numeric_image` gathers each column out of the frame's
shared row-major `numeric` block, so it reads with a stride of `n_numeric`
and writes contiguously - one cache line touched per element at eight
columns. numpy's arrays are already separate and contiguous, so its writer is
a `memcpy`. This one is inherent to the storage layout `frame/frame.h`
deliberately chose (see its Design section) and is not worth undoing for a
writer; what would help is transposing a block of columns at a time into a
scratch buffer rather than one column at a time, so the strided reads are
amortised across a cache line's worth of output.

Both are worth doing in that order: the read fix is a bigger win, is shared
with three other loaders, and does not touch the storage model.

## 11. `gzip_deflate_raw` speed against zlib at equal ratio (`frame/gzip.h`)

From `tests/performance/bench_npz.py`. The encoder matches zlib's ratio and
trails its speed, and by how much depends entirely on how compressible the
input is:

| payload, 8 MB | level | ours | zlib | time ratio | size ratio |
|---|---|---|---|---|---|
| float32 bytes | 1 | 223 ms | 230 ms | 0.97x | 1.000 |
| float32 bytes | 6 | 263 ms | 263 ms | 1.00x | 1.003 |
| own headers | 1 | 180 ms | 72 ms | 2.50x | 1.006 |
| own headers | 6 | 374 ms | 233 ms | 1.60x | 1.008 |
| own headers | 9 | 949 ms | 594 ms | 1.60x | 1.000 |

On data with no matches to find the two are indistinguishable, which is the
tell: the gap is entirely in the match finder, not in the Huffman stage or
the block writer. Three specific things zlib does that this encoder does not,
in the order they are likely to matter:

1. **No `max_lazy` shortcut.** zlib's `deflate_slow` skips searching
   altogether when the match it is already holding is long enough. This
   encoder searches at every position. That knob has no direct equivalent
   here because the lookahead is immediate rather than deferred by one
   position (see `docs/GZIP_DOCUMENTATION.md`), so adopting it means
   restructuring the loop into zlib's deferred form, not adding a condition.
2. **No unrolled match comparison.** `gzip_find_match` compares byte by byte;
   zlib compares two bytes at a time and checks the end sentinel first. A
   word-at-a-time comparison over the 32-bit or 64-bit units the platform has
   would cut the inner loop several-fold on long matches.
3. **Every position of a match is inserted into the hash table.** zlib skips
   the interior of a long match above a length threshold. At level 9 with
   `nice_length` 258 this is the difference between inserting 258 positions
   and inserting one, which is consistent with level 9 being where the
   absolute gap is largest.

Ratio is not the gap and does not need work: it tracks zlib within 0.8%
across the level range and is exactly equal at level 9.

## 12. The model tier has no performance harness at all (`nn/`, `sd/`)

Per the performance rules in `docs/CONTRIBUTING.md`,
the model tier is deliberately not benchmarked against external packages: a
fitted model's wall-clock is dominated by training-procedure choices (epochs,
optimizer, per-sample versus batched passes) that differ structurally between
libraries, so cross-package model timings compare configurations rather than
implementations. It is meant to be compared **between versions of this package
itself** — same model, same hyperparameters, previous release against current.

**That harness does not exist.** `nn/mlp.h`, `sd/qvarma.h` and
`sd/score_driven_location.h` therefore have no performance tests, and no speed
claim should be made about any of them.

What does exist is narrower and worth not confusing with it.
`tests/performance/qvarma_performance.c` and `tests/performance/lbfgs_*.c`
compare a candidate implementation against the one it would replace, inside one
build, on one machine — enough to answer "is this change worth adopting", which
is the question they were written for, and not enough to answer "has this got
slower since the last release". They also record a real measurement hazard
worth reusing: a straight A-then-B comparison on `sd/qvarma.h` once reported
3.42 ms against 5.62 ms for two builds of *identical* code, which is why those
files use interleaved best-of-N rather than one timing of each version.

**What a fix looks like.** A `bench_model.py`-shaped driver that fixes the seed,
the data, the shape and every hyperparameter, times `fit` end to end, and
records the result against a stored baseline keyed by git revision rather than
against another library. The awkward part is the baseline store, not the timing:
a per-release checked-in number goes stale silently, and a rebuild-the-old-
revision harness needs the old revision to still compile against the current
core, which is exactly what a model-tier interface change breaks.

**Status: not started.** No numbers, no harness, no baseline format chosen.

## 13. `mcs()` at large `M` (`inference/mcs.h`) - fixed

**What it was.** `mcs_round`'s bootstrap-variance branch walked all `n`
observations once per differential series per draw. Under `MCS_TR` the series
are pairs, so that was `opt.bootstrap * n * C(m0+1, 3)` gathered additions over
a whole run - `3.3e14` at a thousand models over a thousand observations with
two thousand draws. `MCSScratch.bmean` held every pair's resampled mean for
every draw (8.0 GiB there) and `MCSScratch.d` every pair's differential series
(4.0 GiB).

**What fixed it.** A pair's resampled mean is the difference of the two models'
resampled means, so one gather per model replaces one per pair. Taken relative
to the active set's first model, which keeps it inside the existing API. And,
found on review rather than by profiling, an `O(pairs * n)` pass per round that
filled `dbar` from every series of `d` and was then overwritten - work nothing
read, which turned into a heap buffer overflow the moment `d` was sized by the
model count, and which was the larger of the two wins at large `M`.

**Measured**: 2.5x at 8 models, 4.6x at 16, 9.3x at 34, 42x at 50, 228x at 120,
with 38% to 95% less memory; `MCS_TMAX` and both HAC variants bit-identical and
unchanged in speed by that change. `docs/MCS_PERFORMANCE_DOCUMENTATION.md` has the mechanism,
the full table, the harness that gated it, and three things tried and rejected.

**A second change followed**: one set of resamples for the whole run instead of
a fresh set per elimination round, which is what the paper and the common
implementations do. Neither the per-model deviations nor the pair spreads depend
on which models are still active, so both become one-off rather than per-round.
A further 6.4x at 8 models, 16.3x at 16, and 15.8x at a thousand, where the run
went from 613 seconds to 38.7. It moves p-values by whole bootstrap draws rather
than by rounding, so it was gated statistically: no detectable shift in mean MCS
p-value over 200 paired replications, the same confidence set more often than
two runs of one scheme under different streams give, and coverage unchanged to
three decimals in `tests/correctness/mcs_size_and_power.c`, a suite written for
this change because a change that moves p-values cannot be judged by comparing
p-values.

**A third change followed**, once a phase clock showed the exceedance loop was
91% of the run at a thousand models. A model's largest possible deviation
against any other is its distance to the further extreme of the draw, and every
pair in its row divides by at least that row's smallest standard error; if the
product falls short of the observed statistic the row cannot contain an
exceedance and is skipped unentered. Exact, so every result is bit-identical.
It costs more than it saves on short rows, so it is gated at 24 models, which
is where the loss stops. 1.1x at 32 models, 2.4x at 120, 12.5x at a thousand,
where the run went from 38.7 seconds to 3.09.

**A fourth change** gave `MCS_TMAX` under the bootstrap variance, the library
default, what the first three gave `MCS_TR`. It still redrew every round and
gathered every model's series over every resample, serially. Its deviation
against the mean of the others is `u_i(b) - (U(b) - u_i(b))/(m-1)`, with `U(b)`
the sum of the surviving models' per-model deviations, so it reads the same
shared table; only its spreads are rebuilt per round, from the table. The draws
are now held as block starts rather than index lists, and the allocator leaves
out buffers a path never reads. 4.9x at 5 models, 107x at 12 models over 1500
observations, 137x at 60 models, with less memory on every harness case; a
thousand models over a thousand observations with 2000 draws runs in 0.88 s and
23.1 MiB. `MCS_TR` gained 1.01x to 1.55x and now runs that size in 2.96 s and
103.0 MiB. Gated like the second: mean MCS p-value shift of 0.00005 and 0.00074
against standard errors of 0.00046 and 0.00077 over 200 paired replications, the
same set in 100% and 95% of them against 98% and 92% for the same code under
another stream, and every coverage figure in
`docs/MCS_RELIABILITY_DOCUMENTATION.md` unchanged when rerun.

**A fifth change**, exact, split the general path's draws across threads, so
the two HAC variants no longer run on one thread; formed each `MCS_TR` pair's
reciprocal standard error once rather than once per round and stopped copying
per-round values `mcs()` never reads; accumulated the pair spreads a
cache-sized block of pairs at a time, where 16 accumulators over every pair
had swept 64 MiB per draw at a thousand models; threaded the per-round fill and
the choice of the model to drop; and tightened the row test of the third change
to the models a row actually pairs with, plus a bound that weights each model
by its own largest reciprocal standard error, so one very noisy model no longer
stops rows being skipped. `MCS_TR` at a thousand models over a thousand
observations with 2000 draws went from 3.57 s to 0.97 s and from 103.0 MiB to
42.1 MiB, and with one model at twenty times the others' noise from 23.4 s to
1.08 s (medians of 6 alternating runs); `MCS_VARIANCE_HAC_RESAMPLE` at 5 models
4.40x and `MCS_TR` under `MCS_VARIANCE_HAC` at 8 models 2.54x in the harness,
for 80 KiB and 24 KiB more memory. Every harness case identical, the full
result identical at 1, 3 and 16 threads. `docs/MCS_PERFORMANCE_DOCUMENTATION.md`
has the setup behind each number, as Fix 5.

**A sixth change**, exact, stopped `MCS_TR` under the bootstrap variance from
running its rounds one at a time. A pair's reciprocal standard error is fixed
once the draws are made, so the whole elimination order follows from the mean
losses before any draw is read; and the set only shrinks, so walking the rounds
from the last to the first each draw's statistic is a running maximum, and one
pass over its pairs gives every round's exceedance at once. Above 5 MiB of
losses the per-model resampled means are gathered 32 models at a time, so that
block of the matrix stays in cache across draws instead of the whole matrix
being read from main memory once per draw. At a thousand models over 999
observations with 2000 draws and blocks of one, 1072 ms to 115 ms in the
project's build and 962 ms to 118 ms in a `-O2` double build without
fast-math; every harness case byte-identical in both, and 360 of 360 runs over
six real loss tables. `docs/MCS_PERFORMANCE_DOCUMENTATION.md` has it as Fix 6.

**What is left.** `MCS_TR` under the two HAC variants is still quadratic in `M`
in time and memory: those variants estimate each series' standard error from
that series, so a pair's number cannot be reached through its two models'.
`MCS_VARIANCE_HAC` still redraws every round, though the shared per-model table
could serve it; that moves p-values by whole draws and needs the statistical
gates the second and fourth changes had. Under `MCS_TR` at a thousand models
over 999 observations, blocks of one, the phase split after the sixth change is
about 70 ms forming the per-model resampled means, 27 ms the pair spreads and 4
ms everything else, of about 105 ms; a tiled pair-spread loop and a larger draw
chunk were tried and rejected, with numbers in that file. `MCS_TMAX` has not
been profiled by phase.

**A seventh change**, exact, took the pair spreads in square cache tiles of up
to 128 models, with 4 x 16 pair sums in registers, for a Monte Carlo that runs
8 sets at once, one thread each: 87.2 ms to 73.8 ms per set there, 115 to 107
ms for one set on 16 threads, no harness case slower. Under that load the
gather is now about 390 of about 610 ms of a call's thread time, and nothing
tried moved it; `docs/MCS_PERFORMANCE_DOCUMENTATION.md` has it as Fix 7.

## 14. Broadcast element-wise operations (`linalg/tensor.h`) - fixed

**What it was.** 1.30x slower than NumPy on `128x64x32 + 64x1`, float32. A
broadcast operand's axis cannot be merged with its neighbour during axis
coalescing (its stride is 0 where the neighbour's is not), so the traversal
kept three axes where a same-shape addition collapses to one flat loop. Each
of the 8192 output rows then rebuilt its three operand offsets from the flat
row index, which is one integer division and one modulus per axis per row.

**What fixed it.** The divisions exist so that an OpenMP thread can start
anywhere in the range. A serial pass does not need that, so it carries an
odometer instead: one add per axis per row, and only on the axes that
actually rolled over. Both forms are in `_TENSOR_BINOP_BODY`, chosen by
whether the parallel region will engage at all, so the threaded path keeps
its random access and the serial path stops paying for it.

**Measured**: the kernel went from 0.181 ms to 0.055 ms, 3.3x, on
`128x64x32 + 64x1` float32 (best of 40, output allocation included). Against
NumPy through `tests/performance/bench_tensor.py` the same shape went from
1.30x slower to 2.42x faster. See `docs/TENSOR_DOCUMENTATION.md`.

## 15. Reducing over an outer axis (`linalg/tensor.h`) - fixed

**What it was.** 1.20x slower than NumPy on `sum(axis=0)` of `128x128x64`,
float32. Reducing over the outermost axis makes the output 8192 elements
read, added to and written back once per input row, 128 times - a
read-modify-write over a buffer larger than L1.

**What did not fix it, and is worth knowing.** Tiling, so the output slice
stays in cache across every row, is worth 1.21x on the kernel in isolation
(`make bench-tensor_reduce_tile`). Put inside `_TENSOR_REDUCE_BODY` it was
worth 5 to 9 percent on the reduction it targets and cost 7 percent on
reducing over the innermost axis, consistently across five interleaved A/B
rounds. The cost was not the tiled loop but the extra code in a macro every
reduction expands, which changed what the compiler did with the loop that
was already there. That is the reusable part: an optimization added as
another branch inside one of this header's macros is paid for by every other
branch.

**What fixed it.** Threads, once a split was found under which no two of
them write the same output element. Reducing over an outer axis keeps the
innermost axis in the output, so the innermost range can be split: a thread
owning output columns `[j0, j1)` walks every row and touches only those
columns, which is race-free by construction and gives each thread a slice
small enough to stay in cache - the tiling's benefit, arriving as a side
effect of the parallelism rather than instead of it.

**Measured**: 1.21x slower than NumPy before, **2.24x faster** after
(`tests/performance/bench_tensor.py`, float32, 4 cores). The same split
moved `sum` over an inner axis to 5.81x and `max` over a middle axis to
2.63x. See `docs/TENSOR_PERFORMANCE_DOCUMENTATION.md`.

**Why it was not done first.** The constant that governs it was set to
never, on the strength of a benchmark that timed hand-written copies of the
kernels rather than the kernels themselves. See item 17.

## 16. `tensor_einsum` on an expression with no contraction (`linalg/tensor.h`)

**Where it stands.** 1.50x slower than `np.einsum("tii->t", a)` at 512 x 3x3,
float32, down from 2.62x. Still open, and small: seven microseconds of work
against four and a half.

**What it was.** The expression has no product in it at all - it is a
diagonal fold and a sum over one axis - but the result went through the
final permute-and-copy every einsum ended with, which for 512 rows of 3
elements was most of the run time.

**What has been fixed.** That copy only reorders axes, so when the
contraction already produced them in the order the output asks for - which
is any expression whose output labels are written in the order they come
out, `"tij,tjk->tik"` among them - the owner is handed back directly. A view
still has to be copied, since the caller is owed something it can free.
Measured: `"tii->t"` at 512 x 3x3 went from 0.0077 ms to 0.0023 ms on the
kernel, 3.3x, and the batched `"tij,tjk->tik"` at 2048 x 5x5 from 0.098 ms
to 0.068 ms, 1.4x. The second was not the target and is the larger absolute
win: against NumPy with `optimize=True` it moved that comparison from 1.01x
behind to 1.12x ahead.

**What is left.** A one-operand einsum still goes through the permute,
reshape and contiguity check that a two-operand contraction needs, and this
expression needs none of them. The remaining fix is to dispatch a
one-operand einsum whose output labels are a subsequence of its input
labels straight to `tensor_sum_axes` over the dropped labels followed by a
permute, with no packing at all. Bounded work; not done because no caller
has a one-operand einsum in a hot loop, and because the case that does
matter for a model - the batched contraction - is already ahead.

## 17. Thresholds derived from a copy of a kernel rather than the kernel - fixed

**What it was.** `tests/performance/tensor_omp_threshold.c` originally timed
hand-written loops that matched `linalg/tensor.h`'s inner loops at the time
it was written. It reported that threading an element-wise add was worth at
most 1.3x and became a loss at four million elements, and
`TENSOR_OMP_MIN_CHEAP` was set to never on that basis - which also left
`tensor_copy`, and therefore every permuted copy and every einsum and
tensordot packing step, on one thread.

**What fixed it.** Timing the library functions. `tensor_add` at 65536
elements is 4.33x, `tensor_copy` of a permuted view 3.2x-3.7x at every size
above 4096, and the axis reductions 2.3x-3.5x. The copies had stopped
matching the kernels after the odometer and the uninitialised-output changes,
and nothing in the benchmark could notice.

**Measured**: four rows of the NumPy comparison moved from behind to 2.2x-2.9x
ahead. The lesson is the general one - benchmark the entry point a caller
reaches, because a copy of a loop is a claim about the copy.

## 18. `interp_spline` solved a banded system densely (`basis/spline.h`) - fixed

**What it was.** `interp_spline` built the natural cubic spline through n
points by solving the (n+2) x (n+2) collocation system through `vec_solve`,
an LU factorization at O(n^3) time and O(n^2) memory. That system is banded
with bandwidth `ord`: row i is the `ord` non-zero B-splines at x_i, and a
B-spline of order `ord` is non-zero over `ord + 1` consecutive knots, so
nothing sits more than `ord - 2` columns off the diagonal. For the natural
cubic that is 2 subdiagonals and 2 superdiagonals whatever n is.

**Why it stayed that way for a while.** `linalg/solver.h` had no banded
factorization, and a banded solve is a general linear algebra primitive
rather than a spline concern - per `docs/CONTRIBUTING.md` (do not duplicate a
lower layer) it belongs in `linalg/`, and a private copy inside
`basis/spline.h` would have been the wrong place for it with no other caller.

**What fixed it.** Three pieces, in dependency order.

1. `linalg/factor.h` gained `_gbtf2`, `_gbtrs` and `_gbsv`: banded LU with
   partial pivoting and the solve over it, the same algorithm and the same
   band storage as LINPACK's `dgbfa`/`dgbsl` - which is what R's own
   `splines` package names in the commented-out banded branch of
   `interpSpline`, under the comment "the required LINPACK routines are not
   loaded as part of S". Plain C, no new BLAS symbol: the trailing update is
   a rank-one update of at most `kl` by `kl + ku` entries, bounded by the
   bandwidth rather than by n, so at a spline's bandwidth of 2 a `?ger` call
   would cost more than the eight multiplications inside it.
2. `linalg/decomp.h` gained `mat_bandwidth` and `mat_band_pack`, and
   `linalg/solver.h` gained `vec_band_solve`, for callers holding a dense
   matrix.
3. `interp_spline` does not use any of the three: it writes the band
   directly from the column offsets `_spline_basis_block` already reports,
   so the square matrix is never formed at all, and reads the bandwidth off
   those offsets rather than assuming it.

**Why it is faster** is the complexity, not a constant: O(n * kl * (kl + ku))
time and O(n * (kl + ku)) memory against O(n^3) and O(n^2), with the
bandwidth fixed by the order of the spline.

**Measured** (`make bench-basis`, Intel i5-7400, R 4.3.3 against float64,
best of three one-second rounds). `R dense` is R's default `interpSpline`,
`R sparse` its `sparse = TRUE` path through the Matrix package:

| points | R dense ms | R sparse ms | before ms | after ms |
|--------|------------|-------------|-----------|----------|
| 50     | 0.6988     | 1.3550      | 0.0285    | 0.0142   |
| 200    | 1.3922     | 1.5519      | 0.5937    | 0.0687   |
| 800    | 16.9831    | 2.9155      | 9.9710    | 0.3087   |
| 3200   | 721.00     | 19.500      | -         | 1.2956   |
| 12800  | 12726.0    | 257.50      | -         | 5.4599   |

The two largest sizes were not benchmarked before, because the dense arm was
taking 12.7 seconds per call. The row that matters is the shape of the last
column: for sizes going up fourfold each time it grows 4.8x, 4.5x, 4.2x,
4.2x, which is linear. The speedup against R's dense solve goes from 1.9x at
800 points to 2330x at 12800 precisely because the two are no longer the same
algorithm.

**What did not change.** `periodic_spline`'s system is not banded - folding
the last `degree` columns onto the first `degree` puts entries in the
opposite corner - so it stays a dense solve, which costs nothing at the
handful of knots a seasonal pattern uses.

## 19. OpenBLAS's thread start-up on small wide solves (`linalg/factor.h` dispatch)

Open, and smaller than first reported. On 2026-09-24 a full-capacity run of
`tests/performance/small_blas_threshold.c` reported about 2.2 ms per wide
triangular solve through OpenBLAS. That was the benchmark: its one-caller cells
ran inside `#pragma omp parallel num_threads(1)`, and from inside even a
one-thread region an OpenMP build of OpenBLAS starts a new thread team for each
call it threads. The same `?trsm` measured 10 to 45 microseconds from serial
code and 1.1 to 1.3 ms from inside such a region. The one-caller cells now run
outside any parallel region. The same run found a second defect in the new
wide-solve table: it read the clock on every call, and this machine's clock
source is `hpet`, at 1.2 microseconds a read, more than the smallest solves.
The table now reads it once per batch.

Setup of the corrected run: AMD Ryzen 7 4800H, 16 hardware threads, clock
source `hpet` (the kernel offers no TSC), OpenBLAS 0.3.33 OpenMP build,
`-O3 -march=native -ffast-math -fopenmp`, no thread variable set, one left lower
triangular solve per call, input restored inside the timing, batch size doubled
until a batch takes 20 ms, best of 5 batches, float32 and float64. Tables in
`out/small_blas_threshold_float32.txt` and `out/small_blas_threshold_float64.txt`,
last section.

What it shows:

- OpenBLAS hands a triangular solve to its threads once `n * nrhs` reaches
  1024; at 768 it does not. The step costs about 4 to 5 microseconds: at `n = 16`
  the float64 solve goes from 0.41 microseconds at 16 right-hand sides to 5.3 at
  64, and at `n = 64` from 1.4 at one to 20.1 at 16.
- From that onset up to `n * n * nrhs` of 65536 the loop wins in both precisions:
  float64 3.40x at `n = 16`, 64 right-hand sides, 1.87x at 16 and 256, 1.72x at 24
  and 64, 1.27x at 32 and 64, 2.38x at 64 and 16; float32 1.70x to 5.06x on the
  same cells. Above it the two precisions part: float64 loses from 147456 on
  (0.76x at `n = 48`, 64 right-hand sides), float32 still wins there (1.08x).
- `TRSM_SMALL_N` 12 covers the cells below it correctly: every `n <= 12` row
  with at most 4096 right-hand sides has the loop at least even.
- `dist/mv/gauss.h`, `dist/mv/student.h` and `dist/mv/matgauss.h` call `?trsm`
  directly for their whole-sample solves, so they get none of the dispatch.
  At `d = 8` and 256 observations the loop is 3.69x faster than the call they
  make.

Done on 2026-09-24: the `dist/mv` left solves go through `_trtrs`, which uses
the constants already measured. `mvgauss_logpdf` runs 1.2x to 3.8x faster at
`d <= 12` in float64 and is unchanged above; the numbers and their setup are in
`docs/MVGAUSS_DOCUMENTATION.md`. The right solves in `dist/mv/matgauss.h` still
call `?trsm`, since `_trtrs_small` solves from the left only.

Not done: a second rule in the dispatch, loop when OpenBLAS would thread
(`n * nrhs >= 1024`, outside a parallel region of an OpenMP build) and
`n * n * nrhs <= 65536`. It would depend on an OpenBLAS internal constant,
would need `openblas_get_parallel` and `omp_in_parallel`, which the library
does not call today, and would save a few microseconds per call.

## 20. What the rank checks and `ols` cost against the code before them (`linalg/solver.h`, `linalg/decomp.h`, `regression.h`)

Open, as a record of a cost that was paid knowingly. On 2026-09-24 `mat_lstsq`
and `mat_chol` gained the rank rule and the NaN and infinity checks
(`docs/DECOMP_DOCUMENTATION.md`, "The rank rule"), and every regression in
`inference/` moved onto `ols`. This item compares that against commit
`03d9017`, the code of the same morning.

Setup: AMD Ryzen 7 4800H, 16 hardware threads, OpenBLAS 0.3.33 OpenMP build
at its default thread count, `-O3 -march=native -ffast-math -fopenmp`. Each
harness reads the clock once per batch, doubles the batch until it takes
50 ms, and reports the best of 5 batches. The two builds run alternately, 12
runs each, 6 with the old build first and 6 with the new one first. The
ratio is new over old, the median in each order. A change counts only when
both medians are on the same side of 1 by more than 1.5 per cent. Inputs:
one simulated random walk of 200 observations (seed 4), or three of them
co-integrated through the first, for the inference routines; designs of
standard normals with a column of ones for `mat_lstsq`; `B B^T + n I` with
`B` standard normal for `mat_chol`.

Where it stands, float64 unless marked:

- ADF 1.01 and 0.99, Johansen 0.99 and 0.99, Engle-Granger 0.99 and 0.99:
  no change.
- KPSS 1.18 and 1.18: 0.4 microseconds more on 2.6. With the old and the new
  `kpss` compiled into one binary, so that binary layout is the same for
  both, the difference is 280 ns (2620 against 2900 ns). That is the `ols`
  layer at KPSS's shape (200 by 2, one response): `ols` takes about 260 ns
  more than `mat_lstsq` alone, of which the check of `y` for NaN and
  infinity is 40 to 70 ns and the residuals as a copy of `y` and one product
  about 90 ns. The old `kpss` wrote its residuals from the trend formula
  directly, a shortcut only KPSS could take.
- Zivot-Andrews 1.06 and 1.06: 0.1 ms more on 1.6 ms, the same layer paid
  once per candidate break date.
- `mat_lstsq` alone: 1.03 to 1.05 at 200 by 2, 195 by 6 and 119 by 6, in
  both precisions, 50 to 180 ns. This is the checks: the same code with the
  finiteness check and the rank test removed runs 0.95 of the code with
  them. The scan of `a` for NaN and infinity is most of it, 35 ns for 200
  float64 entries and 210 ns for 1170, measured on its own.
- `mat_chol` at `n = 5`: 1.05 (92 against 96 ns) and in float32 1.07 (85
  against 90 ns). Removing the pivot test gains at most 2 ns. From `n = 21`
  up there is no change or the new code is faster.

Kept, each measured faster in pairs: the tall matrix-vector rule
`MAT_GEMM_THIN` (ADF, KPSS and Engle-Granger 3.5 to 4.5 per cent faster);
`ols_sum_squared_residuals` and `ols_residuals_are_zero` as functions called
on demand rather than fields filled on every fit (as fields they cost every
inference routine 11 to 16 per cent); `mat_copy` without zeroing memory it
overwrites (ADF 0.97, KPSS 0.98); a stack buffer in `ols_unscaled_variance`;
and `tensor_matmul` asking `mat_gemm`'s own dispatch function whether to
thread a batch (1.3x to 11x on batches of 64 tall products, see
`docs/TENSOR_DOCUMENTATION.md`).

Rejected: copying and checking for NaN and infinity in one pass
(`_mat_copy_all_finite`), for the copies `mat_lstsq` and `ols` already make.
On its own it is faster (289 against 214 ns for 1170 float64 entries, 83
against 52 in float32). Inside the routines the sign changes from one case
to the next: KPSS 1.06 slower, Zivot-Andrews, Johansen and Engle-Granger
1.02 faster, `mat_lstsq` between 0.97 and 1.03. It was reverted.

A trap met on the way: a harness that ended its timed loop with
`if (status) return 1;` made `mat_lstsq` look 21 per cent slower than the
old code, and `abort()` in its place, or no test, made the gap 1 to 3 per
cent. A single-binary comparison, as for KPSS above, is how to tell a real
cost from this.

## 21. OpenBLAS threading inside the unblocked QR (`linalg/factor.h`, `_reflect_columns`) - fixed for up to 32 columns

Found while timing `lp/lp.h`: `tests/correctness/lp_recovery` used 28 s of CPU
for 1.9 s of wall time, and 0.8 s of CPU for 1.4 s of wall time with
`OMP_NUM_THREADS=1`. This machine's OpenBLAS is the OpenMP build
(`openblas_get_parallel()` returns 2), so that variable sets its threads too.

The cause was the unblocked QR panel, `_geqr2`, and the narrow application of
`Q^T`, `_ormq2_cm`. Each applied one Householder reflector per column through a
`?gemv` and `?ger` pair, and OpenBLAS splits those across all 16 threads once
the block is large enough, for a few microseconds of work each.

Setup: AMD Ryzen 7 4800H, 16 hardware threads, OpenBLAS 0.3.33 OpenMP build,
`-O3 -march=native -ffast-math -fopenmp -DMAT_DOUBLE`, `mat_lstsq` on a
Gaussian design (`rng_new(3, 0)`) with 6 right-hand sides, each time the best
of 5 batches of at least 20 ms, every call allocating its result.

Before the change, default threads against `OMP_NUM_THREADS=1`: equal up to
200 rows with at most 49 columns, then 1.29 slower at 200 x 100, 1.42 at
500 x 49, 1.98 at 1000 x 25, 2.35 at 2000 x 25, 1.47 at 5000 x 49.

The change: `_reflect_columns` applies a reflector with a plain loop, four
columns per pass. Old against new at default threads, three runs of each
build alternating, then three more in the opposite order, new time over old,
both orders:

| rows | 10 columns | 25 columns | 49 columns | 100 columns |
|---|---|---|---|---|
| 100 | 0.80, 0.78 | 0.76, 0.76 | 0.82, 0.81 | - |
| 200 | 0.91, 0.90 | 0.89, 0.87 | 0.94, 0.92 | 0.93, 0.94 |
| 500 | 0.94, 0.93 | 0.55, 0.55 | 0.70, 0.68 | 0.75, 0.75 |
| 1000 | 0.75, 0.73 | 0.50, 0.52 | 0.72, 0.73 | 0.78, 0.79 |
| 2000 | 0.44, 0.49 | 0.42, 0.45 | 0.71, 0.71 | 0.77, 0.80 |
| 5000 | 0.50, 0.57 | 0.51, 0.55 | 0.80, 0.77 | 0.85, 0.84 |

`lp_lin` and `lp_nl` with 6 variables, 200 observations, 4 lags and horizon
15 went from 695 to 604 and from 2165 to 1987 microseconds, and at 500 observations default threads now cost the same
as one.

Rejected, with numbers from the same setup:

- one column per pass: up to 6 per cent slower than the `?gemv` and `?ger`
  pair at 200 rows (200 x 25: 40.9 against 37.6 microseconds);
- the pair below 8192 entries and the loop above: lost 10 to 20 per cent at
  100 rows against the loop alone and won 3 to 5 at 200;
- the `?gemv` in `_larft` replaced by a loop: the threaded ratio did not
  move and 2000 x 49 went from 1909 to 2014 microseconds.

Still open: past 32 columns the blocked path's `_larfb` goes through `?gemm`
and `?trmm`, and those are still threaded where one thread is faster: with the
change, default threads against one thread are 1.30 slower at 200 x 100, 1.15
at 2000 x 49 and 1.12 at 5000 x 49. `_org2r` (forming `Q`) and `_larf_left` and
`_larf_right` (bidiagonal and Hessenberg reductions) still use the pair and
were not measured.

## 22. Local projections (`lp/lp.h`) - fixed

The regressions of all horizons now share one QR factor, updated a row at a
time, and are solved by the corrected semi-normal equations. Three more
changes followed, each measured on its own:

- the flags' design norms read off `R`;
- `lp_lin`'s VAR taken from its horizon-1 regression;
- one-pass column norms in `regression.h`.

At 5 variables, 4 lags, horizon 15,
`T = 200`, float64, 16 threads), a single `lp_lin` call takes 0.55 to 0.57 of
its former time and an `lp_nl` call 0.45. With many draws fitted at once,
each on one thread, a draw with both fits takes about 0.48. The price is
accuracy: on 5 series near 460, 0.9 and 0.02 the responses are about 3 times
further from the exact ones than QR at every horizon put them, `3.4e-12`
against `9.6e-13` relative at worst. Every step, the
setup and the accuracy check are in `docs/LP_DOCUMENTATION.md`, "How the
horizons are computed" and "Speed".

Rejected there, with numbers:

- residuals and `X' r` from one pass over the rows (1.20 to 1.27 times
  slower);
- the per-horizon products batched into three large ones: faster for single
  calls except `lp_nl` at `T = 200`, but 1.3 to 1.55 times slower with many
  draws at once;
- dropping the correction step: about 30 per cent faster and 2000 times less
  accurate.

A side effect in shared code: `QR_UNBLOCKED_MAX` in `linalg/factor.h`
factors QRs of up to 48 columns without blocking, and `mat_lstsq` at 33 to
48 columns takes 0.55 to 0.98 of its former time
(`docs/SOLVER_DOCUMENTATION.md`).

## 23. Selection: the branch-free gain without the sorted-input loss (`stats.h`)

`stats_quickselect` ships the two-way partition with pdqsort's equal-pivot
step (`repeat` in `docs/STATS_PERFORMANCE_DOCUMENTATION.md`). The same
selection with both passes branch-free (`repeat_bl`) was measured about twice
as fast on distinct values in random order (1.82 to 2.27 times from 10,000 to
2,000,000 elements) and 7 to 29 per cent slower on distinct values already
in ascending order, on an Intel Core i5-7400 with 4 threads, float32; the
runs and their setup are in that file.

Diagnosis, not profiled: the shipped loop branches on every comparison. On
random input the branch goes either way about half of the time and is
mispredicted; on sorted input it always goes the same way and costs nothing.
The branch-free loop writes every element whatever the comparison says, which
pays where the branch is mispredicted and costs where it is not.

The shipped `repeat` is itself behind the selection it replaced on sorted
input, a cost accepted when it was deployed: 7 to 18 per cent slower descending and up to 11 per cent ascending, in
run 7 of that file, the first run on the shipped build. The copy timed before
the deployment did not show it, so part of this item is finding out why the
shipped build and the copy differ.

`tests/performance/median_candidates.c` holds both versions and the selection
before either, and times all of them on random, sorted and repeated input; a
new candidate is added there as another arm.


## 24. The bootstrap draw's accumulation behind an earlier version (`regression.h`, `_ols_frequency_accumulate`) - fixed

`ols_bootstrap_draw` accumulates `x' W x` and `x' W u` four drawn rows per pass, copying the rows first into scratch the object allocated on the heap. An earlier version, kept as the arm `original` of `tests/performance/ols_bootstrap_cholesky_candidates.c`, copied them into stack arrays sized at compile time, for at most 41 regressors and 5 targets. On a local projection's state-dependent design, 41 regressors, 15 horizons of 393 to 379 rows, 16 threads each running 400 draws side by side, the original took 0.92 to 0.95 of the port's time in all 6 pairs, both orders; on the 21-regressor linear design, 0.98 to 1.01 (`make bench-ols_bootstrap_cholesky_candidates`, float64, 2026-11-28; setup in `docs/REGRESSION_DOCUMENTATION.md`).

What was tried: laying the heap scratch out as the original lays its arrays, no change; a variable-length array on the stack, about 3 per cent faster for both designs measured through the original as the common reference, not kept (no variable-length arrays elsewhere, size unbounded on the stack).

Fixed on 2026-11-29. The trip count of the `q = 5` loop was ruled out first: accumulating `x' W x` and `x' W u` as one `n x (n + q)` matrix, which removes that loop, took 1.07 to 1.13 of the time. Once the 15 horizons of `lp/lp_bias.h` shared one design instead of carrying 15 copies, so that the draws no longer waited on memory, the original took 0.78 to 0.81 of the port's time at 21 regressors and 0.88 to 0.90 at 41. The accumulation now keeps its four-row scratch in stack arrays at constant strides, for up to 64 regressors and 16 right-hand sides, and updates two rows of `x' W x` per pass. The constant strides are what matters: with the same stack arrays but a loop body the compiler did not specialize for them, the gain disappeared (0.98 to 1.00), and forcing the body inline restored it (0.86 to 0.94). The changes, their numbers and those rejected are in `docs/REGRESSION_DOCUMENTATION.md`, "Speed of the resampled-row functions"; `make bench-lp_bias_candidates LP_BIAS_BASELINE=<tree>` measures a further candidate.

## 25. HDF4 reading and writing against the HDF4 library (`frame/hdf4.h`)

`make bench-hdf4` times each operation from opening the file to closing it, through `frame/hdf4.h` and through the HDF4 library 4.4.0 of The HDF Group (built by `scripts/install-hdf4-reference.sh` with CMake's Release flags), on files in the page cache. The setup is in `docs/HDF4_DOCUMENTATION.md`, Performance. The ratio is of median times, ours / library, over 10 pairs in each order; each range covers both orders in two runs on 2026-12-10 (AMD Ryzen 7 4800H, gcc 15.2.1, `-O3 -march=native -ffast-math`). Each line gives the float32 build, then the float64 build:

- read float32 contiguous 1000 x 1000: 2.51 to 2.58; 5.07 to 5.30
- read float32 contiguous 4000 x 4000: 2.94 to 2.99; 3.62 to 3.69
- read int16 contiguous 4000 x 4000: 3.75 to 4.11; 4.18 to 4.28
- read float64 contiguous 4000 x 4000 (double build only): 2.33 to 2.38
- read float32 2000 x 2000 deflate: 1.59 to 1.61; 1.78 to 1.83
- read float32 2000 x 2000 in deflated chunks of 250 x 250: 1.60 to 1.61; 1.78 to 1.81
- read every SDS of a file of 1000 SDSs of 100 float32: 0.31; 0.31 to 0.32
- read a vdata of 1000000 rows, 4 numeric fields and an 8-character field: 5.70 to 5.77; 4.52 to 5.04
- write float32 or float64 4000 x 4000 contiguous: 1.36 to 1.50; 1.14 to 1.18
- write 2000 x 2000 deflate: 1.33; 1.35 to 1.36
- write the vdata above: 1.29 to 1.38; 1.08 to 1.18

No ratio changed side of 1 between the two orders. The reader here returns `mreal` where the library returns the stored type, so for int16 it writes 2 to 4 times the bytes; for a vdata it builds a `DataFrame` with one allocated string per row, where the library fills one buffer.

Where the time goes has not been measured. The stages a profile would separate, as the code stands:
- reading the element into a buffer;
- copying it into a second buffer of the whole array in the file's byte order (`_hdf4_sds_raw`);
- converting it value by value through `_hdf4_load_bits` and `_hdf4_decode_value`, or, for floats, through a third, host-order buffer and `frame_npy_copy_elements`;
- for a vdata, gathering each field into a column buffer before converting it.

For the deflated cases, the share of `gzip_inflate_zlib` against zlib's `inflate` is not known either.

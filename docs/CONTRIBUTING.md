# Contributing to et_al.

The rules for changing this library: where code goes, what it may depend on, how it is tested, measured and documented. Rules that apply only when adding a model are in `docs/IMPLEMENTING_A_MODEL.md`. Each header's own behaviour is in its `docs/<NAME>_DOCUMENTATION.md`.

## Where code goes

The library is header-only C11, every function `static inline`. The dense linear algebra chain is `linalg/mat.h <- linalg/decomp.h <- linalg/solver.h`, with `linalg/factor.h` holding the factorization kernels and `linalg/tensor.h` the n-dimensional arrays. Every other layer sits above it:

- root: standalone core layers, one concept each: `ad.h` (reverse-mode autodiff), `json.h`, `special.h` (scalar special functions), `stats.h` (sample statistics), `regression.h` (least squares);
- `random/`: the bit generator and sampling schemes over indices (`random.h`, `lhs.h`, `block_bootstrap.h`);
- `dist/`: probability distributions, one per file; `dist/mv/` for multivariate ones, which need `linalg/decomp.h`, with matrix-variate ones prefixed `mat` (`mv/matgauss.h`);
- `basis/`: basis expansions, the design matrices a flexible regression is fitted through;
- `inference/`: hypothesis tests on data somebody already has, returning a statistic and a verdict, never a fitted model;
- `filter/`: trend-cycle and state space filters (`hp.h`, `kalman.h`);
- `solver/`: optimizers, one per file, behind `solver/optimizer.h`'s interface;
- `frame/`: loading, wrangling and querying data (`DataFrame`, CSV, npy/npz, SQL, joins, RData, gzip);
- `cluster/`: running one map across machines on a local network;
- `nn/`, `sd/`, `varima/`, `lp/`, `ss/`: models, one per file: neural networks, score-driven models, Box-Jenkins models, local projections, state space models.

A new header is warranted only when the include direction says so: the new functions call existing ones and no existing one needs to call them back. Otherwise the functions go into the existing header of that role; a second header at the same level with the same role is merged into the first (eigendecomposition and SVD live in `linalg/decomp.h` beside Cholesky, LU and QR). A private helper stays `static inline` in the one header that uses it; when a second header needs it, it moves to the lower of the two, as `dist/broadcast.h` was extracted when `dist/student.h` became the second user of `dist/gauss.h`'s broadcasting. A new top-level directory is for a wholly new concern only, one that fits none of the above (GPU kernels, sparse storage). A fundamentally different strategy for an existing concern, such as sparse storage for matrices or a second SQL dialect, is a new file, not a mode of the existing one.

Naming follows the directory: `linalg/<noun>.h`, `<noun>.h` at the root, `<dir>/<noun>.h` elsewhere. The base file of a group repeats the directory's name (`random/random.h`, `frame/frame.h`, `cluster/cluster.h`). Internal functions start with an underscore. An example is `examples/<noun>_example.c`.

Do not reimplement what a lower layer provides; call it, or move the new code into that layer. A general math or statistics primitive a model needs belongs in the core, not in the model's file.

## Installation tiers

Every file belongs to one tier, and its doc's Overview says which.

- **core**: linear algebra, autodiff, distributions, optimizers, data handling, sample statistics, tests on data. No models. Depends only on other core files.
- **model**: files that return a fitted model through `fit` (`nn/`, `sd/`, `varima/`, `lp/`, `ss/`). Depends only on core.
- **development**: `tests/`, `examples/`, `scripts/`. Never installed, never included by core or model.

The tier follows what a file returns, not its directory. A unit root test runs a regression internally and is core, because it returns a statistic and a verdict. `basis/spline.h` solves a linear system and is core, because it returns a design matrix. `make install-core` and `make install-model` install the two tiers with their pkg-config files.

## Dependencies

The only allowed dependencies are OpenBLAS and what ships with GCC: libc, libm, and libgomp when built with `-fopenmp`. `cluster/cluster.h` alone also uses POSIX sockets and processes. No LAPACK, no LAPACKE, no zlib, nothing else, whatever happens to be installed on the machine at hand. LAPACKE got in once that way; `docs/FACTOR_DOCUMENTATION.md` records how and its replacement.

Check by asking the linker, not by reading the source: compile a translation unit that references every public entry point and list what it still needs with `nm --undefined-only`. Before adding an `#include` or a link flag, run `nm -D` on the library you believe provides the symbol and ask the package manager which package owns the header. A genuinely optional dependency goes behind a feature macro with every entry point it uses stubbed, as `frame/sql.h` does for OpenMP; an unstubbed call fails to link rather than falling back.

OpenBLAS gets the operations it has kernels for, and nothing here competes with them. The one exception is measured: below a size where the call costs more than the arithmetic, `mat_gemm` and `linalg/factor.h`'s small solves dispatch to a plain loop (`MAT_GEMM_SMALL`, `MAT_GEMM_THIN`, `TRSM_SMALL_N`, from `make bench-small_blas_threshold`). Everything OpenBLAS does not cover (element-wise operations, reductions, orchestration) is written here in portable C.

Python and R appear only in development-tier comparison suites, which are outside `make test`.

## Memory and numerical conventions

- **A `Mat` is a view.** It is `r`, `c`, `stride` and a pointer into a 32-byte-aligned flat buffer; row `i`, column `j` is at `i * stride + j` (`AT(m, i, j)`). Storage is row-major everywhere. Every loop walks by `stride`; every new element-wise function keeps the `stride == c` flat fast path and the strided fallback; every CBLAS call passes `CblasRowMajor` and `stride` as the leading dimension. `linalg/factor.h`'s column-oriented kernels transpose into scratch and back, and say so where they do. See `docs/MATRIX_DOCUMENTATION.md`.
- **View or copy follows the family.** `mat_slice` and `mat_reshape` return views, `mat_T` copies. A new function does what the existing functions of its family do, and its doc says which.
- **Each allocation has one owner, which frees it.**
- **Precision is one switch.** `-DMAT_DOUBLE` sets `mreal`, the BLAS prefix and the libm family together. Statistical suites build at float64 through the Makefile's `STAT_CFLAGS` whatever `MAT_DOUBLE` says; the reason is the comment above that variable.
- **`-ffast-math` removes NaN checks.** `isnan`, `isinf` and their builtins compile to false; use `MISNAN`/`MISINF`, which inspect the bits. Look for non-finite values in data read from memory before computing from it (`mat_all_finite`), because a NaN produced inside a computation can be folded into a finite value. A test builds and reads back a deliberate NaN through `volatile` (`check_non_finite`, `check_stored_non_finite` in `tests/check.h`, whose comment gives the measured cases).
- **NaN in data.** Accumulating statistics let it reach the result; anything that sorts or returns a verdict asserts. The table is in `docs/FRAME_DOCUMENTATION.md`.
- **Fail loudly.** A contract violation (wrong shape, index out of range, unreadable file, malformed query) asserts, not an error code. Three exceptions: `df_sql_try`, for user-typed SQL; a matrix singular because of the data, which `mat_chol`, `mat_lstsq` and `mat_eig_sym_status` report through an `int *status` (passing `NULL` keeps the assert; see `docs/DECOMP_DOCUMENTATION.md`); and a parameter value an optimizer probes that the model cannot evaluate, which returns a sentinel. A cache file that is incomplete is a refusal to load, not an assert.
- **Solve, do not invert.** A system is solved through a factorization (`vec_solve`, `mat_lstsq`, a Cholesky solve), never by forming the inverse, and a factorization already in hand is reused rather than recomputed.
- **Metadata is derived on every path.** A length, shape or flag returned beside a result is computed from what was actually computed, not set once at the top.

## API and implementation rules

What a caller sees:

- A public function is one a caller needs to call. One the library already calls on the caller's behalf is internal.
- A public function can be called with public types only.
- A public function takes what it uses, not a larger object to dig it out of. What a later call needs from a result is a field of that result, ready to pass. A script never allocates, copies or reads internal fields to connect two public calls; if it has to, the API is incomplete.
- A result never holds placeholder values that look like data. A quantity that cannot be computed has an empty field (a `NULL` data pointer), not zeros.

What a reader sees:

- No code for situations that cannot happen.
- One fact, one field.
- Nothing is computed or allocated that nothing reads.
- Setup repeated in several functions is written once, as an internal helper.
- A larger structure is not faked to reuse a function; the shared part is split out to take what it needs.

Something that looks removable but follows a convention shared with other headers, or that a caller cannot do without, stays, and its doc says why.

A review of a header is a refactor, and is checked:

1. List the public functions and types and ask the caller questions of each; read the internals and ask the reader questions.
2. Write or run an example that uses only public functions. What it has to work around is what the API is missing.
3. After the change the correctness suites pass, also under the sanitizers; outputs are compared with the previous version on the same inputs; a header with a hot loop is timed against the previous version. A changed output means the change was not a simplification.
4. The header's doc records what changed and what was kept, with the reason for each.

## Models

`docs/IMPLEMENTING_A_MODEL.md` holds the structure every model follows: the spec, parameter and model types, link and unlink, `fit` building its own optimizer, the fit result and its diagnostics, and fit caching. Data are one column per sample or period. There are three fit shapes:

- **supervised** (`nn/mlp.h`): `fit(train_X, train_Y, criterion, hyperparams, options)`; a `fit_with_optimizer` taking an explicit optimizer sits beside it for work whose subject is the optimizer;
- **likelihood** (`sd/`): `fit(y, initial_guess, options)`, minimising the negated log-likelihood with `solver/lbfgs.h`;
- **closed form** (`varima/`, `lp/`): no optimizer; the fit reports fit notes instead of convergence.

A `DataFrame` never appears in a `fit` or `forecast` signature, which takes a plain `Mat`; loading and selecting data happen before the fit.

`sd/qvarma.h` and `sd/score_driven_location.h` predate the type layout of `docs/IMPLEMENTING_A_MODEL.md`: their `<Model>Params` (`QvarmaParams`, `SdlocParams`) is the constrained model, and the unconstrained parameters are a flat vector `theta`, mapped by `_<model>_link`/`_<model>_unlink` and `<model>_params_from_theta`.

## Tests

`tests/` has three directories, one question each:

- `tests/correctness/`: is one header right;
- `tests/integration/`: does the hand-off between two modules hold. A test belongs here when it includes headers from at least two directories and its subject is the seam between them. It needs a second path to the same answer and a negative control. Rules and index: `docs/INTEGRATION_TESTS_DOCUMENTATION.md`;
- `tests/performance/`: is it fast enough. Never mix timing and correctness in one file.

A test file is named for the question it answers (`adf_correctness.c`, `qvarma_identification.c`), so a second kind of test on the same header has somewhere to go. The older `test_<noun>.c` files keep their names. A file a test writes is named after the test.

Every function gets:

- a known-output case computed by hand, or a property that must hold (a product with the identity, a factor's orthogonality, a solve residual under tolerance);
- a strided view as input where the function takes a matrix;
- at least one adversarial input: zero or identity matrix, a single element or row, near-singular or badly scaled values, truncated or garbled text for parsers;
- where the function is non-trivial, a slow, obviously correct reference implementation in the test file to compare against.

Read the implementation first and aim at its fragile points: size thresholds, both branches of every contiguity check, error paths. Test the public API. Randomized inputs use a fixed seed and are biased toward fragile regions, since uniform noise is well conditioned on average. Floating-point results are compared with a tolerance, never `==`, including two routes to the same number: under `-ffast-math` the order of a sum depends on compiler version and instruction set, so a bit-identical check can pass on one machine and fail on another.

Checks that finish within a second run in `make test`; larger inputs run under `STRESS=1` through `make test-stress`. Code that allocates is run under the sanitizers before committing:

```bash
make CC=gcc CFLAGS="-fsanitize=address,undefined -g -O1" test
make test-integration-asan
```

`CFLAGS` goes on the make command line; an environment variable is overridden by the Makefile.

Every new header gets a correctness test file at once. Every new binary gets a Makefile target, and every new test binary goes into the `test` and `test-stress` lists. Suites that run Python or R (`make test-*-python`, `make test-*-r`) and Monte Carlo studies (`make study-*`) are outside `make test`.

`check.sh` runs every suite, writes `test_report.txt` and is the pre-commit hook (`bash scripts/install-hooks.sh` after cloning). `test_report.txt` is committed, so a commit carries the test run that justified it.

## Files written

Nothing reads or writes outside the repository. Reports, caches and scratch files go to `out/`, or `tests/integration/out/` and `examples/out/` where a suite already uses them. C paths are relative to the repository root and the binary creates the directory. Python and R drivers build paths from their own location and put temporary directories under `out/`. Third-party code a test compares against is cloned into `_temp/`. `check.sh` fails if a tracked file names `/tmp`, a home directory or a system temporary directory. The one exception is `make install-*`, which writes to `PREFIX`.

## Performance

- Timings run at every hardware thread the machine has, counted at run time (`omp_get_max_threads()`). Nothing lowers it: no `OPENBLAS_NUM_THREADS=1`, no `omp_set_num_threads` around a timed region. A lower count appears only beside the full one, where the count is the subject (a scaling curve, a threshold).
- An OpenMP loop over jobs that call OpenBLAS runs OpenBLAS at one thread inside each job; a pthread build of OpenBLAS has to be told. Serial code is not timed inside `#pragma omp parallel num_threads(1)`: OpenBLAS starts a thread team per call from there, about a millisecond each.
- Compare two versions by alternating them within pairs, then again in the opposite order; a difference whose sign flips is noise. Read the clock once per batch of calls: on a machine whose clock source is `hpet` one read costs over a microsecond. Every report states its thread count.
- Profile before optimizing; the cost is usually in `mat_mul`, a `linalg/factor.h` kernel, or one loop.
- Ask two questions of slow code: can it be made faster (layout, loop order, hoisting, a reduction recomputed), and does it need to happen at all. For the second, trace who reads each value: work nothing reads is deleted, and work that only feeds a flagged branch runs only when the flag is set.
- The core is benchmarked against the external package doing the same thing (NumPy, SciPy, pandas, JAX, R), as a `tests/performance/bench_<noun>.c` and `bench_<noun>.py` pair. Models are compared only against previous versions of themselves; that harness does not exist yet, so no speed claims are made for models.
- A performance change is written up with its mechanism: what the old code spent its time on and why the new one avoids it. Open gaps go in `docs/PERFORMANCE_BACKLOG.md`. A doc reports where this library loses as well as where it wins.
- The thresholds measured on the development machine (`MAT_GEMM_SMALL`, `TRSM_SMALL_N`, `TENSOR_OMP_MIN_*`, `MAT_CUMSUM_OMP_*`, `MAT_ROLLING_*`) are re-derived by their `bench-` targets on new hardware.

## Documentation

Each header has one doc, `docs/<NAME>_DOCUMENTATION.md`: API, contracts, conventions, testing, known limitations. A new doc file comes only with a new header; a new function or caveat extends an existing doc. A doc is roughly 50 to 300 lines. Past that, the largest self-contained section moves to its own file, split by when a reader needs it (calling, trusting a result, changing the code), and is linked from the original. Topics shared by every layer (memory ownership, special values, row-major layout) go in the doc of the lowest layer where they arise, currently `docs/MATRIX_DOCUMENTATION.md`.

An implementation based on a paper or someone else's code cites it so it can be found unambiguously: full reference for a paper; name, author, link and version for code.

Docs state facts: what was done, what was measured, what the number was. No dramatic framing, no editorializing adjectives, no openings that put the story before the result. A summary covers every case measured. A number comes with its experiment: what was varied and what was held fixed, the data and its size, the units, the repetitions and seed, and the repository command that reproduces it. No labels invented during the work. Terms not standard in the field are defined where first used.

## Code and comments

- Names a paper gives keep the paper's name, spelled out where the symbol cannot be (`Psi_star`, `Omega_inv`, `nu`); only unnamed quantities get descriptive names. No emojis.
- No spaces to line up tokens, values or comments across lines.
- A name that only makes sense as a reply to a review objection means the design needs changing.
- A comment explains why: a reason, a constraint, a measurement the code depends on. It does not restate the line.
- Comments are plain ASCII: `nu`, `Sigma`, `->`, `<=`, `sum_i`.
- No banners, boxes, dividers of repeated characters or ASCII art. A blank line separates sections; one plain sentence labels one if needed.
- A comment does not defend the code against an objection or narrate the file's history.

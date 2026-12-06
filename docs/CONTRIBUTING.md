# Contributing

How to make each kind of change to et_al., and the rules every change follows. Adding a model has its own guide, `docs/IMPLEMENTING_A_MODEL.md`. What a header does and why is in that header's doc under `docs/`. When a header's doc and this file disagree, one of them is wrong and is fixed in the same change.

## Setup and checks

Install the pre-commit hook once after cloning:

```bash
bash scripts/install-hooks.sh
```

The hook runs `check.sh`, which builds every suite and example, runs them, and writes `test_report.txt`. It also fails if a build output is tracked by git, if `make test` and `check.sh` list different suites, or if a tracked source names a path outside the repository. `test_report.txt` is committed, so each commit records the run that passed it.

Other commands:

```bash
make test
make MAT_DOUBLE=1 test
STRESS=1 ./check.sh
python3 scripts/style_audit.py
```

`make test` runs the correctness and integration suites in single precision, and `MAT_DOUBLE=1` in double. `STRESS=1` adds each suite's larger randomized runs. The style audit writes `out/style_audit_report.txt`; it finds non-ASCII comments, decoration and alignment spacing exactly, and lists phrase matches for a person to judge.

## Adding a function

Put it in the header whose role it shares, and test and document it there. If the function needs something from a higher layer, it is in the wrong header. If it is a general math or statistics primitive needed by a model, it goes in the core, not in the model's file.

## Adding a header

A new header is justified when its functions call existing headers and no existing header needs to call them. Otherwise extend the header that has the same role.

The directory follows the role:

- `linalg/`: dense linear algebra.
- root: standalone core layers (`ad.h`, `json.h`, `special.h`, `stats.h`, `regression.h`).
- `random/`: the generator and resampling schemes over indices.
- `dist/`, `dist/mv/`: probability distributions, univariate and multivariate.
- `basis/`: basis expansions that produce design matrices.
- `inference/`: tests that return a statistic and a verdict.
- `filter/`: filters of a series.
- `solver/`: optimizers.
- `frame/`: loading, wrangling and querying data.
- `cluster/`: running work across machines.
- `nn/`, `sd/`, `varima/`, `lp/`, `ss/`: models.

Name it `<directory>/<noun>.h`. The base file of a directory repeats its name (`random/random.h`). Internal functions start with an underscore.

The header is core tier if it returns no fitted model, and model tier if it returns one through `fit`. Core depends only on core, model only on core. `tests/`, `examples/` and `scripts/` are development tier and are never included by either.

Then, in the same change:

1. a correctness suite under `tests/correctness/` (see Tests);
2. a Makefile target for it, added to the `test` and `test-stress` lists and to `SUITES` in `check.sh`;
3. an include in `tests/integration/header_composition.c` and `header_composition_reverse.c`;
4. for a new root header, an entry in `CORE_HEADERS` in the Makefile; for a new directory, an entry in `CORE_SUBDIRS` or `MODEL_SUBDIRS` and in `ALL_HEADERS`;
5. a doc `docs/<NAME>_DOCUMENTATION.md` whose Overview states the tier.

## Tests

- `tests/correctness/` checks one header.
- `tests/integration/` checks the hand-off between headers in two different directories, with a second path to the same answer and a negative control; its rules are in `docs/INTEGRATION_TESTS_DOCUMENTATION.md`.
- `tests/performance/` times code. Timing and correctness checks are never in the same file.

Name a test file for the question it answers, without the word test: `qvarma_identification.c`, `block_bootstrap_correctness.c`. A file a test writes goes under `out/` and is named after the test.

Read the implementation before writing its tests, and aim at what can break: size thresholds, both branches of every contiguity check, error paths. Test through the public functions. Every function gets:

- a value computed by hand, or a property that must hold, such as a solve residual under tolerance;
- a strided view as input, where it takes a matrix;
- an adversarial input: zero or identity matrix, a single element, near-singular or badly scaled values, truncated text for a parser;
- when it is not trivial, a slow and obviously correct implementation in the test file to compare against.

Random inputs use a fixed seed and are biased toward the fragile cases. Floating-point results are compared with a tolerance. This includes two routes to the same number: under `-ffast-math` the order of a sum depends on the compiler version and the instruction set. `tests/check.h` has counting assertions for checking a family of numbers at once.

Code that allocates is run under the sanitizers before committing. `make test-integration-asan` and `make ad-asan` do it for their suites. Any other suite is built by hand, adding `-DMAT_DOUBLE` for the suites the Makefile builds with `STAT_CFLAGS`:

```bash
gcc -fsanitize=address,undefined -g -O1 -fopenmp $(pkg-config --cflags openblas) tests/correctness/<suite>.c -lm $(pkg-config --libs openblas) -o out/<suite>.asan
```

Suites that call Python or R (`make test-*-python`, `make test-*-r`) and Monte Carlo studies (`make study-*`) are outside `make test`.

## Changing existing code

A change meant to leave results alone, such as a refactor or a speed-up, is checked by running the old and the new build on the same inputs over several seeds and comparing the outputs byte for byte. Any difference means the change did something else. Say which settings and branches the comparison did not reach.

For speed:

- Run at every hardware thread the machine has. Do not set `OPENBLAS_NUM_THREADS=1` or `omp_set_num_threads` around a timed region. A lower thread count is reported only beside the full one, when the count is what is being studied.
- Time individual loops with a counter that costs a few cycles. Timing whole functions measures the timer and changes the code that is compiled.
- Compare two builds by alternating them within pairs, then again in the reverse order. A difference whose sign flips is noise. Discard the first runs after an idle period.
- Ask whether the code can be made faster, and also whether it needs to run at all: trace who reads each value, delete work nothing reads, and run work that only feeds a flagged branch when the flag is set.
- Keep a change only if it measures faster. Revert one that measures the same.
- Record each change in the header's doc with its mechanism, what the old code spent its time on and why the new code does not. Record rejected attempts with their numbers. Open gaps go in `docs/PERFORMANCE_BACKLOG.md`.

Core headers are benchmarked against the external package that does the same thing, as a `tests/performance/bench_<noun>.c` and `bench_<noun>.py` pair. Models are compared only with earlier versions of themselves.

## Documentation

Each header has one doc. A new doc comes with a new header; a new function or caveat extends the existing doc. A doc is about 50 to 300 lines. Past that, the largest self-contained part moves to its own file, chosen by when a reader needs it: to call the code, to trust a result, or to change the code. A topic shared by every layer goes in `docs/MATRIX_DOCUMENTATION.md`.

A paper is cited in full. Code is cited by name, author, link and version. A number comes with the experiment that produced it: what varied and what was fixed, the data and its size, the units, the repetitions and seed, and the command that reproduces it. Report every case measured, including those where this library loses. Write plain statements of what was done and measured. Use no labels invented during the work, and define terms that are not standard in the field.

## Rules for all code

Dependencies are OpenBLAS and what ships with GCC: libc, libm, and libgomp under `-fopenmp`. `cluster/cluster.h` also uses POSIX sockets and processes. No LAPACK or LAPACKE. Check with `nm --undefined-only` on an object that references the public functions, and before adding an include or link flag, find which package provides it. An optional dependency has every entry point stubbed behind a feature macro. Python and R are used only by development-tier suites.

OpenBLAS does the operations it has kernels for, at sizes where the call costs less than the arithmetic; below that size a plain loop is used, at a crossover measured by `make bench-small_blas_threshold`. Everything else is written here in C. Do not copy what a lower layer already does; call it, or move the new code down. A helper needed by two headers goes in the lower one.

A `Mat` is a view into a flat row-major buffer. Every loop walks by `stride`, and every CBLAS call passes `CblasRowMajor` with `stride` as the leading dimension; details in `docs/MATRIX_DOCUMENTATION.md`. Whether a function returns a view or a copy follows its family. Each allocation has one owner, which frees it.

Under `-ffast-math`, `isnan` and `isinf` always return false. Use `MISNAN` and `MISINF`, check for non-finite values in data read from memory before computing from it, and in tests store and read a deliberate NaN through `volatile` as `tests/check.h` does. Accumulating statistics pass a NaN through to the result, while functions that sort or return a verdict assert; the list is in `docs/FRAME_DOCUMENTATION.md`. Systems are solved through a factorization, never by forming the inverse.

A contract violation asserts. A matrix that is singular because of the data is reported through a status argument instead (`docs/DECOMP_DOCUMENTATION.md`). A parameter value that an optimizer probes and the model cannot evaluate returns a sentinel (`docs/IMPLEMENTING_A_MODEL.md`).

A public function is one a caller needs, callable with public types. It takes the values it uses rather than a larger object to extract them from. A result never holds placeholder values that look like data, and a length, shape or flag returned with it is derived from what was actually computed. Nothing is computed that nothing reads.

Names a paper gives keep the paper's name (`Psi_star`, `Omega_inv`, `nu`). Do not pad with spaces to line up tokens across lines. Comments explain why, in plain ASCII, without banners or dividers, and do not argue with a reviewer or tell the file's history.

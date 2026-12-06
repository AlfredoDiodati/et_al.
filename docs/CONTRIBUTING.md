# Contributing

This file describes how to make changes to et_al. Adding a model is covered separately in `docs/IMPLEMENTING_A_MODEL.md`. Each header is documented in its own file in `docs/`.

## Setup

After cloning, install the pre-commit hook with `bash scripts/install-hooks.sh`. The hook runs `check.sh`, which builds and runs the correctness and integration suites and builds the examples. It writes the full output to `test_report.txt`, which git ignores. `check.sh` also fails if git tracks a build output, if its list of suites differs from the list in the Makefile's `test` target, or if a tracked source file refers to a path outside the repository.

Other commands:

- `make test` builds and runs the suites in single precision, and `make MAT_DOUBLE=1 test` in double precision.
- `STRESS=1 ./check.sh` also runs the larger randomized cases of each suite.
- `python3 scripts/style_audit.py` writes `out/style_audit_report.txt`. It reports non-ASCII characters in comments, decoration and alignment spacing, and lists phrases that may break the documentation style for a person to review.

## Adding a function

Add the function to the existing header with the same purpose, add its tests to that header's suite, and document it in that header's documentation file. A header calls only headers below it. A general mathematical or statistical routine needed by a model is added to a core header, where other code can also use it.

## Adding a header

Create a new header only if its functions use existing headers and no existing header needs to use them. Otherwise add the functions to an existing header.

The header goes in the directory for its purpose:

- `linalg/`: dense linear algebra.
- `random/`: random number generation and resampling of indices.
- `dist/`: probability distributions, with multivariate ones in `dist/mv/`.
- `basis/`: basis expansions that produce design matrices.
- `inference/`: hypothesis tests that return a statistic and a decision.
- `filter/`: filters of a time series.
- `solver/`: optimizers.
- `frame/`: reading, transforming and querying tabular data.
- `cluster/`: distributing work across machines.
- `nn/`, `sd/`, `varima/`, `lp/`, `ss/`: models.
- the repository root: core headers that belong to none of these directories.

The file is named `<directory>/<name>.h`. The header that the other headers of a directory include is named after the directory. Internal functions start with an underscore.

A header that fits a model and returns the fitted model belongs to the model tier. Every other header belongs to the core tier. A core header does not include a model header. No header includes anything from `tests/`, `examples/` or `scripts/`.

A new header needs, in the same change:

1. a correctness suite in `tests/correctness/`, described under Tests;
2. a Makefile target for that suite, added to the `test` and `test-stress` lists and to `SUITES` in `check.sh`;
3. an include in `tests/integration/header_composition.c` and in `tests/integration/header_composition_reverse.c`;
4. for a header at the repository root, an entry in `CORE_HEADERS` in the Makefile, and for a new directory, entries in `CORE_SUBDIRS` or `MODEL_SUBDIRS` and in `ALL_HEADERS`;
5. a documentation file `docs/<NAME>_DOCUMENTATION.md` that states the tier in its first section.

## Tests

Tests are in three directories. `tests/correctness/` checks one header. `tests/integration/` checks code that passes data between headers of two different directories; its rules are in `docs/INTEGRATION_TESTS_DOCUMENTATION.md`. `tests/performance/` contains timing code, which is kept out of the other two directories.

A test file is named after what it checks and does not contain the word test, for example `block_bootstrap_correctness.c` for the correctness of the block bootstrap. Files written by a test go in `out/` and are named after the test.

Read the implementation before writing the tests, and test its size thresholds, both branches of each check for contiguous memory, and its error paths. Test through the public functions. Each function needs:

- an expected value computed by hand, or a property that must hold, for example a residual below a tolerance after a solve;
- a strided view as input, if it takes a matrix;
- at least one difficult input, for example a zero or identity matrix, a single element, a near-singular or badly scaled matrix, or truncated text for a parser;
- for a function that is not trivial, a comparison with a slow and simple implementation written in the test file.

Random inputs use a fixed seed and include values near the difficult cases. Floating-point results are compared with a tolerance, including two computations of the same number, because with `-ffast-math` the order of a sum depends on the compiler version and the instruction set. `tests/check.h` has assertion macros that count failures instead of stopping at the first one.

Code that allocates memory is run under AddressSanitizer and UndefinedBehaviorSanitizer before it is committed. `make test-integration-asan` and `make ad-asan` do this for their suites. For any other suite, build it by hand, adding `-DMAT_DOUBLE` if the Makefile builds the suite with `STAT_CFLAGS`:

```bash
gcc -fsanitize=address,undefined -g -O1 -fopenmp $(pkg-config --cflags openblas) tests/correctness/<suite>.c -lm $(pkg-config --libs openblas) -o out/<suite>.asan
```

The suites that call Python or R (`make test-*-python`, `make test-*-r`) and the Monte Carlo studies (`make study-*`) are not part of `make test`.

## Changing existing code

If a change is not supposed to change any result, for example a refactor or a speed improvement, build the old and the new version, run both on the same inputs with several seeds, and compare the outputs byte for byte. State which settings and code paths the comparison did not cover.

To measure speed:

- Use all hardware threads. Do not set `OPENBLAS_NUM_THREADS=1` or call `omp_set_num_threads` around the timed code. Report a lower thread count only next to the result at the full count, when the effect of the thread count is what is measured.
- Time loops with a counter that costs a few cycles rather than whole functions with a clock. A clock call can cost more than a short function, and it prevents some compiler optimizations of the code around it.
- Run the two versions alternately in pairs, then repeat with the order reversed. If the sign of the difference changes, the difference is noise. Discard the first runs after the machine has been idle.
- Besides making the code faster, check whether the work is needed. Find which code reads each computed value, remove computations whose result is never read, and run computations that only serve a branch behind a flag only when the flag is set.
- Keep a change only if it is measured to be faster, and revert it if the times are the same.
- Document each kept change in the header's documentation file, with what the old code spent its time on and why the new code does not. Also document the attempts that were rejected, with their measurements. Known slow parts that are not fixed yet are listed in `docs/PERFORMANCE_BACKLOG.md`.

Core headers are compared with the external package that computes the same thing, using a `tests/performance/bench_<name>.c` and `bench_<name>.py` pair. Models are only compared with earlier versions of themselves.

## Documentation

Each header has one documentation file. A new file is created only for a new header, and new functions or limitations are added to the existing file. A file should be between about 50 and 300 lines. When it grows longer, move its largest self-contained part to a separate file that is read at a different moment, for example when changing the code instead of when calling it, and link to it from the original file.

Cite a paper with its full reference, and code with its name, author, link and version. Give each number together with the experiment that produced it: what was varied and what was fixed, the data and its size, the units, the number of repetitions and the seed, and the command that reproduces it. Report all measured cases, including those where this library is slower or less accurate. Describe what was done and what was measured without adjectives that judge the result, do not use names invented during the work, and define terms that are not standard in the field.

Code comments should never refer to other files, as they tend to be overlooked as the repository structure changes, which creates internal contradictions. Instead, the code comments should just be used to simplify the reading of the code, with meaningful information or side notes. 

## Working with LLMs

Contributions can be written with the help of a large language model. However, the contributor should be careful that the coding agent respects the policies and conventions of the repo. The points that follow address the mistakes models make most often in this repository, and can be given to the model as instructions, or directly as context to be read before any change is made.

Be skeptical of initiatives by the LLM that are not asked for. Though the code is not directly written by a human, the code changes should reflect the intentions of the human who made the prompt. The changes and choices taken should be clear and explainable by the developer himself. Changes that cannot be clearly explained to the right level of detail without the assist of the LLM are a sign of vague intention of the developer, which result in vague instructions for the LLM and often, to poor outcomes.

This implies the following rules:

1) The LLM should be instructed to report and openly discuss about the changes or additions that were not asked for, and should be included only after a confirmation by the human, who should understand the reasoning behind those changes.

2) If a request made by the developer can be read in more than one way, the LLM should be instructed to ask for clarification first. For a doubt that comes up during the work, assumption taken should be stated and what would change if such assumptions are wrong.

3) If the LLM does not know something, it should explicitly say so, instead of inventing a narrative. Explanations constructed to fit an observed result as an established fact are dangerous and a form of deception that should not be tolerated, because it could lead the developer on taking critical decisions over that assumption. The developer should be made aware if the reason for an outcome is not known. 

4) When asked whether something should change, the change should be judged based on its merits by both the human and the LLM. Keeping the current version is not an argument by itself. The LLM should disagree when the contributor is wrong, and keep that position unless given a reason to change it.

Furthermore, the LLM should respect the following practical rules when it writes Code:

- Read the documentation before writing code against them, and use their functions instead of writing private copies. If a general routine is missing from the library, say so; it is added to the library, not to the code that needs it.
- Checks written during the work are added to the repository as tests with a Makefile target, not left as temporary scripts. Their output goes in `out/`.
- Run Makefile targets and `check.sh` directly.
- Do not claim that code cannot be made faster. If no improvement was found, report what was measured and what was tried.
- Use descriptive names and no emojis. Write formulas in comments and documentation as plain text, for example `h(w) = 4 lambda (1 - cos w)^2`.

Reporting to the contributor:

- Give the answer first, in terms of the object it concerns, such as the estimator, the matrix or the series, and then what happens next. Leave out the order in which things were done and what was found along the way unless asked.
- Keep the report short. Details, tables and logs go in files.
- Give every number with the setup that produced it, as described under Documentation, and define each label the first time it is used.
- Use exact statements. Do not replace an explanation with a metaphor or a general description, and do not use wording that exaggerates or promotes a result.
- When asked to review earlier work, list its defects. Do not defend it.

## Rules for all code

et_al. depends on two things: the C compiler with its runtime libraries (libc, libm, and libgomp when building with `-fopenmp`), and OpenBLAS. Code may use only what the standard builds of these provide. A special build or distribution of either can bring in additional libraries or interfaces; code that compiles only because such a build is installed must be changed to not use them. To check, compile an object that uses the public functions and list its undefined symbols with `nm --undefined-only`. Before adding an `#include` or a linker flag, find which package provides it. A dependency that is optional is placed behind a feature macro, with a replacement for each function it uses. Python and R are used only by the comparison suites in `tests/`.

Operations that OpenBLAS implements are done by calling OpenBLAS, except below a matrix size where the call costs more than the computation. That size is measured by `make bench-small_blas_threshold`. Everything else is written in C in this repository. If a lower layer already implements something, call it or move the new code into that layer. A helper used by two headers goes in the lower of the two.

A `Mat` is a view into a row-major buffer. Loops index rows with `stride`, and calls to OpenBLAS pass `CblasRowMajor` and `stride` as the leading dimension. The memory layout is described in `docs/MATRIX_DOCUMENTATION.md`. A function returns a view or a copy depending on what the other functions of the same kind return. Each allocation has one owner, which frees it.

With `-ffast-math`, `isnan` and `isinf` always return false. Use `MISNAN` and `MISINF`, and check data for non-finite values when it is read, before computing with it. In a test, write and read back an intended NaN through a `volatile` variable, as the helpers in `tests/check.h` do. Statistics computed by accumulation return NaN when the data contain one, and functions that sort the data or return a test decision stop with an assert; the full list is in `docs/FRAME_DOCUMENTATION.md`. Linear systems are solved with a factorization instead of by computing the inverse.

Invalid input from the caller, such as a wrong shape, stops the program with an assert. A matrix that is singular because of the data is reported through a status argument instead, as described in `docs/DECOMP_DOCUMENTATION.md`. A parameter value that the optimizer tries and the model cannot evaluate returns a sentinel value, as described in `docs/IMPLEMENTING_A_MODEL.md`.

A function is public only if callers need to call it, and its arguments are public types. It takes the values it uses as arguments instead of a larger structure that contains them. A result does not contain placeholder values that could be mistaken for results, and any length, shape or flag returned with it is computed from the result. Values that no code reads are not computed.

Quantities named in a paper keep the paper's name, spelled out where the paper uses a symbol, for example `Psi_star`. Code is not padded with spaces to align tokens on consecutive lines. Comments explain the reason for the code, use only ASCII, contain no banners or lines of repeated characters, and do not reply to review comments or describe the history of the file. A comment does not send the reader to another file, such as a documentation file or another source file, for an explanation, because such a reference is not updated when the other file changes; it states what the reader needs. This does not apply to includes, build rules and paths the code reads or writes.

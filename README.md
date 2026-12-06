# ET_AL. - EconomeTrics (&) ALgebra

ET_AL. is a C11 econometrics and machine learning library, built to reach the performance of JAX, NumPy and numba while being able to keep C's low level control.

It includes commonly used tools in machine learning and statistics development (linear algebra engine, automatic differentiation, probability distributions, gradient-based optimizers, DataFrame tools, ...), all written in a simple, coherent, functional API.

The only dependencies required are OpenBLAS and GCC; everything else is C with no further external libraries.

## What can I do with this software?

Build Machine Learning or Econometrics models with full low level control. With the current implementation you can expect a performance increase over sequentially compiled numpy/scipy models on CPU with limited cores, with JAX / numba on GPU as upper bounds of performance for Deep Learning models or other computationally intensive operations.

### Motivation

To make efficient models in Machine Learning and Econometrics one often has to create very efficient implementations, which may require low level control. While most sequential linear algebra routines (e.g. numpy) are written in C/assembly, they often have a lot of general purpose steps in their higher level language, adding overhead to the low-level computations.

Furthermore, these general purpose packages often have very complex implementations and abstractions that do not integrate with each other, making them more suitable for being used as they are rather than developing upon them.

JIT-compilation engines often solve the overhead problem with the tradeoff of forcing restrictive syntax, and making the underlying computation engine a black-box. Due to this, optimizing the implementations becomes challenging.

Instead, this project builds a set of tools that reduce overhead in the implementation of statistical models and are easy to optimize if assisted by an LLM, which can easily understand the low-level mechanism of the implementation with few examples and design choices.

### AI full disclosure

This software is developed with strong assistance from Claude and with humans leading the ideas, testing, and debugging. We say this openly because it shaped how the project was built. If you are not happy with AI-developed code, this software is not for you.

## Installation

ET_AL. is header-only; "installing" it means making its headers, plus the OpenBLAS flags they need, available to another project's compiler, not building a `.so`/`.a` of its own. Two installable tiers exist:

```bash
sudo make install-core PREFIX=/usr/local    # math + general-purpose statistics only
sudo make install-model PREFIX=/usr/local   # install-core, plus model architectures
```

`PREFIX` defaults to `/usr/local` if omitted. Each target installs headers to `$(PREFIX)/include/et_al./`, preserving the repo's own relative directory structure so that, for example, `nn/mlp.h`'s `#include "../ad.h"`/`#include "../solver/optimizer.h"` still resolve correctly after installation, and writes a `pkg-config` file (`et_al.-core.pc` / `et_al.-model.pc`) to `$(PREFIX)/lib/pkgconfig/`. A consuming project then just needs:

```bash
cc myproject.c $(pkg-config --cflags --libs et_al.-model) -o myproject
# math-only tier:
cc myproject.c $(pkg-config --cflags --libs et_al.-core) -o myproject
```

```c
#include <linalg/mat.h>
#include <inference/unit_root.h>
/* for example: */
#include <nn/mlp.h>     /* only after installing the model tier */
#include <sd/qvarma.h>  /* likewise */
```

`et_al.-model.pc` declares `Requires: et_al.-core`, so referencing `et_al.-model` alone pulls in everything, including the OpenBLAS/`libm` flags baked into `et_al.-core.pc` at install time, with no need to reference both `.pc` files yourself.

If the chosen `PREFIX` is one `pkg-config` does not search, the install says so and prints the `export PKG_CONFIG_PATH=...` line needed to fix it. That is checked against `pkg-config --variable pc_path pkg-config` at install time rather than guessed from whether the prefix looks standard, so the note appears exactly when it is needed and not otherwise.

`make uninstall-core` / `make uninstall-model` (same `PREFIX`) reverse the corresponding install; `uninstall-core` also removes the model tier if present.

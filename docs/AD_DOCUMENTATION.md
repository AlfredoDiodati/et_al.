# ad.h - Reverse-mode automatic differentiation (backpropagation)

## Overview

**Installation tier:** core (see [Installation tiers](CONTRIBUTING.md#installation-tiers) in `docs/CONTRIBUTING.md`) — a general-purpose numerical tool, not a model implementation.

`ad.h` implements general-purpose reverse-mode automatic differentiation: given any scalar expression built from the ops below, it computes the exact gradient with respect to every traced input in a single backward pass. It is not tied to any specific loss function, distribution, or solver - it differentiates whatever computation graph is built with its ops, the same way any autodiff engine (PyTorch's autograd, JAX's grad) does, just without operator overloading (C has none) and at the granularity of whole matrix operations rather than individual scalars.

Adjoint (backward / vector-Jacobian-product) formulae are taken, wherever they apply as literally stated, from:

> K. Jonasson, S. Sigurdsson, H. F. Yngvason, P. O. Ragnarsson, P. Melsted. "Algorithm 1005: Fortran Subroutines for Reverse Mode Algorithmic Differentiation of BLAS Matrix Operations." *ACM Trans. Math. Softw.* 46(1), Art. 9, 2020.

That paper's contribution - and the reason it's a good fit here - is deriving reverse-mode adjoints at the level of whole matrix operations (`gemm`, `getrs`, `det`, matrix inverse, ...) rather than decomposing every operation into a scalar computation graph. A matmul `C=AB` of `n`x`n` matrices has a computation tree of ~`2n^3` scalar nodes if you differentiate it element by element, but the matrix-level adjoint `Abar += Cbar*B^T, Bbar += A^T*Cbar` needs no more storage than `A`, `B`, `C` themselves. Several of the operations this file needed (solve, determinant, matrix inverse) the paper derives via differentiating the *inverse* operation (its Section 2.3) rather than from scratch - and this library already had forward implementations of exactly those operations in `linalg/decomp.h`/`linalg/solver.h`, which is what made a first, useful version of this file tractable to build directly from the paper rather than needing new research.

## Scope

This file covers the scalar and matrix half of `ad.h`. The same header also
differentiates expressions over `linalg/tensor.h`'s n-dimensional `Tensor`
through a `TensorNode`, including a batched matrix product and `einsum`; that
half is documented in [`AD_TENSOR_DOCUMENTATION.md`](AD_TENSOR_DOCUMENTATION.md),
and everything below about the tape, creation order and `tape_backward` applies
to it unchanged.

Implemented: general dense arithmetic (`add`, `sub`, `scale` by a constant, `broadcast_mul` by a 1x1 node, elementwise `mul`/`div`, `exp`, `log`, `pow` by a constant exponent, `tanh`, `identity`, `swish`), the shape operations `slice` and `reshape`, `sum` and `dot` reductions, `matmul`, `squared_error`/`mean_squared_error`/`huber_error`/`logcosh_error` (all `Criterion`-shaped except `huber_error`, see below), and - the part that needed `linalg/decomp.h`/`linalg/solver.h` - `solve`, a Cholesky-factor solve, a one-sided triangular solve, `det`, and matrix `inv`.

`Activation` (`Node *(*)(Tape*, Node*)`) and `Criterion` (`Node *(*)(Tape*, Node *pred, Node *target)`) are two function-pointer types declared here, not in their first consumer (`nn/mlp.h`). Both are plain Tape/Node-level concepts - any future model header needs them the same way `nn/mlp.h` does, and a model header must not have to include another, unrelated model header just to get a shared type: a type two headers need belongs in the lower of the two (`docs/CONTRIBUTING.md`, Where code goes). `ad_tanh`/`ad_identity`/`ad_swish` are the three concrete `Activation`s so far; `ad_squared_error`/`ad_mean_squared_error`/`ad_logcosh_error` are three concrete `Criterion`s (`ad_huber_error` takes an extra `delta` argument, so it does not literally match the `Criterion` type - see its own comment).

Deferred: raw LU/Cholesky *factorization* adjoints (differentiating `mat_lu`/`mat_chol` themselves, as opposed to a solve or determinant that happens to use a factorization internally). The paper's formulae for these are a bottom-up, right-to-left triangular back-substitution procedure, not a single BLAS call - meaningfully more implementation work, and not needed as long as solves and determinants are differentiated directly, which covers the common MLE case (a quadratic form and a log-determinant, both expressible via `ad_solve`/`ad_chol_solve` and `ad_det` without ever needing the bare factorization's own adjoint).

No broadcasting, with one deliberate exception. Every op here requires exact shape matches between operands, the same contract `mat_add`/`mat_mul` etc. already have in `linalg/mat.h`. `dist/gauss.h`'s broadcasting is a separate, unrelated mechanism layered on top of plain `linalg/mat.h` calls - it has nothing to do with this file, and this file's ops don't inherit it. `ad_broadcast_mul(t, a, s)` is the one op that breaks the exact-shape rule, multiplying every element of `a` by a 1x1 node `s` - added because `ad_scale`'s constant factor has no gradient of its own (see Known limitations), and a traced scalar parameter that needs to multiply a vector has nowhere else to go without it. See its own comment in `ad.h` and the API reference below.

## Design

A `Node` wraps a `Mat` value together with an accumulated gradient `Mat` of the same shape (starts at zero), up to two parent pointers, and a `backward` callback. A `Tape` owns every `Node` created against it, in creation order, and frees them all together via `tape_free()`. Because a node's parents always exist before the node itself does (you cannot reference a node that hasn't been created yet), the tape's creation order is already a valid topological order - `tape_backward()` simply walks it in reverse, with no separate topological sort needed.

Every backward callback **accumulates** (`+=`/`-=`) into a parent's gradient rather than overwriting it. This matters whenever a value is used more than once - either as both operands of one op (`ad_emul(t, a, a)`, which correctly doubles the gradient via two accumulations landing on the same node) or, more subtly, as the input to two *separate* downstream nodes (`y1 = ad_scale(t,x,2); y2 = ad_scale(t,x,3); loss = ad_sum(t, ad_add(t,y1,y2))` must give `x`'s gradient as `2+3=5`, not just one of the two). Both cases are covered in `tests/correctness/test_ad.c`.

### Memory ownership - different from the rest of this library

Everywhere else in this codebase, every function returns an independent owner and the caller frees it. Here, ownership is per-`Tape`: `ad_leaf()` and every `ad_*` op return a `Node*` whose `val`/`grad` `Mat`s are owned by the tape they were created on, not by the caller. Call `tape_free(t)` once, after reading whatever gradients you need out of it, to free everything the tape holds - individual nodes are never freed one at a time. If you need a gradient to outlive the tape, `mat_copy()` it out first (see `gauss_ad_gradients()` in `tests/correctness/test_ad.c` for the pattern).

Within that, the two `Mat`s a node carries are owned differently, which matters if you ever write code that frees one. A node's **`grad` is not an owner**: its buffer is a slice of a tape block handed out by `tape_alloc`, and it is released when the block is, so `tape_free` never frees it individually. Calling `mat_free` on a node's gradient is therefore a double free rather than the merely redundant operation it used to be. Nothing in this library or its tests does so, but new code must not start.

A node's **`val`** is owned one of two ways, recorded in `Node.val_pooled`. For every op whose value is a plain elementwise computation or a small (1x1) reduction — `add`, `sub`, `scale`, `emul`, `ediv`, `exp`, `tanh`, `swish`, `log`, `lgamma`, `pow`, `slice`, `reshape`, `dot`, `sum`, `huber_error`, `logcosh_error`, `det`, `chol_quadform` — the value is written directly into a tape-allocated buffer (`val_pooled == 1`), and `tape_free` must not `mat_free` it, same as a gradient. `ad_matmul` is pooled too, because `linalg/mat.h`'s `mat_gemm` writes into a buffer handed to it where `mat_mul` allocates one. For `ad_solve`/`ad_chol_solve`/`ad_triangular_solve`/`ad_inv`, whose value comes from a `vec_solve`/`vec_chol_solve`/`vec_triangular_solve`/`mat_inv` call that allocates its own result, `val` is an ordinary individually-owned `Mat` (`val_pooled == 0`), and `tape_free` calls `mat_free` on it. This is entirely internal to `ad.h` — it does not touch `mat_new`'s allocation contract, so `linalg/mat.h` and every other caller of `mat_new` is unaffected.

A tape allocates one `Node` struct, one gradient buffer, and (for a `val_pooled` op) the value itself, per operation, and holds every one of them live until `tape_free` or `tape_reset`, which is the allocation pattern a general-purpose allocator handles worst. All three therefore come from a bump allocator over 64 KiB blocks, released together, with chunks rounded to 32 bytes so anything handed out keeps `mat_new`'s AVX2 alignment. `tests/performance/bench_tape_pool.c` measures pooling just the struct and gradient at 1.25x-1.86x on the allocation itself depending on node count, and picked the block size from a sweep between 4 KiB and 1 MiB; pooling the value too was worth a further 4.88x-11x on that same synthetic benchmark and 1.36x-1.72x on a realistic mvstudent log-likelihood tape (the gap explained by the BLAS-backed ops above, which stay unpooled and take a growing share of real wall time as node count grows).

`tape_reset(t)` reuses a tape's already-allocated blocks across an optimizer's per-iteration or per-epoch loop, instead of paying `tape_new`/`tape_free`'s `malloc`/`aligned_alloc`/`free` for the block chain on every iteration. It frees every unpooled node value exactly as `tape_free` does, then resets every block's used-byte count and the node count to zero, so the next build refills the same memory instead of growing new blocks. This needed the block chain to change from prepend order (most recent first) to chronological order (`Tape.first` is fixed for the tape's lifetime, `Tape.block` is whichever block is currently being filled) so `tape_alloc` can walk forward into an already-allocated block after a reset instead of only ever growing a new one. `tests/performance/bench_tape_reset.c` measures this on the same mvstudent workload: negligible at 100 observations (a single 64 KiB block already covers the whole tape), 1.45x-1.65x at 1000-10000, stacking with the value-pooling speedup above. Every `Node*` returned by an `ad_*` call before `tape_reset` becomes invalid after it, exactly as after `tape_free`.

## API reference

```c
Tape *tape_new(void)
void tape_free(Tape *t)
void tape_reset(Tape *t)          /* reuse t's blocks for another build/backward cycle instead of tape_free+tape_new */
Node *ad_leaf(Tape *t, Mat val)
void tape_backward(Tape *t, Node *output)

typedef Node *(*Activation)(Tape *t, Node *x);
typedef Node *(*Criterion)(Tape *t, Node *pred, Node *target);

Node *ad_add(Tape *t, Node *a, Node *b)
Node *ad_sub(Tape *t, Node *a, Node *b)
Node *ad_scale(Tape *t, Node *a, mreal s)
Node *ad_broadcast_mul(Tape *t, Node *a, Node *s)  /* s a 1x1 node - the "no broadcasting" exception, see Scope */
Node *ad_emul(Tape *t, Node *a, Node *b)
Node *ad_ediv(Tape *t, Node *a, Node *b)
Node *ad_exp(Tape *t, Node *a)
Node *ad_log(Tape *t, Node *a)
Node *ad_log1p(Tape *t, Node *a)
Node *ad_lgamma(Tape *t, Node *a)
Node *ad_lgamma_diff(Tape *t, Node *a, mreal shift)
Node *ad_pow(Tape *t, Node *a, mreal p)
Node *ad_tanh(Tape *t, Node *a)          /* Activation */
Node *ad_identity(Tape *t, Node *a)      /* Activation - the "linear output" case */
Node *ad_swish(Tape *t, Node *a)         /* Activation - x * sigmoid(x) */
Node *ad_slice(Tape *t, Node *a, int r0, int r1, int c0, int c1)
Node *ad_reshape(Tape *t, Node *a, int r, int c)
Node *ad_dot(Tape *t, Node *x, Node *y)
Node *ad_sum(Tape *t, Node *a)
Node *ad_matmul(Tape *t, Node *a, Node *b)
Node *ad_squared_error(Tape *t, Node *pred, Node *target)  /* Criterion */
Node *ad_mean_squared_error(Tape *t, Node *pred, Node *target)  /* Criterion */
Node *ad_huber_error(Tape *t, Node *pred, Node *target, mreal delta)  /* not literally a Criterion - extra arg */
Node *ad_logcosh_error(Tape *t, Node *pred, Node *target)  /* Criterion */
Node *ad_solve(Tape *t, Node *A, Node *b)
Node *ad_chol_solve(Tape *t, Node *L, Node *b)
Node *ad_triangular_solve(Tape *t, Node *L, Node *b, char trans)  /* L lower; trans 'N' or 'T'; b n x k */
Node *ad_transpose(Tape *t, Node *A)
Node *ad_spectral_norm(Tape *t, Node *A)  /* 1x1, the largest singular value */
Node *ad_chol_quadform(Tape *t, Node *L, Node *b)
Node *ad_det(Tape *t, Node *A)
Node *ad_inv(Tape *t, Node *A)
```

`ad_identity` returns its argument unchanged - literally the same `Node*`, not a copy or a new node - since an identity function's forward value and backward gradient are both just the input as-is; there is nothing for a dedicated backward callback to do. `ad_swish(a) = a * sigmoid(a)`, unbounded above and decaying (not saturating at a hard bound) for strongly negative inputs, unlike `ad_tanh`; its backward recomputes `sigmoid(a)` from the node's own parent value rather than caching it, the way `ad_log_backward` recomputes `1/a` instead of storing it. `ad_squared_error(t, pred, target)` is `ad_sum(t, ad_emul(t, diff, diff))` where `diff = ad_sub(t, pred, target)` - built entirely from existing ops, so its gradient is correct by construction, needing no new backward rule of its own. `ad_mean_squared_error` is `ad_squared_error` scaled by `1/n_elements` via `ad_scale` - same "built from existing ops" reasoning, and unlike `ad_squared_error` its value doesn't grow with `pred`/`target`'s element count, which matters when a criterion is compared across models with different output widths (e.g. an autoencoder's bottleneck size).

`ad_huber_error(t, pred, target, delta)` is `mean(0.5*e^2)` for `|e| <= delta` and `mean(delta*(|e|-0.5*delta))` beyond it (`e = pred - target`) - quadratic near zero, linear past `delta`, with a per-element gradient magnitude capped at `delta` so a single outlier cannot dominate a gradient step the way it can under `ad_mean_squared_error`. It needs its own backward rule (the piecewise case isn't expressible via existing ops the way `ad_squared_error` is) and stores `delta` in `aux`, the same untracked-constant convention `ad_scale` uses for its factor. Because `delta` is a genuine fourth argument, `ad_huber_error` does not match the plain `Criterion` signature `mlp_fit`'s `criterion` parameter requires - use it directly in a custom training loop (`nn/mlp.h`'s structural primitives, or `MLPFitOptions.on_epoch_end`, both stay public for exactly this), or wrap a fixed `delta` in a small 3-argument function first.

`ad_logcosh_error(t, pred, target)` is `mean(log(cosh(e)))` - the same quadratic-near-zero/linear-far-out shape as `ad_huber_error`, but with one closed-form gradient everywhere (`d/de[log(cosh(e))] = tanh(e)`), no piecewise case and no `delta` to choose, so unlike `ad_huber_error` it matches `Criterion` exactly and plugs directly into `mlp_fit`. Forward evaluates the numerically stable `log(cosh(e)) = |e| + log1p(exp(-2|e|)) - log(2)`, since `cosh(e)` itself overflows well before `|e|` reaches double digits.

`ad_leaf` wraps a `Mat` as an untracked input (a graph root) - it copies `val`, matching this library's usual "functions own new memory, never the caller's" convention for the copy itself, even though the copy then becomes tape-owned rather than caller-owned. Every other `ad_*` function both computes the forward value (by calling the corresponding `mat_*`/`vec_*` function, or a `linalg/factor.h` kernel directly) and records a backward rule on the tape.

`tape_backward(t, output)` seeds `output`'s gradient with `1` and runs every backward callback in reverse creation order. `output` must be `1`x`1` - a scalar loss, the standard "the gradient" convention every autodiff system uses.

### `ad_matmul`

`ad_matmul_backward` computes `Abar += Cbar*B^T, Bbar += A^T*Cbar` (table 3 "matrix product") through `mat_gemm`, `TransA`/`TransB` telling the BLAS kernel to read an operand transposed rather than materializing `B^T`/`A^T` as a separate matrix first, and `beta=1` accumulating straight into `a->grad`/`b->grad` rather than into a scratch buffer `ad_accum` then adds in. Earlier this called `mat_T` and `mat_mul` (an allocation and a full copy each) for both terms. The forward value goes through the same `mat_gemm`, into a pooled buffer, so the node costs no allocation of its own; unaffected by shape, including the non-square case (`test_matmul_nonsquare_fd`), which a square case cannot fully exercise since `Abar`'s and `Bbar`'s `gemm` calls use different transpose flags and a square shape cannot distinguish a transposed-dimension mistake in one from a compensating mistake in the other. Benchmarked before/after in Benchmark results below - about 1.1x-1.6x depending on `n`.

All three products - the forward one and the two adjoints - go through
`mat_gemm` rather than `cblas_?gemm` so that the small-size dispatch in
`linalg/mat.h` applies to them. That matters more here than anywhere else in
the library: a score-driven filter issues these three per period, at the
dimension of the observation vector, which is where a `gemm` call costs more
in dispatch than in arithmetic and where four concurrent threads serialize
inside OpenBLAS's per-process buffer table. Measured on `sd/qvarma.h` at
`K = 5`, `T = 400`, 42 parameters, float64, best of 5 rounds on an Intel
i5-7400 with `openblas_set_num_threads(1)`: one taped value-and-gradient
evaluation went from 1.380 ms to 0.379 ms at one thread, and from 9.755 ms to
0.476 ms at four - a four-thread throughput scaling of 0.57 before and 3.18
after, on a workload that is embarrassingly parallel and was running slower
with four threads than with one. `tests/performance/qvarma_analytic_filter.c` is
the benchmark; `linalg/mat.h`'s `MAT_GEMM_SMALL` is where the threshold comes
from.

### `ad_broadcast_mul`

`ad_broadcast_mul(t, a, s)` is `c = a*s`, every element of `a` scaled by the single value in `s`, a `1`x`1` node (asserted). It is `ad_scale`'s tracked-scalar counterpart: `ad_scale`'s `s` is a plain `mreal` with no gradient of its own, since it has nowhere to carry one, while here `s` is a `Node` the tape must differentiate through as well. `y = a*s` is bilinear in the pair `(a, s)`, the same shape `ad_dot`'s backward has for `(x, y)`: `abar += cbar*s` (`s`'s current value, broadcast to every element of `a`), `sbar += dot(cbar, a)`. Not from the TOMS paper, which has no scalar-broadcast row; derived by the same bilinear-pair reasoning `ad_dot` and `ad_emul` already use.

Pooled value/gradient like `ad_add`/`ad_scale`/every other plain elementwise op, so no allocation on this node beyond the tape block it already carves from - a further saving over routing the same multiply through `ad_matmul` (a `1`-contraction `gemm`, plus that op's own individually-owned, unpooled `val`) purely to get a traced scalar's gradient. Not benchmarked against that alternative; added to fill the gap the Known limitations bullet below describes, not measured yet.

### `ad_chol_quadform`

`ad_chol_quadform(t, L, b)` is `b^T (L*L^T)^-1 b` as a single `1`x`1` node — the quadratic form at the centre of every Gaussian and Student t log-density, and the reason `ad_chol_solve` exists in the first place. It is exactly `ad_dot(t, b, ad_chol_solve(t, L, b))` and replaces that pair.

Forward needs only one triangular solve, since `q = ||L^-1 b||^2`; `ad_chol_solve` calls `?potrs`, which solves with both triangles to produce `A^-1 b`, of which only the inner product with `b` is wanted. Backward is the same arithmetic the pair already performs, reached directly: with `x = A^-1 b`, `dq/db = 2x` and `dq/dA = -x*x^T`, so `Lbar += tril(-2*qbar*x*x^T*L)`. Working the pair through by hand produces precisely this — `ad_dot` hands `ad_chol_solve` an adjoint of `qbar*b`, so its `z` is `qbar*x` and its `Asym` is `-2*qbar*x*x^T` — which is why the fused version is a saving of one node and one triangular solve rather than of any real work in the backward pass. `x` is recomputed there rather than carried over from the forward pass, since a `Node` has nowhere to keep it.

Neither pass allocates. The forward substitution and the backward's two solves work in a stack buffer while `n <= AD_STACK_N` (64), the same trick and the same reason as `linalg/factor.h`'s `POTRI_STACK_N`: a filter calls this once per period at the dimension of one observation, where a `malloc` and `free` pair costs about as much as the arithmetic between them. The backward pass no longer calls `vec_chol_solve`, which allocated its own result, and solves `L y = b` then `L^T x = y` itself — `y` is the intermediate of the first half and is exactly the `y = L^T x` the rank-1 update below needs, so writing the two halves out separately removes the recomputation as well as the allocation.

`Lbar`'s formula is computed as a rank-1 update rather than the `n`x`n` outer product and `O(n^3)` matmul against `L` that this line's arithmetic literally reads as: `-2*qbar*x*x^T*L = -2*qbar*x*(x^T L)`, and `x^T L` is `y^T` for `y_j = sum_{i>=j} L[i][j]*x[i]` (the sum restricted to `L`'s nonzero lower-triangular entries, since the rest contribute zero regardless), computed once as an `n`-length vector, so `Lbar[i][j] += -2*qbar*x[i]*y[j]` for `j <= i`. `O(n^2)` throughout instead of `O(n^3)`, and in a stack buffer rather than an `n x n` allocation. Same arithmetic, verified by the same finite-difference and pair-comparison checks in `test_chol_quadform` this function already had - not a re-derivation, and this file's own comment on this function's earlier wrong derivation (see below) is exactly why those checks were run again rather than trusted by inspection alone.

Measured at 4.43x, 4.13x and 2.83x for `K` = 3, 6 and 12 against the pair, on a tape holding 600 quadratic forms, best of 7 interleaved rounds, float32, Intel i5-7400, `openblas_set_num_threads(1)` — see `tests/performance/bench_chol_quadform.c`, which also reports the two arms' worst gradient difference before timing either. The figures this replaces (1.30x, 1.29x, 1.27x on an AMD Ryzen 7 4800H) predate two changes: the stack scratch and split solve above, and `_trtrs`/`_potrs` dispatching small triangles to substitution instead of `?trsm`. The pair (`ad_dot` plus `ad_chol_solve`) gains from the second of those too but still allocates its own result and materializes the `n x n` outer product, which is where the widened gap comes from. Earlier still, the benchmark carried its own LAPACKE-based prototype of the function (1.23x, 1.18x, 1.13x); it now times the shipped one. Not from the TOMS paper, which has no quadratic-form row; derived from the pair it replaces.

### `ad_slice` / `ad_reshape`

`ad_slice(t, a, r0, r1, c0, c1)` is `a[r0:r1, c0:c1]`, half-open on both axes like `mat_slice`. Its adjoint scatters the block's gradient straight back into the same position of `a`'s gradient and leaves everything outside the block alone, so `abar[r0:r1, c0:c1] += cbar`. `ad_reshape(t, a, r, c)` reinterprets `a`'s shape with the same elements in the same order (`r*c` must equal `a`'s element count) and its adjoint is a plain accumulation, the two buffers having equal length and identical layout.

These two exist for one shape of problem: an optimizer wants the parameters as a single flat vector, while the model wants them as a set of matrices. `ad_slice` carves each block out of the flat vector and `ad_reshape` gives it its matrix shape, and because both are tape ops the gradient of the whole flat vector comes back assembled, with each block's contribution in the right slots. Without them a flat parameter vector cannot be differentiated through at all, and every parameter block has to be its own `ad_leaf` — workable with per-parameter optimizers like `solver/adam.h`, but not with a quasi-Newton method, which needs one vector and one gradient.

Unlike `mat_slice` and `mat_reshape`, which return zero-copy views, both of these **copy**. Every `Mat` on a tape is a contiguous owner (see the memory ownership section below), and a strided view would silently break every flat loop in this file; `mat_copy` is correct on a non-contiguous block because it walks rows when `stride != c`. Slicing is therefore not free, and slicing the same block in a loop is worth hoisting.

`ad_slice` is the one op that needs an integer alongside `aux`, so `Node` carries an `aux_offset` field holding the block's start as a flat index into the parent's buffer (`r0*a.c + c0`). That is all the backward pass needs, since the parent is contiguous and row `i` of the block therefore sits at that offset plus `i*a.c`. Neither op is from the TOMS paper; both are bookkeeping rather than matrix calculus.

### `ad_log1p`

Elementwise `log(1 + a)`, `a > -1`, with `d/da = 1/(1 + a)`. Not a convenience spelling of `ad_log(t, ad_add(t, one, a))`: where `a` is small the sum keeps only the digits of `a` that survive alongside the leading one of `1`, and the log of that rounded sum is the log of a different number — at `a = 1e-18`, `log(1 + a)` is exactly `0` while `log1p(a)` is `a`. The case that needs it is a Student-t log-density at a large `nu`, whose per-observation term is `log(1 + q/nu)` with `q/nu` near zero. `dist/student.h` and `dist/mv/student.h` already compute it that way off the tape; `sd/qvarma.h` and `sd/score_driven_location.h` reach the same term through the tape, through `dist/mv/student_traced.h`'s `mvstudent_log_kernel_traced`, which uses this.

### `ad_lgamma`

Elementwise log-Gamma with `d(lgamma(a))/da = psi(a)`, the digamma function from `special.h` — the op that makes gamma-family log-likelihood normalizations (Student t, gamma, beta, ...) differentiable on the tape; added together with `dist/student.h`'s `dlogpdf_nu`, whose AD cross-check needs the `lgamma((nu+1)/2) - lgamma(nu/2)` term in the graph. Forward and backward evaluate in double per element and cast to `mreal` (see `docs/SPECIAL_DOCUMENTATION.md` for why double), and `special_digamma`'s `x > 0` assert carries the domain contract. This is `ad.h`'s one dependency beyond `linalg/solver.h`. Not from the TOMS paper — a scalar elementwise identity like `ad_tanh`, not a matrix operation.

### `ad_lgamma_diff`

Elementwise `log Gamma(a + shift) - log Gamma(a)`, `a > 0` and `shift >= 0`, with derivative `psi(a + shift) - psi(a)`. Both directions go through `special.h`'s `special_lgamma_diff`/`special_digamma_diff`.

Not `ad_sub(t, ad_lgamma(t, shifted), ad_lgamma(t, a))`. `log Gamma` grows like `a log a`, so for `a` large the two nodes agree to every digit they carry and their difference on the tape is noise — `docs/SPECIAL_DOCUMENTATION.md`'s "Differences, not terms" section has the measurement. The `shift` is a plain `mreal` in the node's `aux` field rather than a second `Node` for a reason beyond the usual untraced-scalar one: a difference of two Gamma arguments is the only shape that admits the stable evaluation, and taking the shift as a node would invite a caller to rebuild the unstable form. If a traced shift is ever needed, the derivative with respect to it is `psi(a + shift)`, which is `special_digamma` and needs no new machinery — but the stability argument would have to be re-made first.

The Student-t log-normalization in `sd/qvarma.h` and `sd/score_driven_location.h` used the two-node spelling and was wrong at a `nu` their own fits reached; this op with `shift = K/2` fixed it. Both models now reach the normalization through `dist/mv/student_traced.h`'s `mvstudent_lognorm_traced`, one node whose value and adjoint are `dist/mv/student.h`'s `mvstudent_lognorm` and `mvstudent_dlognorm_dnu`, which go through the same `special.h` pair. `tests/correctness/mvstudent_traced_agreement.c` checks that node against this op's composition.

### `ad_solve` / `ad_chol_solve`

`ad_solve(t, A, b)` differentiates `vec_solve(A, b)`: `Abar -= z*x^T`, `bbar += z`, where `z = vec_solve(A^T, xbar)` (the paper's `getrs` row, Table 7).

`ad_chol_solve(t, L, b)` differentiates `vec_chol_solve(L, b)` **with respect to the Cholesky factor `L`** (where the underlying matrix is `A = L*L^T`) - this is *not* Table 7's `potrs` row as literally transcribed from the paper. That formula turned out to describe solving with a matrix given directly by its lower triangle (an embedding/copy, in the paper's own `sym(L)` notation from its Section 2.1), not solving via a genuine Cholesky *factor*. Differentiating through the factor needs one more step the direct-embedding formula doesn't: first get the adjoint of the full matrix `A` (`Abar_sym = Abar + Abar^T = -(z*x^T + x*z^T)`, by the same reasoning as `ad_solve`'s `Abar`), then push that through the bilinear map `A = L*L^T` via `dA = (dL)*L^T + L*(dL)^T`, which the trace method (the paper's Section 2.2) gives as `Lbar = tril(Abar_sym * L)`. This was re-derived and verified against finite differences directly (`tests/correctness/test_ad.c`) after the literal table formula failed that check - see the comment on `ad_chol_solve_backward` in `ad.h` for the full derivation.

### `ad_triangular_solve`

`ad_triangular_solve(t, L, b, trans)` differentiates `vec_triangular_solve(L, b, 'L', trans, 'N')`: `L*x = b` for `trans == 'N'`, `L^T*x = b` for `trans == 'T'`. `uplo` is fixed at `'L'` rather than being a parameter, because every caller so far parametrizes a scale matrix by its lower Cholesky factor and wants the *half*-solve `Sigma^-1/2 v` rather than the full `Sigma^-1 v` that `ad_chol_solve` gives — that half-solve is what a score-driven filter scales its score by, and neither `ad_chol_solve` (a full system) nor `ad_chol_quadform` (a scalar, not the vector) produces it. `sd/score_driven_location.h` is the first caller.

Backward is Table 7's `getrs` row restricted to a triangular parametrization: with `z = vec_triangular_solve(L, xbar, 'L', opposite trans, 'N')`, `bbar += z` and `Lbar += tril(-z*x^T)` for `trans == 'N'`, `tril(-x*z^T)` for `trans == 'T'`. Only the lower triangle is accumulated, the same restriction `ad_chol_solve` applies for the same reason: the upper triangle is structurally zero, not a parameter. `trans` rides on the node's `aux` field.

Checked in `tests/correctness/test_ad.c` against central finite differences of an independently written reference loss, in both transposes and on a `3x3` rather than a `2x2` (where an off-by-one transpose in the outer product is far easier to pass by accident); on the invariant that the strict upper triangle of `L`'s gradient stays exactly zero; on the forward residual `L*x - b` and `L^T*x - b`; and — the check that is not a restatement of the formula — against `ad_chol_solve` itself, since `ad_triangular_solve(L, ad_triangular_solve(L, b, 'N'), 'T')` solves `(L*L^T) x = b`, and the two ops derive their adjoints separately.

`b` may have several columns, each solved against the same `L`: `X = L^-1 B` or `L^-T B` through `linalg/solver.h`'s `mat_triangular_solve`, and the backward rule is the one above summed over the columns, `Lbar += tril(-Z X^T)` or `tril(-X Z^T)`. `test_triangular_solve_matrix_rhs` checks a `3x3` against a `3x2` right-hand side in both transposes against central differences of a loss weighting every entry of `X` differently, and against the one-column op applied to each column, whose `L` gradients must add up to the two-column one.

### `ad_transpose` / `ad_spectral_norm`

`ad_transpose(t, A)` is `A^T`, with `Abar += Bbar^T`; it exists so that a right multiplication by `L^-T` can be written as `(L^-1 A^T)^T` with `ad_triangular_solve`. `ad_spectral_norm(t, A)` is `||A||_2`, the largest singular value, a `1x1` from `linalg/decomp.h`'s `mat_spectral_norm`; its backward rule is `Abar += sigma_bar u v^T` with `u`, `v` the singular vectors, recomputed in the backward pass because a `Node` has nowhere to keep them. Where the largest singular value is repeated or zero the norm has no derivative, and `u v^T` is one subgradient, the same one the forward call's SVD picks. `test_transpose` checks the value and the gradient of `sum(W .* A^T)`, and `test_spectral_norm_fd` checks a `3x2` with well separated singular values against central differences of `sqrt` of the largest eigenvalue of `A^T A` written out in closed form, and that the norm and its gradient are unchanged through a transpose. `sd/score_driven_location.h`'s traced invertibility constant is the first caller of both.

### `ad_det` / `ad_inv`

`ad_det(t, A)`: `Abar += beta_bar*beta*A^-T` (Table 7 "determinant"). `ad_inv(t, A)`: `Abar -= C^T*Cbar*C^T` where `C = A^-1` (Table 7 "matrix inverse"). Both standard, independently-known formulae, not just transcribed from the paper without cross-checking.

## Testing

`tests/correctness/test_ad.c` checks known hand-computed gradients for the dense ops (`sum(a*b)` → `b`,`a`; `sum(a^2)` → `2a`; a hand-verified small `matmul`), an explicit fan-out case (a leaf feeding two separate downstream nodes, confirming gradient contributions sum rather than overwrite), `ad_squared_error`/`ad_mean_squared_error`'s known output/gradient (the latter exactly the former divided by element count) and `ad_identity`'s pass-through behavior (including the invariant that it returns the same `Node*` it was given), `ad_swish`'s known output/gradient across negative/zero/positive magnitudes against an independently-computed `x*sigmoid(x)` reference (including a strongly negative input, checking it decays towards 0 rather than saturating at a hard bound the way `ad_tanh` does), `ad_huber_error`/`ad_logcosh_error`'s known output/gradient against independently-computed piecewise and `log(cosh(e))`/`tanh(e)` references respectively (plus the invariant that `ad_huber_error` with a `delta` larger than every `|e|` present must equal exactly half of `ad_mean_squared_error`, since it then falls entirely in its quadratic branch), and - the centerpiece, directly answering "does this produce a gradient equivalent to the analytical one" - rebuilds `dist/gauss.h`'s log-pdf formula using `ad_*` ops on same-shape (non-broadcast) `x`/`loc`/`scale`, runs `tape_backward`, and checks the result against `gauss_dlogpdf_loc`/`gauss_dlogpdf_scale` directly, including a `STRESS=1` randomized sweep (using a relative tolerance there, since a `scale` landing near its lower bound can push gradient magnitudes into the hundreds, where an absolute tolerance is the wrong tool). `ad_solve`, `ad_chol_solve`, `ad_det`, and `ad_inv` are verified against central finite differences of an independently-written reference loss (same technique `test_gauss.c` uses for its derivatives), perturbing every element of the relevant input matrix.

`ad_chol_quadform` is checked against the pair it replaces, `ad_dot(b, ad_chol_solve(L, b))`, in value and in both gradients, since that pair is what every existing caller uses; against central finite differences of an independently written reference; on the invariant that the strict upper triangle of `L`'s gradient stays exactly zero, a Cholesky factor having no parameters there; and on a 1x1 factor, where the whole thing reduces to `q = b^2/L^2` with hand-computed derivatives `2b/L^2` and `-2b^2/L^3`. These same checks cover `ad_chol_quadform_backward`'s rank-1-update rewrite, since they check the function's outputs, not its internal algorithm - the same reason this function's earlier wrong derivation (see above) was caught by exactly this suite rather than by inspection.

`test_matmul_nonsquare_fd` finite-differences `ad_matmul` on a non-square (3x2, 2x4) pair, added alongside the existing hand-computed square case for `ad_matmul_backward`'s `gemm`-accumulation rewrite, since a square case cannot distinguish a transposed-dimension mistake in one of the rewrite's two `gemm` calls from a compensating mistake in the other. Its finite-difference step is `5e-2f`, larger than this file's usual `1e-3f`: the reference loss (`sum((AB)^2)`) is exactly quadratic in each operand, so central differences carry no truncation error at any step size, and the only error source is float32 cancellation in the subtraction - which a *larger* step reduces, the reverse of the usual truncation-versus-cancellation tradeoff, and worth remembering before reusing `1e-3f` on a loss whose magnitude reaches into the hundreds.

`ad_log1p` is checked on known forward values (`log1p(0) = 0` exactly, `log(2)`, `log(8.5)`), its `1/(1+a)` backward wiring, a double finite difference of `log1p` itself, and — recording why the op exists rather than only that it works — the assertion that `log(1 + 1e-18)` is exactly zero while `log1p(1e-18)` is not. `ad_lgamma_diff` is checked at `shift = 1`, where the forward is exactly `log(a)` and the adjoint exactly `1/a` for every `a`, with no Gamma function in either reference, at arguments up to `5e13` where the two-node spelling has already collapsed; and at `shift = 2.5`, which has no closed form, against a central difference of `special_lgamma_diff`.

`test_broadcast_mul_fd` finite-differences `ad_broadcast_mul` on both operands: `a`'s gradient directly, and - the part with no precedent elsewhere in this file, since `ad_scale`'s factor and `ad_pow`'s exponent are never traced - `s`'s gradient with `s` built from an `ad_leaf` via `ad_scale` rather than being a leaf itself, so the chain rule through `s` is actually exercised rather than only its direct, one-hop gradient.

`ad_slice` and `ad_reshape` are checked on the block's own values, on a gradient that must be `2a` inside the block and *exactly* zero outside it (the property that makes a masked or unreferenced parameter provably inert), on the two boundary shapes a scatter is most likely to get wrong (a whole-matrix slice, which must behave as the identity, and a single-element slice), and on an overlapping-block fan-out case where the shared column must receive a contribution from each block rather than one overwriting the other. A reshape round-trip confirms the gradient returns in the original shape and element order. Finally the case the two ops exist for is checked end to end against finite differences of a tape-free reference: one flat parameter vector carved into a 2x2 matrix and a 2x1 vector, multiplied, and reduced.

The same synthetic-vs-analytical technique extends to the t distributions and the multivariate files: `ad_lgamma` is checked on known forward values, its digamma backward wiring, and a double finite difference of `lgamma` itself; the Student t log-pdf is rebuilt on the tape (including its `ad_lgamma` normalization) and its gradients checked against `student_dlogpdf_loc`/`_scale`/`_nu`; and the multivariate total log-likelihood is rebuilt per observation via `ad_solve`/`ad_det`/`ad_dot` with shared `loc`/`cov`/`nu` leaves and checked against the `mvgauss_*`/`mvstudent_*` scores. The multivariate case is a particularly strong check: the AD path factors `cov` via LU (`vec_solve`/`mat_det`) while the analytical path uses Cholesky (`?potrs`/`?potri`) — numerically disjoint routes that must land on the same gradient, for `loc` (column sums), the full `d x d` `cov` gradient, and the summed `nu` score. All of these get `STRESS=1` randomized sweeps.

`tests/correctness/test_tape_reset.c` checks `tape_reset` two ways: repeated `f(x)=sum(x^2)` iterations on one reused tape must match what independent `tape_new`/`tape_free` pairs would give (value and gradient, 200 iterations with varying `x`), and a multi-block mvstudent workload (2000 observations, large enough to force several `TapeBlock`s in the first iteration) must keep `Tape.first` pointing at the same block across 20 resets rather than silently growing a fresh chain — the reuse property itself, not just that the numbers come out right. `make ad-asan` runs both this file and `test_ad.c`/`test_mlp.c` under AddressSanitizer/UndefinedBehaviorSanitizer with `STRESS=1`, since a bookkeeping bug in `val_pooled` or the block-reuse chain (a value freed when it shouldn't be, or a block reused when it's still needed) is a memory-safety error, not a wrong number, and would not show up as a failed assert otherwise.

## Benchmark results

Re-measured 2026-08-15 on the machine this file is developed on (AMD Ryzen 7 4800H, 16 logical CPUs, 7.1 GiB RAM), after the `ad_matmul_backward`/`ad_chol_quadform_backward` rewrites and `ad_broadcast_mul` addition below - the figures below replace stale ones from before those changes, except where noted. Build: `-O3 -march=native -ffast-math`, float32 (no `-DMAT_DOUBLE`).

`tests/performance/bench_ad.py` (wrapper in `bench_ad.c`) measures one full tape lifecycle - build, forward, backward, free - for the gradient of `sum(tanh(A @ tanh(A @ ... )))` (depth 4) with respect to `A`, against `jax.grad` (JAX 0.7.2) in both jit and eager mode. Two full runs, one with `OPENBLAS_NUM_THREADS` unset (OpenBLAS's own default threading) and one pinned to `1`: ahead of jitted JAX through `n`=64 (0.40-0.71x its time) and roughly at parity at `n`=128 (0.76x unpinned, 1.69x pinned - the two runs disagree here, more on that below), falling to 2.6x-3.9x jit's time at `n`=256; versus eager JAX, 1.2x-280x faster, the gap shrinking as `n` grows to 256. The matrix-level-adjoint design (Jonasson et al.) is why per-node overhead stays negligible: a handful of tape nodes per iteration, each backed by a BLAS call.

The multivariate log-likelihood gradient (`n`=200 observations, `d`=8/32, one `ad_solve`/`ad_chol_solve`/`ad_matmul`-via-`ad_inv` call per observation) no longer matches the figures this section used to report: both runs now measure `ad_solve`/`ad_chol_solve` *behind* jitted JAX at both `d`=8 and `d`=32 (4.2x-72x its time, worst at `d`=32 unpinned), where the previous text reported them 0.03-0.15x its time - 7x-1000x faster, not slower. `ad_inv` shows a smaller version of the same shift (3.1x-4.3x slower than jit here, versus a previously reported crossover from 7x slower at `d`=8 to 20x faster at `d`=32). This is not attributable to anything changed in this session: `ad_solve`, `ad_chol_solve`, and `ad_inv`'s own implementations are untouched by any of the three items below, and `ad_matmul_backward`'s rewrite (which this benchmark's `inv` row does exercise) only changes how a value already being computed is accumulated, not what gets computed - a rewrite that made this path *slower* would show up in the isolated `ad_matmul_backward` A/B below, and it does not. Pinning `OPENBLAS_NUM_THREADS` moved the numbers substantially (both up and down depending on the row) without resolving the gap from the old figures, so thread contention alone does not explain it either. Likeliest explanation is a different JAX version and/or different hardware than whatever produced the figures this replaces, but that was not verified, and neither run should be read as more authoritative than the other for this specific comparison - both are reported so the disagreement itself is visible rather than papered over with one selected number. The elementwise ops (`n`=10,000/1,000,000, one tape per call) stayed closer to the previously reported pattern across both runs: ahead of jitted JAX at `n`=10,000 (0.78x-2.82x, `lgamma` again the exception, its double-precision digamma per element costing more than JAX's compiled `gammaln` kernel can amortize at this size) and behind at `n`=1,000,000 (6.8x-11.4x).

### `ad_matmul_backward` and `ad_chol_quadform_backward`: before/after, same machine, same session

Neither rewrite has a dedicated entry in `bench_ad.py` isolated from JAX-comparison noise, so both were measured directly, before the change (`git stash` on `ad.h` alone, rebuild, run) and after (`git stash pop`, rebuild, run), 3 repeats each, `OPENBLAS_NUM_THREADS=1`.

`tests/performance/bench_chol_quadform.c` (600 quadratic forms per tape, `K`=3/6/12) measures the fused `ad_chol_quadform` against the `ad_dot`+`ad_chol_solve` pair it replaces - unaffected by this rewrite - so the ratio between them isolates the rank-1-update backward's effect on the fused function alone: 1.41-1.42x -> 1.88-1.89x at `K`=3, 1.34-1.35x -> 1.84x at `K`=6, 1.27-1.28x -> 1.82-1.83x at `K`=12. Reading the fused function's own time rather than the ratio: 0.343-0.345ms -> 0.248-0.249ms at `K`=3, 0.399-0.403ms -> 0.287-0.289ms at `K`=6, 0.507-0.512ms -> 0.355-0.358ms at `K`=12 (600 calls per tape, best of 3) - about 1.4x on its own at every `K` tested, growing slightly with `K` as the discarded `O(n^3)` term would predict, though not yet at a `K` where that growth is dramatic.

`ad_matmul_backward` was measured with a throwaway script (not part of the repo - `Node *C = ad_matmul(t, A, B)` repeated 20 times per tape, square `n`x`n` operands, `n`=4/8/16/64, best of 3 one-second windows): 0.0130-0.0138ms -> 0.0115-0.0117ms at `n`=4, 0.0184-0.0198ms -> 0.0157-0.0162ms at `n`=8, 0.0464-0.0510ms -> 0.0324-0.0346ms at `n`=16, 1.185-1.315ms -> 1.036-1.052ms at `n`=64 - roughly 1.1x-1.6x, largest in this sweep at `n`=16, smallest at the extremes (`n`=4, where the removed allocations are a smaller share of a very short call, and `n`=64, where the `gemm` itself dominates over what surrounds it either way).

`ad_broadcast_mul` has no benchmark, isolated or otherwise - it is a new op, not a rewrite of a timed one, and no comparison point (a `gemm`-based `ad_matmul` route, or the `ad_repeat`+`ad_emul` alternative considered and not taken) has been built to compare it against.

## Known limitations and future work

- Every ratio quoted above for `ad_matmul` and `ad_chol_quadform` is one
  machine's, against one build of OpenBLAS. The two mechanisms behind them
  differ in how well they travel: removing an allocation and removing an
  indirection are arithmetic and memory, and carry anywhere, while the share
  that comes from `mat_gemm` and `_trtrs` not calling BLAS at small sizes
  depends on a crossover that is a property of the machine and the BLAS build.
  `docs/MATRIX_DOCUMENTATION.md`'s "The dispatch thresholds are measured
  on one machine" states what to re-measure and when.

- No raw factorization adjoints (`mat_lu`/`mat_chol` themselves as differentiable tape ops) - see Scope above.
- No `ad_transpose`, `ad_qr`, `ad_eig_sym`, `ad_svd` yet - straightforward to add following the same pattern (transpose's adjoint is just a transpose; the others are more involved matrix-calculus results not yet needed by anything built on this file).
- No second-order differentiation (Hessians) - would need either differentiating through this file's own backward passes or a forward-over-reverse construction, neither implemented.
- `ad_pow`'s exponent is a fixed constant, not itself a traced `Node` - differentiating with respect to an exponent parameter isn't supported. `ad_scale`'s factor is likewise a fixed constant, but a traced multiplicative scalar is now supported via `ad_broadcast_mul(t, a, s)` (see its own section above) rather than needing an `ad_emul`/same-shape construction, which was this bullet's advice before that op existed and had no way to actually broadcast a 1x1 node into a same-shape one without something new either.
- `ad_matmul_backward`'s `gemm`-accumulation rewrite and `ad_chol_quadform_backward`'s rank-1-update rewrite are now benchmarked (before/after, same machine, same session - see Benchmark results), roughly 1.1x-1.6x and ~1.4x respectively. `ad_broadcast_mul` itself is not - it is a new op, not a rewrite of a timed one, and has no comparison point built to measure it against.
